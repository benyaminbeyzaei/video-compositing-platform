import { imagePoint, readFrame } from './protocol.js';
import { recordBrowserCamera, requestBrowserCamera, stopCameraTracks } from './browser-camera.js';
import { createStreamMetrics } from './metrics.js';

const movement = new Map([
  ['KeyW', 'KeyW'], ['KeyA', 'KeyA'], ['KeyS', 'KeyS'], ['KeyD', 'KeyD'],
  ['ArrowUp', 'KeyW'], ['ArrowLeft', 'KeyA'], ['ArrowDown', 'KeyS'], ['ArrowRight', 'KeyD'],
]);
const defaultActor = { id: '', label: 'Default actor' };
const choices = list => new Map(list.filter(item => typeof item?.id === 'string' && item.id && typeof item.label === 'string')
  .map(item => [item.id, item]));
const browserTime = () => performance.timeOrigin + performance.now();
const TIMING_INTERVAL_MS = 2000;
const TIMING_TIMEOUT_MS = 10000;

export function createCompositorClient({ canvas, onStatus, onPresets, onActors, onPreset, onFrame, onHeld, onInputError }) {
  const context = canvas.getContext('2d', { alpha: false });
  const externalCamera = new URL(location.href).searchParams.get('camera') === 'external';
  const held = new Map();
  let session = null;
  let preferredPreset = null;
  let preferredActor = null;
  let destroyed = false;

  function status(state, message) {
    if (!destroyed) onStatus?.({ state, message, actorResize: session?.actorResize === true });
  }

  function send(current, message) {
    if (session !== current || current.socket.readyState !== WebSocket.OPEN) return false;
    current.socket.send(JSON.stringify(message));
    return true;
  }

  function sampleClock(current) {
    if (!current.timingSync) return;
    const t = browserTime();
    if (t - current.lastPing < TIMING_INTERVAL_MS) return;
    if (current.pendingPing !== null && t - current.pendingPing < TIMING_TIMEOUT_MS) return;
    if (send(current, { type: 'ping', t })) {
      current.lastPing = t;
      current.pendingPing = t;
    }
  }

  function sendKeys() {
    if (!session?.size) return;
    send(session, { type: 'keys', keys: [...new Set(held.values())], seq: ++session.seq });
  }

  function showHeldKeys() {
    if (!destroyed) onHeld?.(new Set(held.values()));
  }

  function setKey(source, code, down) {
    const key = down ? movement.get(code) : undefined;
    if (down && (!key || !session || session.shownFrame === null)) return;
    if (held.get(source) === key) return;
    if (key) held.set(source, key);
    else held.delete(source);
    sendKeys();
    showHeldKeys();
  }

  function releaseKeys() {
    if (!held.size) return;
    held.clear();
    sendKeys();
    showHeldKeys();
  }

  function clearPicture() {
    delete canvas.dataset.live;
    context.clearRect(0, 0, canvas.width, canvas.height);
  }

  function close(state, message) {
    releaseKeys();
    const previous = session;
    session = null;
    if (previous) {
      stopCamera(previous);
      clearInterval(previous.renewKeys);
      previous.pendingFrame = null;
      previous.socket.close();
    }
    clearPicture();
    status(state, message);
  }

  function stopCamera(current, keepStream = false) {
    const camera = current.camera;
    if (!camera) return;
    camera.id = null;
    if (!keepStream) current.camera = null;
    camera.stopRecording?.();
    camera.stopRecording = null;
    if (!keepStream && camera.capture) stopCameraTracks(camera.capture.stream);
  }

  function requestOpen(current, message) {
    current.requested = current.selected;
    current.opensWaiting++;
    return send(current, message);
  }

  function cameraError(message) {
    close('error', `${message} Reconnect to try the camera again.`);
  }

  function openCamera(current, message, label) {
    const generation = current.generation;
    if (!current.camera) {
      const camera = { preset: message.preset, id: null, capture: null, stopRecording: null };
      current.camera = camera;
      camera.ready = requestBrowserCamera().then(capture => {
        if (session !== current || current.camera !== camera) {
          stopCameraTracks(capture.stream);
          return;
        }
        camera.capture = capture;
        for (const track of capture.stream.getTracks()) {
          track.addEventListener('ended', () => {
            if (session === current && current.camera === camera) cameraError('The camera stopped.');
          }, { once: true });
        }
      });
    }
    const camera = current.camera;
    const isCurrent = () => session === current && current.camera === camera && current.generation === generation;
    status('loading', camera.capture ? `Opening ${label}…` : 'Waiting for camera permission…');
    camera.ready.then(() => {
      if (!isCurrent()) return;
      camera.id = generation;
      if (!requestOpen(current, { ...message, camera_id: camera.id })) {
        cameraError('The camera connection closed.');
        return;
      }
      status('loading', `Opening ${label}…`);
    }).catch(error => {
      if (!isCurrent()) return;
      if (camera.id !== null) {
        cameraError('The camera stream could not be opened.');
        return;
      }
      stopCamera(current);
      current.sceneConsent = null;
      current.waitingForConsent = true;
      status('ready', `${error.message} Choose Start live input to retry.`);
    });
  }

  function choose(current, { preset, actor }) {
    const scene = current.presets.get(preset);
    const foreground = current.actors?.get(actor);
    const browserCamera = scene.browser_camera === true && !externalCamera;
    const wasWaiting = current.waitingForConsent;
    if (current.sceneConsent !== preset) current.sceneConsent = null;
    if (current.actorConsent !== actor) current.actorConsent = null;
    const waiting = ((scene.requires_selection === true || browserCamera) && current.sceneConsent !== preset) ||
      (foreground?.requires_selection === true && current.actorConsent !== actor);
    if (!waiting && !wasWaiting && current.requested?.preset === preset && current.requested.actor === actor &&
        current.selected?.preset === preset && current.selected.actor === actor) return;
    releaseKeys();
    stopCamera(current, browserCamera && !waiting && current.camera?.preset === preset);
    current.selected = { preset, actor };
    current.requested = null;
    current.waitingForConsent = waiting;
    current.size = null;
    current.shownFrame = null;
    current.pendingFrame = null;
    current.frames = 0;
    current.fps = null;
    current.generation++;
    clearPicture();
    onPreset?.(preset, scene.label, actor, foreground?.label);
    if (session !== current || current.selected.preset !== preset || current.selected.actor !== actor) return;
    if (waiting) {
      status('ready', 'Start live input to play this scene.');
    } else {
      const message = { type: 'open', preset, ...(foreground ? { actor } : {}) };
      if (browserCamera) openCamera(current, message, scene.label);
      else {
        requestOpen(current, message);
        status('loading', `Opening ${scene.label}…`);
      }
    }
  }

  function selectPreset(id) {
    if (destroyed || typeof id !== 'string') return;
    const current = session;
    if (current?.presets && !current.presets.has(id)) return;
    preferredPreset = id;
    if (!current?.presets) return;
    current.sceneConsent = id;
    choose(current, { preset: id, actor: current.selected.actor });
  }

  function selectActor(id) {
    if (destroyed || typeof id !== 'string') return;
    const current = session;
    if (current?.presets && !current.actors?.has(id)) return;
    preferredActor = id;
    if (!current?.selected) return;
    current.actorConsent = id;
    choose(current, { preset: current.selected.preset, actor: id });
  }

  function startLiveInput() {
    const current = session;
    if (!current?.waitingForConsent) return;
    current.sceneConsent = current.selected.preset;
    current.actorConsent = current.selected.actor;
    choose(current, current.selected);
  }

  function applyMessage(current, message) {
    switch (message.type) {
      case 'ready': {
        if (current.presets) return;
        if (message.protocol !== 1) throw new Error('The compositor and Stage use different protocol versions.');
        if (!Array.isArray(message.presets)) throw new Error('The compositor did not provide a scene list.');
        current.actorResize = message.actor_resize === true;
        current.timingSync = message.timing_sync === true;
        if (current.timingSync) current.metrics = createStreamMetrics();
        current.presets = choices(message.presets);
        if (!current.presets.size) throw new Error('The compositor has no scenes configured.');
        if (message.actors !== undefined) {
          if (!Array.isArray(message.actors)) throw new Error('The compositor did not provide a foreground actor list.');
          current.actors = choices(message.actors);
          if ([...current.presets.values()].some(scene => !current.actors.has(scene.default_actor))) {
            throw new Error('The compositor did not provide a default actor for every scene.');
          }
        }
        if (!current.presets.has(preferredPreset)) preferredPreset = null;
        if (!current.actors?.has(preferredActor)) preferredActor = null;
        const scene = [preferredPreset, message.active_preset, message.default_preset]
          .find(id => current.presets.has(id)) ?? current.presets.keys().next().value;
        const activeActor = !preferredPreset && message.active_preset === scene && current.actors?.has(message.active_actor)
          ? message.active_actor : null;
        const actor = current.actors ? preferredActor ?? activeActor ?? current.presets.get(scene).default_actor : defaultActor.id;
        current.selected = { preset: scene, actor };
        onPresets?.([...current.presets.values()], scene);
        onActors?.(current.actors ? [...current.actors.values()] : [defaultActor], actor);
        if (session === current && !current.requested) choose(current, current.selected);
        sampleClock(current);
        break;
      }
      case 'pong': {
        if (current.timingSync && Number.isFinite(message.t) && message.t === current.pendingPing &&
            Number.isFinite(message.worker_ms)) {
          current.pendingPing = null;
          current.metrics.notePong(message.t, message.worker_ms, browserTime());
        }
        break;
      }
      case 'loading':
        // Each accepted open emits loading after stopping the previous sender. Wait for the
        // newest boundary before trusting a hello, including when a scene is quickly reselected.
        if (current.opensWaiting) current.opensWaiting--;
        if (current.requested && !current.waitingForConsent && !current.opensWaiting && typeof message.message === 'string') {
          status('loading', message.message);
        }
        break;
      case 'camera_ready': {
        const camera = current.camera;
        const id = message.camera_id;
        if (!camera?.id || camera.id !== id || camera.stopRecording) return;
        try {
          camera.stopRecording = recordBrowserCamera(camera.capture, current.socket,
            () => session === current && current.camera === camera && camera.id === id, cameraError);
          status('loading', 'Camera connected. Waiting for the first frame…');
        } catch {
          cameraError('The browser could not start recording the camera.');
        }
        break;
      }
      case 'camera_error':
        if (current.camera?.id && current.camera.id === message.camera_id) {
          cameraError(typeof message.message === 'string' ? message.message : 'The camera input stopped.');
        }
        break;
      case 'hello': {
        if (current.waitingForConsent || current.opensWaiting || !current.requested ||
            current.requested.preset !== message.preset || (current.actors && current.requested.actor !== message.actor)) return;
        const { width, height } = message;
        if (![width, height].every(n => Number.isSafeInteger(n) && n > 0 && n <= 4096)) {
          throw new Error('The compositor reported an invalid picture size.');
        }
        if (current.timingSync) current.metrics.reset();
        else current.metrics = null;
        current.size = { width, height };
        status('loading', 'Waiting for the first frame…');
        break;
      }
      case 'status':
        if (current.requested && !current.waitingForConsent && typeof message.message === 'string') {
          status(current.shownFrame === null ? 'loading' : 'live', message.message);
        }
        break;
      case 'input_error':
        onInputError?.(typeof message.message === 'string' ? message.message : 'The compositor could not apply that input.');
        break;
      case 'error':
        if (!current.waitingForConsent && !current.opensWaiting) {
          close('error', typeof message.message === 'string' ? message.message : 'The compositor reported an error.');
        }
        break;
    }
  }

  function paint(current, head, bitmap, receivedMs) {
    if (bitmap.width !== current.size.width || bitmap.height !== current.size.height) {
      throw new Error('The compositor returned a picture with a different size.');
    }
    if (canvas.width !== bitmap.width || canvas.height !== bitmap.height) {
      canvas.width = bitmap.width;
      canvas.height = bitmap.height;
    }
    context.drawImage(bitmap, 0, 0);
    const first = current.shownFrame === null;
    const now = performance.now();
    current.shownFrame = head.frame;
    if (first) {
      canvas.dataset.live = '';
      current.sampleStart = now;
      status('live', 'Live');
    } else {
      current.frames++;
      const elapsed = now - current.sampleStart;
      if (elapsed >= 1000) {
        current.fps = current.frames * 1000 / elapsed;
        current.frames = 0;
        current.sampleStart = now;
      }
    }
    if (session === current && current.shownFrame === head.frame) {
      const metrics = current.metrics?.paint(head, receivedMs, performance.timeOrigin + now);
      onFrame?.({ ...head, fps: current.fps, ...(metrics ? { metrics } : {}) });
    }
  }

  // Decode one JPEG at a time. Keep only the newest arrival while decoding.
  async function drawPending(current) {
    if (current.drawing) return;
    current.drawing = true;
    while (session === current && current.pendingFrame) {
      const { head, jpeg, generation, receivedMs } = current.pendingFrame;
      current.pendingFrame = null;
      let bitmap;
      try {
        bitmap = await createImageBitmap(new Blob([jpeg], { type: 'image/jpeg' }));
        if (session === current && generation === current.generation) paint(current, head, bitmap, receivedMs);
      } catch (error) {
        if (session === current && generation === current.generation) close('error', `Could not display a frame. ${error.message}`);
      } finally {
        bitmap?.close();
      }
    }
    current.drawing = false;
  }

  function connect(preferred) {
    if (destroyed) return;
    if (typeof preferred === 'string' && !session?.presets) preferredPreset = preferred;
    if (session) return;
    const endpoint = new URL('/api/compositor/stream', location.href);
    endpoint.protocol = endpoint.protocol === 'https:' ? 'wss:' : 'ws:';
    let socket;
    try {
      socket = new WebSocket(endpoint);
    } catch {
      close('error', 'Could not connect. Open Stage through the platform relay.');
      return;
    }
    const current = { socket, presets: null, actors: null, camera: null, actorResize: false, selected: null, requested: null,
      sceneConsent: null, actorConsent: null, waitingForConsent: false, size: null, seq: 0, generation: 0, opensWaiting: 0,
      shownFrame: null, receivedFrame: -1, pendingFrame: null, drawing: false,
      timingSync: false, metrics: null, lastPing: -Infinity, pendingPing: null };
    session = current;
    socket.binaryType = 'arraybuffer';
    socket.addEventListener('open', () => {
      if (session === current) status('connecting', 'Waiting for the remote compositor…');
    });
    socket.addEventListener('message', event => {
      if (session !== current) return;
      try {
        if (typeof event.data === 'string') {
          applyMessage(current, JSON.parse(event.data));
        } else if (current.size) {
          const receivedMs = browserTime();
          const frame = readFrame(event.data);
          if (frame.head.frame <= current.receivedFrame) return;
          current.receivedFrame = frame.head.frame;
          const { captured, rendered, sent } = frame.head;
          if (!current.metrics && [captured, rendered, sent].every(Number.isFinite)) current.metrics = createStreamMetrics();
          current.metrics?.receive(frame.head, event.data.byteLength, receivedMs);
          current.pendingFrame = { ...frame, generation: current.generation, receivedMs };
          drawPending(current);
        }
      } catch (error) {
        close('error', error.message);
      }
    });
    socket.addEventListener('error', () => {
      if (session === current) close('error', 'Could not connect. Check that the platform relay is running.');
    });
    socket.addEventListener('close', () => {
      if (session === current) close('disconnected', 'Connection closed. Reconnect when the compositor is ready.');
    });
    // The worker releases controls when these updates stop arriving.
    current.renewKeys = setInterval(() => {
      if (session !== current) return;
      if (held.size) sendKeys();
      sampleClock(current);
    }, 250);
    status('connecting', 'Connecting to the platform relay…');
  }

  function click(clientX, clientY) {
    if (!session || session.shownFrame === null) return;
    const point = imagePoint(canvas.getBoundingClientRect(), canvas.width, canvas.height, clientX, clientY);
    if (point) send(session, { type: 'click', ...point, frame: session.shownFrame, seq: ++session.seq });
  }

  function resizeActor(step) {
    const current = session;
    if (!current?.actorResize || current.shownFrame === null || (step !== -1 && step !== 1)) return false;
    return send(current, { type: 'resize', step, seq: ++current.seq });
  }

  function disconnect() {
    close('disconnected', 'Disconnected');
  }

  function destroy() {
    destroyed = true;
    disconnect();
  }

  return { connect, disconnect, selectPreset, selectActor, startLiveInput, setKey, releaseKeys, click, resizeActor, destroy };
}
