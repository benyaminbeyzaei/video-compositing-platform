import { imagePoint, readFrame } from './protocol.js';

const movement = new Map([
  ['KeyW', 'KeyW'], ['KeyA', 'KeyA'], ['KeyS', 'KeyS'], ['KeyD', 'KeyD'],
  ['ArrowUp', 'KeyW'], ['ArrowLeft', 'KeyA'], ['ArrowDown', 'KeyS'], ['ArrowRight', 'KeyD'],
]);

export function createCompositorClient({ canvas, onStatus, onPresets, onPreset, onFrame, onHeld, onInputError }) {
  const context = canvas.getContext('2d', { alpha: false });
  const held = new Map();
  let session = null;
  let preferredPreset = null;
  let destroyed = false;

  function status(state, message) {
    if (!destroyed) onStatus?.({ state, message });
  }

  function send(current, message) {
    if (session !== current || current.socket.readyState !== WebSocket.OPEN) return false;
    current.socket.send(JSON.stringify(message));
    return true;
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
      clearInterval(previous.renewKeys);
      previous.pendingFrame = null;
      previous.socket.close();
    }
    clearPicture();
    status(state, message);
  }

  function requestPreset(current, id) {
    if (id === current.requested) return;
    releaseKeys();
    current.requested = id;
    current.size = null;
    current.shownFrame = null;
    current.pendingFrame = null;
    current.frames = 0;
    current.fps = null;
    current.generation++;
    current.opensWaiting++;
    clearPicture();
    send(current, { type: 'open', preset: id });
    const { label } = current.presets.get(id);
    status('loading', `Opening ${label}…`);
    if (session === current && current.requested === id) onPreset?.(id, label);
  }

  function selectPreset(id) {
    if (destroyed || typeof id !== 'string') return;
    const current = session;
    if (current?.presets && !current.presets.has(id)) return;
    preferredPreset = id;
    if (current?.presets) requestPreset(current, id);
  }

  function applyMessage(current, message) {
    switch (message.type) {
      case 'ready': {
        if (current.presets) return;
        if (message.protocol !== 1) throw new Error('The compositor and Stage use different protocol versions.');
        if (!Array.isArray(message.presets)) throw new Error('The compositor did not provide a scene list.');
        current.presets = new Map(message.presets.filter(item => typeof item?.id === 'string' && item.id &&
          typeof item.label === 'string').map(({ id, label, requires_selection }) =>
          [id, { id, label, requires_selection: requires_selection === true }]));
        if (!current.presets.size) throw new Error('The compositor has no scenes configured.');
        if (!current.presets.has(preferredPreset)) preferredPreset = null;
        const scene = [preferredPreset, message.active_preset, message.default_preset]
          .find(id => current.presets.has(id)) ?? current.presets.keys().next().value;
        onPresets?.([...current.presets.values()], scene);
        if (session !== current || current.requested) return;
        if (current.presets.get(scene).requires_selection) {
          status('ready', 'Start live input to play this scene.');
        } else {
          requestPreset(current, scene);
        }
        break;
      }
      case 'loading':
        // Each accepted open emits loading after stopping the previous sender. Wait for the
        // newest boundary before trusting a hello, including when a scene is quickly reselected.
        if (current.opensWaiting) current.opensWaiting--;
        if (!current.opensWaiting && typeof message.message === 'string') status('loading', message.message);
        break;
      case 'hello': {
        if (current.opensWaiting || !current.requested || current.requested !== message.preset) return;
        const { width, height } = message;
        if (![width, height].every(n => Number.isSafeInteger(n) && n > 0 && n <= 4096)) {
          throw new Error('The compositor reported an invalid picture size.');
        }
        current.size = { width, height };
        status('loading', 'Waiting for the first frame…');
        break;
      }
      case 'status':
        if (typeof message.message === 'string') status(current.shownFrame === null ? 'loading' : 'live', message.message);
        break;
      case 'input_error':
        onInputError?.(typeof message.message === 'string' ? message.message : 'The compositor could not apply that input.');
        break;
      case 'error':
        if (!current.opensWaiting) {
          close('error', typeof message.message === 'string' ? message.message : 'The compositor reported an error.');
        }
        break;
    }
  }

  function paint(current, head, bitmap) {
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
    if (session === current && current.shownFrame === head.frame) onFrame?.({ ...head, fps: current.fps });
  }

  // Decode one JPEG at a time. Keep only the newest arrival while decoding.
  async function drawPending(current) {
    if (current.drawing) return;
    current.drawing = true;
    while (session === current && current.pendingFrame) {
      const { head, jpeg, generation } = current.pendingFrame;
      current.pendingFrame = null;
      let bitmap;
      try {
        bitmap = await createImageBitmap(new Blob([jpeg], { type: 'image/jpeg' }));
        if (session === current && generation === current.generation) paint(current, head, bitmap);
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
    if (session) {
      if (preferred) selectPreset(preferred);
      return;
    }
    if (preferred) preferredPreset = preferred;
    const endpoint = new URL('/api/compositor/stream', location.href);
    endpoint.protocol = endpoint.protocol === 'https:' ? 'wss:' : 'ws:';
    let socket;
    try {
      socket = new WebSocket(endpoint);
    } catch {
      close('error', 'Could not connect. Open Stage through the platform relay.');
      return;
    }
    const current = { socket, presets: null, requested: null, size: null, seq: 0, generation: 0, opensWaiting: 0,
      shownFrame: null, receivedFrame: -1, pendingFrame: null, drawing: false };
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
          const frame = readFrame(event.data);
          if (frame.head.frame <= current.receivedFrame) return;
          current.receivedFrame = frame.head.frame;
          current.pendingFrame = { ...frame, generation: current.generation };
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
      if (session === current && held.size) sendKeys();
    }, 250);
    status('connecting', 'Connecting to the platform relay…');
  }

  function click(clientX, clientY) {
    if (!session || session.shownFrame === null) return;
    const point = imagePoint(canvas.getBoundingClientRect(), canvas.width, canvas.height, clientX, clientY);
    if (point) send(session, { type: 'click', ...point, frame: session.shownFrame, seq: ++session.seq });
  }

  function disconnect() {
    close('disconnected', 'Disconnected');
  }

  function destroy() {
    destroyed = true;
    disconnect();
  }

  return { connect, disconnect, selectPreset, setKey, releaseKeys, click, destroy };
}
