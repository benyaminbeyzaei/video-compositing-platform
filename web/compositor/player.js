import { imagePoint, readFrame } from './protocol.js';

const connectButton = document.querySelector('#connect');
const connection = document.querySelector('#connection');
const previewNote = document.querySelector('#preview-note');
const frameRate = document.querySelector('#frame-rate');
const notice = document.querySelector('#notice');
const preset = document.querySelector('#preset');
const controls = document.querySelector('#controls');
const canvas = document.querySelector('#frame');
const context = canvas.getContext('2d', { alpha: false });
const buttons = [...controls.querySelectorAll('[data-key]')];
const movement = new Map([
  ['KeyW', 'KeyW'], ['KeyA', 'KeyA'], ['KeyS', 'KeyS'], ['KeyD', 'KeyD'],
  ['ArrowUp', 'KeyW'], ['ArrowLeft', 'KeyA'], ['ArrowDown', 'KeyS'], ['ArrowRight', 'KeyD'],
]);
const held = new Map();
let session = null;
let preferredPreset = null;

function status(message) {
  connection.textContent = message;
  previewNote.textContent = message;
}

function notify(message = '') {
  notice.textContent = message;
  notice.hidden = !message;
}

function send(message) {
  if (session?.socket.readyState === WebSocket.OPEN) session.socket.send(JSON.stringify(message));
}

function sendKeys() {
  if (!session?.size) return;
  send({ type: 'keys', keys: [...new Set(held.values())], seq: ++session.seq });
}

function showHeldKeys() {
  const keys = new Set(held.values());
  for (const button of buttons) button.classList.toggle('held', keys.has(button.dataset.key));
}

function updateHeld(source, key) {
  if (key && (!session || session.shownFrame === null)) return;
  if (held.get(source) === key) return;
  if (key) held.set(source, key);
  else held.delete(source);
  showHeldKeys();
  sendKeys();
}

function releaseKeys() {
  if (!held.size) return;
  held.clear();
  showHeldKeys();
  sendKeys();
}

function clearPicture() {
  controls.disabled = true;
  previewNote.hidden = false;
  frameRate.hidden = true;
  delete canvas.dataset.live;
  context.clearRect(0, 0, canvas.width, canvas.height);
}

function disconnect(message = 'Disconnected') {
  releaseKeys();
  const previous = session;
  session = null;
  previous?.socket.close();
  connectButton.textContent = 'Connect';
  preset.disabled = preset.options.length < 2;
  clearPicture();
  notify();
  status(message);
}

function openPreset(current, id) {
  if (!current.presets.has(id)) return;
  releaseKeys();
  notify();
  preferredPreset = id;
  current.requested = id;
  current.size = null;
  current.shownFrame = null;
  current.pendingFrame = null;
  current.frames = 0;
  current.sampleStart = 0;
  current.generation++;
  preset.disabled = true;
  clearPicture();
  status(`Opening ${current.presets.get(id)}…`);
  send({ type: 'open', preset: id });
}

function applyMessage(current, message) {
  switch (message.type) {
    case 'ready': {
      if (current.presets) return;
      if (message.protocol !== 1) throw new Error('The compositor and this player use different protocol versions.');
      if (!Array.isArray(message.presets)) throw new Error('The compositor did not provide a scene list.');
      current.presets = new Map(message.presets.filter(item => typeof item?.id === 'string' && item.id && typeof item.label === 'string').map(({ id, label }) => [id, label]));
      if (!current.presets.size) throw new Error('The compositor has no scenes configured.');
      preset.replaceChildren(...[...current.presets].map(([id, label]) => new Option(label, id)));
      const fallback = current.presets.has(message.default_preset) ? message.default_preset : current.presets.keys().next().value;
      preset.value = current.presets.has(preferredPreset) ? preferredPreset : fallback;
      openPreset(current, preset.value);
      break;
    }
    case 'hello': {
      if (!current.requested || current.requested !== message.preset) return;
      const { width, height } = message;
      if (![width, height].every(n => Number.isSafeInteger(n) && n > 0 && n <= 4096)) {
        throw new Error('The compositor reported an invalid picture size.');
      }
      current.size = { width, height };
      status('Waiting for the first frame…');
      break;
    }
    case 'status':
    case 'loading':
      if (typeof message.message === 'string') status(message.message);
      break;
    case 'input_error':
      notify(typeof message.message === 'string' ? message.message : 'The compositor could not apply that input.');
      break;
    case 'error':
      disconnect(typeof message.message === 'string' ? message.message : 'The compositor reported an error.');
      break;
  }
}

function paint(current, frame, bitmap) {
  if (bitmap.width !== current.size.width || bitmap.height !== current.size.height) {
    throw new Error('The compositor returned a picture with a different size.');
  }
  if (canvas.width !== bitmap.width || canvas.height !== bitmap.height) {
    canvas.width = bitmap.width;
    canvas.height = bitmap.height;
  }
  context.drawImage(bitmap, 0, 0);
  if (current.shownFrame === null) {
    status('Live');
    previewNote.hidden = true;
    controls.disabled = false;
    preset.disabled = current.presets.size < 2;
    canvas.dataset.live = '';
    current.sampleStart = performance.now();
  }
  current.shownFrame = frame;
  current.frames++;
  const now = performance.now();
  const elapsed = now - current.sampleStart;
  if (elapsed >= 1000) {
    frameRate.textContent = `${(current.frames * 1000 / elapsed).toFixed(1)} fps`;
    frameRate.hidden = false;
    current.frames = 0;
    current.sampleStart = now;
  }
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
      if (session === current && generation === current.generation) paint(current, head.frame, bitmap);
    } catch (error) {
      if (session === current && generation === current.generation) disconnect(`Could not display a frame. ${error.message}`);
    } finally {
      bitmap?.close();
    }
  }
  current.drawing = false;
}

function connect() {
  notify();
  status('Connecting to the platform relay…');
  connectButton.textContent = 'Disconnect';
  const endpoint = new URL('/api/compositor/stream', location.href);
  endpoint.protocol = endpoint.protocol === 'https:' ? 'wss:' : 'ws:';
  const socket = new WebSocket(endpoint);
  const current = { socket, presets: null, requested: null, size: null, seq: 0, generation: 0,
    shownFrame: null, receivedFrame: -1, pendingFrame: null, drawing: false };
  session = current;
  socket.binaryType = 'arraybuffer';
  socket.addEventListener('open', () => {
    if (session === current) status('Waiting for the remote compositor…');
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
      disconnect(error.message);
    }
  });
  socket.addEventListener('error', () => {
    if (session === current) disconnect('Could not connect. Check that the platform relay is running.');
  });
  socket.addEventListener('close', () => {
    if (session === current) disconnect('Connection closed. Reconnect when the compositor is ready.');
  });
}

connectButton.addEventListener('click', () => {
  if (session) disconnect();
  else connect();
});
preset.addEventListener('change', () => {
  preferredPreset = preset.value;
  if (session?.presets) openPreset(session, preferredPreset);
});
canvas.addEventListener('click', event => {
  if (!session || session.shownFrame === null) return;
  const point = imagePoint(canvas.getBoundingClientRect(), canvas.width, canvas.height, event.clientX, event.clientY);
  if (!point) return;
  notify();
  send({ type: 'click', ...point, frame: session.shownFrame, seq: ++session.seq });
});
window.addEventListener('keydown', event => {
  const key = movement.get(event.code);
  if (!key || !session || session.shownFrame === null || event.repeat || event.ctrlKey || event.metaKey || event.altKey ||
      event.target.closest?.('select, input, textarea, [contenteditable]')) return;
  event.preventDefault();
  updateHeld(event.code, key);
});
window.addEventListener('keyup', event => updateHeld(event.code));
for (const button of buttons) {
  button.addEventListener('pointerdown', event => {
    if (event.button !== 0) return;
    button.setPointerCapture(event.pointerId);
    updateHeld(event.pointerId, button.dataset.key);
  });
  for (const eventName of ['pointerup', 'pointercancel', 'lostpointercapture']) {
    button.addEventListener(eventName, event => updateHeld(event.pointerId));
  }
  button.addEventListener('keydown', event => {
    if (event.repeat || (event.key !== ' ' && event.key !== 'Enter')) return;
    event.preventDefault();
    updateHeld(button, button.dataset.key);
  });
  button.addEventListener('keyup', event => {
    if (event.key === ' ' || event.key === 'Enter') updateHeld(button);
  });
  button.addEventListener('blur', () => updateHeld(button));
}
window.addEventListener('blur', releaseKeys);
window.addEventListener('pagehide', () => disconnect());
document.addEventListener('visibilitychange', () => {
  if (document.hidden) releaseKeys();
});
// The worker releases controls when these updates stop arriving.
setInterval(() => {
  if (held.size) sendKeys();
}, 250);
