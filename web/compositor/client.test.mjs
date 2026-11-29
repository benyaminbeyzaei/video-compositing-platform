import assert from 'node:assert/strict';
import test from 'node:test';
import { createCompositorClient } from './client.js';

const settle = () => new Promise(resolve => setImmediate(resolve));
const presets = ['fixed', 'tracked', 'camera'].map(id => ({ id, label: id }));

function setup(t) {
  const sockets = [], painted = [], decoded = [], frames = [], statuses = [], notices = [], timers = new Set();
  const canvas = { width: 1280, height: 720, dataset: {},
    getContext: () => ({ drawImage: bitmap => painted.push(bitmap.frame), clearRect() {} }),
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 640, height: 480 }) };
  class Socket extends EventTarget {
    static OPEN = 1;
    readyState = 1;
    sent = [];
    constructor() { super(); sockets.push(this); }
    send(message) { this.sent.push(JSON.parse(message)); }
    receive(message) { this.dispatchEvent(new MessageEvent('message', { data: JSON.stringify(message) })); }
    packet(frame) {
      const bytes = Buffer.concat([Buffer.from(`${JSON.stringify({ frame, placed: true })}\n`), Uint8Array.of(frame)]);
      this.dispatchEvent(new MessageEvent('message', { data: bytes }));
    }
    close() { this.readyState = 3; this.dispatchEvent(new Event('close')); }
    ready(active_preset = null, offered = presets) {
      this.receive({ type: 'ready', protocol: 1, presets: offered, default_preset: 'fixed', active_preset });
    }
    loading() { this.receive({ type: 'loading', message: 'Starting compositor…' }); }
    hello(preset) { this.receive({ type: 'hello', preset, width: 1280, height: 720 }); }
  }
  const bitmap = async blob => {
    const [frame] = new Uint8Array(await blob.arrayBuffer());
    return new Promise(resolve => decoded.push({ frame, finish: () => resolve({ frame, width: 1280, height: 720, close() {} }) }));
  };
  for (const [key, value] of Object.entries({ WebSocket: Socket, location: { href: 'http://localhost/app/' },
    createImageBitmap: bitmap, setInterval: callback => { timers.add(callback); return callback; },
    clearInterval: callback => timers.delete(callback) })) {
    const before = Object.getOwnPropertyDescriptor(globalThis, key);
    Object.defineProperty(globalThis, key, { configurable: true, value });
    t.after(() => before ? Object.defineProperty(globalThis, key, before) : delete globalThis[key]);
  }
  const client = createCompositorClient({ canvas, onFrame: frame => frames.push(frame),
    onStatus: status => statuses.push(status), onInputError: message => notices.push(message) });
  return { client, sockets, canvas, painted, decoded, frames, statuses, notices, timers };
}

test('implicit connections follow the active scene and manual choices survive reconnect', t => {
  const { client, sockets, timers } = setup(t);
  client.connect();
  sockets[0].ready('tracked');
  assert.deepEqual(sockets[0].sent, [{ type: 'open', preset: 'tracked' }]);
  client.disconnect();
  client.connect();
  sockets[1].ready('fixed');
  assert.deepEqual(sockets[1].sent, [{ type: 'open', preset: 'fixed' }]);
  client.selectPreset('tracked');
  client.disconnect();
  client.connect();
  sockets[2].ready('fixed');
  assert.deepEqual(sockets[2].sent, [{ type: 'open', preset: 'tracked' }]);
  client.destroy();
  assert.equal(timers.size, 0);
});

test('live input requires explicit selection after opening a deep link or reconnecting', t => {
  const { client, sockets, statuses } = setup(t);
  const offered = presets.map(preset => ({ ...preset, requires_selection: preset.id === 'camera' }));
  client.connect('camera');
  sockets[0].ready('tracked', offered);
  assert.equal(statuses.at(-1).state, 'ready');
  assert.deepEqual(sockets[0].sent, []);
  client.selectPreset('camera');
  assert.deepEqual(sockets[0].sent, [{ type: 'open', preset: 'camera' }]);
  client.disconnect();
  client.connect();
  sockets[1].ready('fixed', offered);
  assert.equal(statuses.at(-1).state, 'ready');
  assert.deepEqual(sockets[1].sent, []);
  client.selectPreset('fixed');
  assert.deepEqual(sockets[1].sent, [{ type: 'open', preset: 'fixed' }]);
  client.destroy();
});

test('client uses newest loading boundary when changing the same preset rapidly', async t => {
  const { client, sockets, canvas, painted, decoded, timers } = setup(t);
  client.connect();
  const [socket] = sockets;
  socket.ready();
  client.selectPreset('tracked');
  client.selectPreset('fixed');
  assert.deepEqual(socket.sent.map(message => message.preset), ['fixed', 'tracked', 'fixed']);
  socket.loading();
  socket.hello('fixed');
  socket.packet(1);
  socket.loading();
  socket.hello('tracked');
  socket.packet(2);
  await settle();
  assert.equal(decoded.length, 0);
  assert.equal(canvas.dataset.live, undefined);
  socket.loading();
  socket.hello('fixed');
  socket.packet(3);
  await settle();
  decoded.shift().finish();
  await settle();
  assert.deepEqual(painted, [3]);
  assert.equal(canvas.dataset.live, '');
  client.destroy();
  assert.equal(timers.size, 0);
});

test('client binds clicks to painted frames and releases held keys on disconnect', async t => {
  const { client, sockets, canvas, decoded, frames, statuses, notices, timers } = setup(t);
  client.connect('tracked');
  const [socket] = sockets;
  socket.ready('fixed');
  assert.deepEqual(socket.sent[0], { type: 'open', preset: 'tracked' });
  socket.loading();
  socket.hello('tracked');
  socket.packet(4);
  socket.packet(5);
  socket.packet(6);
  await settle();
  assert.equal(decoded.length, 1);
  decoded.shift().finish();
  await settle();
  assert.deepEqual(decoded.map(({ frame }) => frame), [6]);
  assert.deepEqual(frames, [{ frame: 4, placed: true, fps: null }]);
  client.setKey('physical', 'ArrowUp', true);
  for (const renew of timers) renew();
  client.click(320, 38);
  client.click(320, 240);
  socket.receive({ type: 'input_error', message: 'Click expired.' });
  assert.deepEqual(notices, ['Click expired.']);
  assert.equal(statuses.at(-1).state, 'live');
  client.disconnect();
  assert.deepEqual(socket.sent.slice(1), [
    { type: 'keys', keys: ['KeyW'], seq: 1 },
    { type: 'keys', keys: ['KeyW'], seq: 2 },
    { type: 'click', x: 0.5, y: 0.5, frame: 4, seq: 3 },
    { type: 'keys', keys: [], seq: 4 },
  ]);
  decoded.shift().finish();
  await settle();
  assert.deepEqual(frames.map(frame => frame.frame), [4]);
  assert.equal(canvas.dataset.live, undefined);
  assert.equal(statuses.at(-1).state, 'disconnected');
  assert.equal(timers.size, 0);
});
