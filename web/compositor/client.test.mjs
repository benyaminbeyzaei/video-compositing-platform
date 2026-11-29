import assert from 'node:assert/strict';
import test from 'node:test';
import { createCompositorClient } from './client.js';

const settle = () => new Promise(resolve => setImmediate(resolve));
const presets = ['fixed', 'tracked', 'camera'].map(id => ({ id, label: id }));
const actors = [{ id: 'walker', label: 'Walker' }, { id: 'statue', label: 'Statue' },
  { id: 'live-actor', label: 'Live actor', requires_selection: true }];
const scenes = presets.map((preset, index) => ({ ...preset, default_actor: actors[index % 2].id,
  requires_selection: preset.id === 'camera' }));

function setup(t) {
  const sockets = [], painted = [], decoded = [], frames = [], statuses = [], notices = [], actorLists = [], timers = new Set();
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
    ready(active_preset = null, offered = presets, extra = {}) {
      this.receive({ type: 'ready', protocol: 1, presets: offered, default_preset: 'fixed', active_preset, ...extra });
    }
    loading() { this.receive({ type: 'loading', message: 'Starting compositor…' }); }
    hello(preset, actor) { this.receive({ type: 'hello', preset, actor, width: 1280, height: 720 }); }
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
    onStatus: status => statuses.push(status), onInputError: message => notices.push(message),
    onActors: (offered, selected) => actorLists.push({ offered, selected }) });
  return { client, sockets, canvas, painted, decoded, frames, statuses, notices, actorLists, timers };
}

test('implicit connections follow the active scene and legacy workers offer a default actor', t => {
  const { client, sockets, timers, actorLists } = setup(t);
  client.connect();
  sockets[0].ready('tracked');
  assert.deepEqual(sockets[0].sent, [{ type: 'open', preset: 'tracked' }]);
  assert.deepEqual(actorLists[0], { offered: [{ id: '', label: 'Default actor' }], selected: '' });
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

test('implicit connections retain the active actor across scene changes while a new deep link uses its default', t => {
  const { client, sockets, actorLists } = setup(t);
  const offered = scenes.map(scene => ({ ...scene, default_actor: 'statue' }));
  client.connect();
  sockets[0].ready('tracked', offered, { actors, active_actor: 'walker' });
  assert.deepEqual(sockets[0].sent, [{ type: 'open', preset: 'tracked', actor: 'walker' }]);
  assert.deepEqual(actorLists[0], { offered: actors, selected: 'walker' });
  client.selectPreset('fixed');
  assert.deepEqual(sockets[0].sent.at(-1), { type: 'open', preset: 'fixed', actor: 'walker' });
  client.disconnect();
  client.connect('tracked');
  sockets[1].ready('tracked', offered, { actors, active_actor: 'walker' });
  assert.deepEqual(sockets[1].sent, [{ type: 'open', preset: 'tracked', actor: 'statue' }]);
  assert.deepEqual(actorLists[1], { offered: actors, selected: 'statue' });
  client.destroy();
});

test('actor changes preserve the scene and a picked actor carries across scenes and reconnect', t => {
  const { client, sockets } = setup(t);
  client.connect();
  sockets[0].ready('fixed', scenes, { actors, active_actor: 'statue' });
  client.selectActor('walker');
  client.selectPreset('tracked');
  assert.deepEqual(sockets[0].sent, [
    { type: 'open', preset: 'fixed', actor: 'statue' },
    { type: 'open', preset: 'fixed', actor: 'walker' },
    { type: 'open', preset: 'tracked', actor: 'walker' },
  ]);
  client.disconnect();
  client.connect();
  sockets[1].ready('fixed', scenes, { actors, active_actor: 'statue' });
  assert.deepEqual(sockets[1].sent, [{ type: 'open', preset: 'tracked', actor: 'walker' }]);
  client.destroy();
});

test('live input consent covers each selected side and expires on reconnect', t => {
  const { client, sockets, statuses } = setup(t);
  const offered = scenes.map(scene => scene.id === 'tracked' ? { ...scene, default_actor: 'live-actor' } : scene);
  client.connect('camera');
  sockets[0].ready('fixed', offered, { actors, active_actor: 'walker' });
  client.selectActor('statue');
  assert.equal(statuses.at(-1).state, 'ready');
  assert.deepEqual(sockets[0].sent, []);
  client.startLiveInput();
  assert.deepEqual(sockets[0].sent, [{ type: 'open', preset: 'camera', actor: 'statue' }]);
  client.disconnect();
  client.connect();
  sockets[1].ready('fixed', offered, { actors, active_actor: 'walker' });
  client.selectActor('live-actor');
  assert.deepEqual(sockets[1].sent, []);
  assert.equal(statuses.at(-1).state, 'ready');
  client.startLiveInput();
  assert.deepEqual(sockets[1].sent, [{ type: 'open', preset: 'camera', actor: 'live-actor' }]);
  client.destroy();
});

test('switching scenes leaves the selected live actor waiting for its own consent', t => {
  const { client, sockets, statuses } = setup(t);
  const offered = scenes.map(scene => scene.id === 'fixed' ? { ...scene, default_actor: 'live-actor' } : scene);
  client.connect('fixed');
  sockets[0].ready('fixed', offered, { actors, active_actor: 'walker' });
  client.selectPreset('tracked');
  assert.equal(statuses.at(-1).state, 'ready');
  assert.deepEqual(sockets[0].sent, []);
  client.selectActor('statue');
  assert.deepEqual(sockets[0].sent.at(-1), { type: 'open', preset: 'tracked', actor: 'statue' });
  client.destroy();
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

test('actor switches reject stale frames and hello messages from the same scene', async t => {
  const { client, sockets, painted, decoded } = setup(t);
  client.connect();
  const [socket] = sockets;
  socket.ready('fixed', scenes, { actors, active_actor: 'walker' });
  client.selectActor('statue');
  socket.loading();
  socket.hello('fixed', 'walker');
  socket.packet(1);
  socket.loading();
  socket.hello('fixed', 'walker');
  socket.packet(2);
  await settle();
  assert.equal(decoded.length, 0);
  socket.hello('fixed', 'statue');
  socket.packet(3);
  await settle();
  decoded.shift().finish();
  await settle();
  assert.deepEqual(painted, [3]);
  client.destroy();
});

test('resize accepts one signed step on the current painted pair', async t => {
  const { client, sockets, canvas, decoded, statuses } = setup(t);
  assert.equal(client.resizeActor(1), false);
  client.connect();
  const [socket] = sockets;
  socket.ready('fixed', scenes, { actors, actor_resize: true });
  assert.equal(statuses.at(-1).actorResize, true);
  assert.equal(client.resizeActor(1), false);
  socket.loading();
  socket.hello('fixed', 'walker');
  socket.packet(1);
  await settle();
  assert.equal(client.resizeActor(1), false);
  decoded.shift().finish();
  await settle();
  for (const step of [0, 2, true, '1']) assert.equal(client.resizeActor(step), false);
  assert.equal(client.resizeActor(1), true);
  assert.equal(client.resizeActor(-1), true);
  assert.deepEqual(socket.sent.slice(1), [
    { type: 'resize', step: 1, seq: 1 },
    { type: 'resize', step: -1, seq: 2 },
  ]);

  socket.packet(2);
  await settle();
  client.selectActor('statue');
  decoded.shift().finish();
  await settle();
  assert.equal(canvas.dataset.live, undefined);
  assert.equal(client.resizeActor(1), false);
  socket.loading();
  socket.hello('fixed', 'statue');
  socket.packet(3);
  await settle();
  decoded.shift().finish();
  await settle();
  assert.equal(client.resizeActor(1), true);
  assert.deepEqual(socket.sent.at(-1), { type: 'resize', step: 1, seq: 3 });
  client.disconnect();
  assert.equal(statuses.at(-1).actorResize, false);
  assert.equal(client.resizeActor(1), false);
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
  assert.equal(statuses.at(-1).actorResize, false);
  assert.equal(client.resizeActor(1), false);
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
