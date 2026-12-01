import assert from 'node:assert/strict';
import test from 'node:test';
import { createCompositorClient } from './client.js';

const settle = () => new Promise(resolve => setImmediate(resolve));
const presets = ['fixed', 'tracked', 'camera'].map(id => ({ id, label: id }));
const actors = [{ id: 'walker', label: 'Walker' }, { id: 'statue', label: 'Statue' },
  { id: 'live-actor', label: 'Live actor', requires_selection: true }];
const scenes = presets.map((preset, index) => ({ ...preset, default_actor: actors[index % 2].id,
  requires_selection: preset.id === 'camera' }));
const cameraScenes = scenes.map(scene => scene.id === 'camera' ? { ...scene, browser_camera: true } : scene);

function setup(t, { href = 'http://localhost/app/', camera, clock } = {}) {
  const sockets = [], painted = [], decoded = [], frames = [], statuses = [], notices = [], actorLists = [], timers = new Set();
  const canvas = { width: 1280, height: 720, dataset: {},
    getContext: () => ({ drawImage: bitmap => painted.push(bitmap.frame), clearRect() {} }),
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 640, height: 480 }) };
  class Socket extends EventTarget {
    static OPEN = 1;
    readyState = 1;
    bufferedAmount = 0;
    sent = [];
    constructor() { super(); sockets.push(this); }
    send(message) { this.sent.push(typeof message === 'string' ? JSON.parse(message) : message); }
    receive(message) { this.dispatchEvent(new MessageEvent('message', { data: JSON.stringify(message) })); }
    packet(frame, fields = {}) {
      const bytes = Buffer.concat([Buffer.from(`${JSON.stringify({ frame, placed: true, ...fields })}\n`), Uint8Array.of(frame)]);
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
  for (const [key, value] of Object.entries({ WebSocket: Socket, location: { href },
    createImageBitmap: bitmap, setInterval: callback => { timers.add(callback); return callback; },
    clearInterval: callback => timers.delete(callback),
    ...(clock && { performance: { timeOrigin: clock.origin, now: () => clock.now } }),
    ...(camera && { navigator: { mediaDevices: { getUserMedia: camera.getUserMedia } }, MediaRecorder: camera.Recorder }) })) {
    const before = Object.getOwnPropertyDescriptor(globalThis, key);
    Object.defineProperty(globalThis, key, { configurable: true, value });
    t.after(() => before ? Object.defineProperty(globalThis, key, before) : delete globalThis[key]);
  }
  const client = createCompositorClient({ canvas, onFrame: frame => frames.push(frame),
    onStatus: status => statuses.push(status), onInputError: message => notices.push(message),
    onActors: (offered, selected) => actorLists.push({ offered, selected }) });
  return { client, sockets, canvas, painted, decoded, frames, statuses, notices, actorLists, timers };
}

function fakeCamera() {
  const requests = [], recordings = [];
  class Recorder extends EventTarget {
    static isTypeSupported(format) { return format === 'video/webm;codecs=vp8'; }
    state = 'inactive';
    constructor(stream, settings) {
      super();
      this.stream = stream;
      this.settings = settings;
      recordings.push(this);
    }
    start() { this.state = 'recording'; }
    stop() { this.state = 'inactive'; this.dispatchEvent(new Event('stop')); }
    emit(bytes) {
      const event = new Event('dataavailable');
      event.data = new Blob([bytes]);
      this.dispatchEvent(event);
    }
  }
  function getUserMedia(constraints) {
    return new Promise((resolve, reject) => {
      requests.push({ constraints, reject, grant: () => {
        const track = new EventTarget();
        track.stopped = false;
        track.stop = () => { track.stopped = true; };
        resolve({ getTracks: () => [track] });
        return track;
      } });
    });
  }
  return { requests, recordings, getUserMedia, Recorder };
}

test('timed workers sample the clock, ignore stale pongs, and reset frame rates on scene change', async t => {
  const clock = { origin: 10_000, now: 0 };
  const { client, sockets, frames, decoded, timers } = setup(t, { clock });
  const tick = () => { for (const callback of timers) callback(); };
  client.connect();
  const [socket] = sockets;
  socket.ready('fixed', presets, { timing_sync: true });
  const pings = () => socket.sent.filter(message => message.type === 'ping').map(message => message.t);
  assert.deepEqual(pings(), [10_000], 'The initial ping uses the browser epoch');
  socket.loading();
  socket.hello('fixed');
  clock.now = 20;
  socket.receive({ type: 'pong', t: 9_999, worker_ms: 9000 });
  clock.now = 23;
  socket.packet(1, { captured: 8_980, rendered: 8_998, sent: 9_002, produced: 3 });
  await settle();
  clock.now = 25;
  decoded.shift().finish();
  await settle();
  assert.equal(frames.at(-1).metrics.delay.total, null);
  assert.equal(frames.at(-1).metrics.rtt, null);
  assert.equal(frames.at(-1).metrics.delay.browser, 2);

  clock.now = 40;
  socket.receive({ type: 'pong', t: 10_000, worker_ms: 9_020 });
  clock.now = 60;
  socket.packet(2, { captured: 9_004, decoded: 9_009, started: 9_015, finished: 9_041,
    rendered: 9_043, sent: 9_048, produced: 7 });
  await settle();
  clock.now = 64;
  decoded.shift().finish();
  await settle();
  assert.deepEqual(frames.at(-1).metrics.delay,
    { total: 60, worker: 39, decode: 5, queue: 6, render: 26, encode: 7, relay: 12, browser: 4 });
  assert.equal(frames.at(-1).metrics.rtt, 40);
  assert.ok(frames.at(-1).metrics.throughput.renderedFps > frames.at(-1).metrics.throughput.receivedFps);
  assert.ok(frames.at(-1).metrics.throughput.mbps > 0);

  client.selectPreset('tracked');
  socket.loading();
  socket.hello('tracked');
  clock.now = 130;
  socket.packet(3, { captured: 9_101, rendered: 9_115, sent: 9_120, produced: 1 });
  await settle();
  clock.now = 133;
  decoded.shift().finish();
  await settle();
  assert.equal(frames.at(-1).metrics.delay.total, 32, 'Scene changes keep the clock on this socket');
  assert.deepEqual(frames.at(-1).metrics.throughput, { renderedFps: null, receivedFps: null, mbps: null });

  clock.now = 1_990;
  tick();
  clock.now = 2_000;
  tick();
  clock.now = 4_100;
  tick();
  assert.deepEqual(pings(), [10_000, 12_000], 'The client keeps a slow ping pending');
  clock.now = 12_000;
  tick();
  assert.deepEqual(pings(), [10_000, 12_000, 22_000], 'The client retries an expired ping');
  client.disconnect();
  client.connect();
  sockets[1].ready('tracked', presets, { timing_sync: true });
  sockets[1].loading();
  sockets[1].hello('tracked');
  clock.now = 12_060;
  sockets[1].packet(1, { captured: 21_040, rendered: 21_055, sent: 21_059, produced: 1 });
  await settle();
  decoded.shift().finish();
  await settle();
  assert.equal(frames.at(-1).metrics.delay.total, null, 'Reconnects need a new clock measurement');
  client.destroy();
  assert.equal(timers.size, 0);
});

test('legacy frame timing provides partial metrics without sending pings', async t => {
  const clock = { origin: 5000, now: 0 };
  const { client, sockets, frames, decoded, timers } = setup(t, { clock });
  client.connect();
  const [socket] = sockets;
  socket.ready('fixed');
  socket.loading();
  socket.hello('fixed');
  socket.packet(1, { captured: 1200, rendered: 1240, sent: 1250 });
  await settle();
  clock.now = 8;
  decoded.shift().finish();
  await settle();
  assert.deepEqual(frames.at(-1).metrics.delay,
    { total: null, worker: 40, decode: null, queue: null, render: null, encode: 10, relay: null, browser: 8 });
  clock.now = 2000;
  for (const callback of timers) callback();
  assert.deepEqual(socket.sent, [{ type: 'open', preset: 'fixed' }]);
  client.destroy();
});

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

test('browser camera waits for explicit selection, permission, and matching readiness', async t => {
  const camera = fakeCamera();
  const { client, sockets, statuses } = setup(t, { camera });
  client.connect('camera');
  const [socket] = sockets;
  socket.ready('fixed', cameraScenes, { actors });
  assert.equal(statuses.at(-1).state, 'ready');
  assert.equal(camera.requests.length, 0);
  client.startLiveInput();
  assert.deepEqual(camera.requests[0].constraints, {
    audio: false, video: { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } },
  });
  assert.deepEqual(socket.sent, []);
  const track = camera.requests[0].grant();
  await settle();
  const [{ camera_id }] = socket.sent;
  assert.ok(Number.isSafeInteger(camera_id) && camera_id > 0);
  assert.deepEqual(socket.sent, [{ type: 'open', preset: 'camera', actor: 'walker', camera_id }]);
  socket.loading();
  socket.receive({ type: 'camera_ready', camera_id: camera_id + 1 });
  assert.equal(camera.recordings.length, 0);
  socket.receive({ type: 'camera_ready', camera_id });
  assert.equal(camera.recordings.length, 1);
  assert.equal(camera.recordings[0].settings.mimeType, 'video/webm;codecs=vp8');
  const bytes = Uint8Array.from({ length: 65_536 * 2 + 9 }, (_, i) => i % 251);
  camera.recordings[0].emit(bytes);
  const chunks = socket.sent.slice(1);
  assert.deepEqual(chunks.map(chunk => chunk.size), [65_536, 65_536, 9]);
  assert.deepEqual(new Uint8Array(await new Blob(chunks).arrayBuffer()), bytes);
  socket.receive({ type: 'camera_error', camera_id: camera_id + 1, message: 'Old error.' });
  assert.equal(track.stopped, false);
  socket.receive({ type: 'camera_error', camera_id, message: 'Input closed.' });
  assert.equal(track.stopped, true);
  assert.equal(statuses.at(-1).state, 'error');
  assert.match(statuses.at(-1).message, /Input closed/);
});

test('returning to the previous scene discards a pending browser camera grant and old hello', async t => {
  const camera = fakeCamera();
  const { client, sockets, decoded, statuses } = setup(t, { camera });
  client.connect();
  const [socket] = sockets;
  socket.ready('fixed', cameraScenes, { actors });
  client.selectPreset('camera');
  socket.loading();
  socket.hello('fixed', 'walker');
  socket.packet(1);
  await settle();
  assert.equal(decoded.length, 0);
  assert.match(statuses.at(-1).message, /camera permission/);
  client.selectPreset('fixed');
  const track = camera.requests[0].grant();
  await settle();
  assert.equal(track.stopped, true);
  assert.deepEqual(socket.sent, [
    { type: 'open', preset: 'fixed', actor: 'walker' },
    { type: 'open', preset: 'fixed', actor: 'walker' },
  ]);
  client.destroy();
});

test('actor swaps reuse browser permission and invalidate the previous recorder', async t => {
  const camera = fakeCamera();
  const { client, sockets } = setup(t, { camera });
  client.connect('camera');
  const [socket] = sockets;
  socket.ready('fixed', cameraScenes, { actors });
  client.startLiveInput();
  client.selectActor('statue');
  assert.equal(camera.requests.length, 1);
  const track = camera.requests[0].grant();
  await settle();
  const first = socket.sent[0];
  assert.equal(first.actor, 'statue');
  socket.loading();
  socket.receive({ type: 'camera_ready', camera_id: first.camera_id });
  client.selectActor('walker');
  await settle();
  const second = socket.sent[1];
  assert.equal(second.actor, 'walker');
  assert.ok(second.camera_id > first.camera_id);
  assert.equal(camera.requests.length, 1);
  assert.equal(track.stopped, false);
  assert.equal(camera.recordings[0].state, 'inactive');
  camera.recordings[0].emit(Uint8Array.of(7, 8));
  assert.equal(socket.sent.length, 2);
  socket.loading();
  socket.receive({ type: 'camera_ready', camera_id: first.camera_id });
  socket.receive({ type: 'camera_ready', camera_id: second.camera_id });
  assert.equal(camera.recordings.length, 2);
  assert.equal(camera.recordings[1].stream, camera.recordings[0].stream);
  client.disconnect();
  assert.equal(track.stopped, true);
  assert.equal(camera.recordings[1].state, 'inactive');
});

test('browser camera permission denial supports retry and a late grant is stopped on disconnect', async t => {
  const camera = fakeCamera();
  const { client, sockets, statuses } = setup(t, { camera });
  client.connect('camera');
  const [socket] = sockets;
  socket.ready('fixed', cameraScenes, { actors });
  client.startLiveInput();
  camera.requests[0].reject(new DOMException('Denied', 'NotAllowedError'));
  await settle();
  assert.equal(statuses.at(-1).state, 'ready');
  assert.match(statuses.at(-1).message, /Camera permission was denied.*Start live input/);
  client.startLiveInput();
  client.disconnect();
  const track = camera.requests[1].grant();
  await settle();
  assert.equal(track.stopped, true);
  assert.deepEqual(socket.sent, []);
});

test('unavailable camera recording explains the limitation without opening the presenter scene', async t => {
  const camera = fakeCamera();
  camera.Recorder = undefined;
  const { client, sockets, statuses } = setup(t, { camera });
  client.connect('camera');
  sockets[0].ready('fixed', cameraScenes, { actors });
  client.startLiveInput();
  await settle();
  assert.equal(statuses.at(-1).state, 'ready');
  assert.match(statuses.at(-1).message, /cannot record a VP8 WebM camera stream/);
  assert.equal(camera.requests.length, 0);
  assert.deepEqual(sockets[0].sent, []);
  client.destroy();
});

test('browser camera overload stops the stream before any bytes from the queued blob are forwarded', async t => {
  const camera = fakeCamera();
  const { client, sockets, statuses } = setup(t, { camera });
  client.connect('camera');
  const [socket] = sockets;
  socket.ready('fixed', cameraScenes, { actors });
  client.startLiveInput();
  const track = camera.requests[0].grant();
  await settle();
  socket.loading();
  socket.receive({ type: 'camera_ready', camera_id: socket.sent[0].camera_id });
  socket.bufferedAmount = 1024 * 1024 - 8;
  camera.recordings[0].emit(new Uint8Array(16));
  assert.equal(socket.sent.length, 1);
  assert.equal(track.stopped, true);
  assert.equal(camera.recordings[0].state, 'inactive');
  assert.equal(statuses.at(-1).state, 'error');
  assert.match(statuses.at(-1).message, /could not keep up.*Reconnect/);
});

test('external camera opt-out keeps the existing open without browser capture', t => {
  const camera = fakeCamera();
  const { client, sockets } = setup(t, { camera, href: 'http://localhost/app/?camera=external#stage/icf/camera' });
  client.connect('camera');
  sockets[0].ready('fixed', cameraScenes, { actors });
  client.startLiveInput();
  assert.equal(camera.requests.length, 0);
  assert.deepEqual(sockets[0].sent, [{ type: 'open', preset: 'camera', actor: 'walker' }]);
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
