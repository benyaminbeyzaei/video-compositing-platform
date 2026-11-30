// Browser-camera integration smoke test for a running platform and attached real worker.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { parseArgs } from 'node:util';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const { values } = parseArgs({ options: { port: { type: 'string', default: '8000' } } });
const origin = `http://127.0.0.1:${Number(values.port)}`;
const maxChunk = 64 * 1024;
const directory = await mkdtemp(join(tmpdir(), 'vc-browser-camera-'));
let browser;

async function waitUntil(probe, failure, timeout = 120000) {
  const deadline = performance.now() + timeout;
  while (performance.now() < deadline) {
    const value = probe();
    if (value) return value;
    await delay(25);
  }
  assert.fail(failure);
}

try {
  // Chrome loops this known scene through its fake camera. No physical device is used.
  const input = fileURLToPath(new URL('../icf_demo/media/bg_unseen_town02.mp4', import.meta.url));
  const video = join(directory, 'camera.y4m');
  execFileSync('ffmpeg', ['-nostdin', '-v', 'error', '-i', input, '-an', '-vf', 'scale=1280:720', '-r', '30',
    '-frames:v', '30', '-pix_fmt', 'yuv420p', '-f', 'yuv4mpegpipe', video]);
  browser = await chromium.launch({ channel: 'chrome', args: ['--use-fake-device-for-media-stream',
    '--use-fake-ui-for-media-stream', `--use-file-for-fake-video-capture=${video}`] });
  const page = await browser.newPage({ viewport: { width: 1200, height: 850 } });
  await page.addInitScript(() => {
    const native = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
    window.cameraCapture = { calls: 0, tracks: [], uploads: [] };
    navigator.mediaDevices.getUserMedia = async constraints => {
      window.cameraCapture.calls++;
      const stream = await native(constraints);
      window.cameraCapture.tracks.push(...stream.getTracks());
      return stream;
    };
    // Observe Blob sends at the browser API. DevTools can omit Blob payloads.
    const nativeSend = WebSocket.prototype.send;
    const readiness = new WeakMap();
    WebSocket.prototype.send = function (data) {
      if (new URL(this.url).pathname === '/api/compositor/stream') {
        if (!readiness.has(this)) {
          readiness.set(this, null);
          this.addEventListener('message', ({ data }) => {
            if (typeof data !== 'string') return;
            const event = JSON.parse(data);
            if (event.type === 'camera_ready') readiness.set(this, event.camera_id);
          });
        }
        if (typeof data === 'string' && JSON.parse(data).type === 'open') readiness.set(this, null);
        if (data instanceof Blob) {
          const upload = { cameraId: readiness.get(this), length: data.size, prefix: null };
          window.cameraCapture.uploads.push(upload);
          data.slice(0, 4).arrayBuffer().then(bytes => {
            upload.prefix = [...new Uint8Array(bytes)].map(value => value.toString(16).padStart(2, '0')).join('');
          });
        }
      }
      return nativeSend.call(this, data);
    };
  });

  const errors = [], events = [];
  let closed = false, shownPreset = null, frame = null, frameCount = 0;
  page.on('pageerror', error => errors.push(error.message));
  page.on('websocket', socket => {
    if (new URL(socket.url()).pathname !== '/api/compositor/stream') return;
    socket.on('framesent', ({ payload }) => {
      if (typeof payload === 'string') events.push({ direction: 'up', ...JSON.parse(payload) });
    });
    socket.on('framereceived', ({ payload }) => {
      if (typeof payload === 'string') {
        const message = JSON.parse(payload);
        events.push({ direction: 'down', ...message });
        if (message.type === 'hello') shownPreset = message.preset;
      } else {
        const newline = payload.indexOf(10);
        frame = { preset: shownPreset, header: JSON.parse(payload.subarray(0, newline).toString()) };
        frameCount++;
      }
    });
    socket.on('close', () => { closed = true; });
  });

  const start = page.locator('#icf-start'), screen = page.locator('#icf-frame'), scenes = page.locator('#pick-preset');
  const find = (offset, search) => events.slice(offset).find(search);
  function workerError(offset) {
    const event = find(offset, message => message.direction === 'down' && ['error', 'input_error'].includes(message.type));
    assert.ok(!event, event?.message);
    assert.ok(!closed, 'The compositor socket closed during camera startup');
  }

  async function cameraActive(offset, prevFrameCount, uploadOffset) {
    const open = await waitUntil(() => {
      workerError(offset);
      return find(offset, event => event.direction === 'up' && event.type === 'open' && event.preset === 'camera');
    }, 'No browser camera open message');
    assert.ok(Number.isSafeInteger(open.camera_id), 'A browser camera open includes a numeric camera_id');
    await waitUntil(() => {
      workerError(offset);
      return find(offset, event => event.direction === 'down' && event.type === 'camera_ready' && event.camera_id === open.camera_id);
    }, 'Worker did not acknowledge the browser camera');
    await page.waitForFunction(index => window.cameraCapture.uploads[index]?.prefix, uploadOffset);
    const firstChunk = await page.evaluate(index => window.cameraCapture.uploads[index], uploadOffset);
    assert.equal(firstChunk.cameraId, open.camera_id, 'Camera upload starts after its matching camera_ready');
    assert.equal(firstChunk.prefix, '1a45dfa3', 'Camera upload starts with a WebM header');
    const hello = await waitUntil(() => {
      workerError(offset);
      return find(offset, event => event.direction === 'down' && event.type === 'hello' && event.preset === 'camera');
    }, 'Worker did not play the presenter-camera preset');
    assert.deepEqual([hello.width, hello.height], [1280, 720]);
    await waitUntil(() => {
      workerError(offset);
      return frameCount > prevFrameCount && frame?.preset === 'camera' && frame.header.placed && frame.header.relit;
    }, 'Worker did not return a relit camera frame');
    const lengths = await page.evaluate(index => window.cameraCapture.uploads.slice(index).map(upload => upload.length), uploadOffset);
    assert.ok(lengths.length && lengths.every(length => length <= maxChunk),
      'Camera messages fit the relay limit');
    await page.locator('#icf-frame[data-live]').waitFor();
    assert.deepEqual(await screen.evaluate(canvas => [canvas.width, canvas.height]), [1280, 720]);
    return open.camera_id;
  }

  await page.goto(`${origin}/app/#stage/icf/camera`);
  await start.waitFor({ timeout: 30000 });
  const ready = events.find(event => event.direction === 'down' && event.type === 'ready');
  assert.ok(ready?.presets.find(preset => preset.id === 'camera')?.browser_camera, 'Worker advertises a browser camera scene');
  const recording = ready.presets.find(preset => preset.id !== 'camera' && !preset.requires_selection);
  assert.ok(recording, 'Worker offers a prerecorded scene for the switching test');
  assert.equal(await page.evaluate(() => window.cameraCapture.calls), 0, 'Camera permission is requested after explicit start');
  assert.equal(await page.evaluate(() => window.cameraCapture.uploads.length), 0);
  let offset = events.length, priorFrames = frameCount;
  await start.click();
  const firstCamera = await cameraActive(offset, priorFrames, 0);
  assert.deepEqual(await page.evaluate(() => window.cameraCapture.tracks.map(track => track.kind)), ['video']);

  offset = events.length;
  await scenes.selectOption(recording.id);
  await page.waitForFunction(() => window.cameraCapture.tracks.every(track => track.readyState === 'ended'));
  await waitUntil(() => find(offset, event => event.direction === 'down' && event.type === 'hello' &&
    event.preset === recording.id), 'Switching away did not resume prerecorded playback');
  const uploadOffset = await page.evaluate(() => window.cameraCapture.uploads.length);
  await delay(200);
  assert.equal(await page.evaluate(() => window.cameraCapture.uploads.length), uploadOffset, 'Camera upload ends on scene switch');

  offset = events.length;
  priorFrames = frameCount;
  await scenes.selectOption('camera');
  if (await start.isVisible()) await start.click();
  const resumed = await cameraActive(offset, priorFrames, uploadOffset);
  assert.notEqual(firstCamera, resumed, 'Reopening the camera starts a new upload');

  await page.getByRole('button', { name: 'Disconnect', exact: true }).click();
  await page.waitForFunction(() => window.cameraCapture.tracks.length >= 2 &&
    window.cameraCapture.tracks.every(track => track.readyState === 'ended'));
  await waitUntil(() => closed, 'Disconnect did not close the compositor socket');
  assert.deepEqual(errors, []);
  console.log('Browser camera uploaded WebM after consent, displayed relit 1280×720 frames, and released both captures.');
} finally {
  await browser?.close();
  await rm(directory, { recursive: true, force: true });
}
