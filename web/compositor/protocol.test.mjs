import assert from 'node:assert/strict';
import test from 'node:test';
import { imagePoint, readFrame } from './protocol.js';

const rect = { left: 24, top: 70, width: 640, height: 480 };

test('picture coordinates use the displayed 16:9 image and exclude horizontal bars', () => {
  assert.deepEqual(imagePoint(rect, 1280, 720, 24, 130), { x: 0, y: 0 });
  assert.deepEqual(imagePoint(rect, 1280, 720, 344, 310), { x: 0.5, y: 0.5 });
  assert.equal(imagePoint(rect, 1280, 720, 343, 129), null);
  assert.equal(imagePoint(rect, 1280, 720, 343, 490), null);
  assert.equal(imagePoint(rect, 1280, 720, 664, 300), null);
});

test('picture coordinates exclude vertical bars and accept a resized canvas', () => {
  const wideRect = { left: 36, top: 48, width: 750, height: 400 };
  assert.deepEqual(imagePoint(wideRect, 600, 400, 411, 148), { x: 0.5, y: 0.25 });
  assert.equal(imagePoint(wideRect, 600, 400, 100, 240), null);
  assert.equal(imagePoint(wideRect, 600, 400, 720, 240), null);
  assert.equal(imagePoint(wideRect, 0, 0, 411, 248), null);
});

test('readFrame preserves both presentation and source IDs and the JPEG bytes', () => {
  const head = { frame: 84, source_frame: 2, input_seq: 23 };
  const body = Uint8Array.of(255, 216, 10, 255, 217);
  const packet = Buffer.concat([Buffer.from(`${JSON.stringify(head)}\n`), body]);
  assert.deepEqual(readFrame(packet), { head, jpeg: body });
});

test('readFrame rejects missing, oversized or invalid headers and missing bodies', () => {
  for (const packet of ['{}', '{"frame":3}\n', '{"frame":-1}\npicture', '{"frame":1.5}\npicture', '{"frame":"2"}\npicture',
    `${' '.repeat(4096)}{"frame":0}\npicture`]) {
    assert.throws(() => readFrame(Buffer.from(packet)));
  }
});
