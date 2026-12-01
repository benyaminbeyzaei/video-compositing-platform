import assert from 'node:assert/strict';
import test from 'node:test';
import { createStreamMetrics } from './metrics.js';

const noThroughput = { renderedFps: null, receivedFps: null, mbps: null };

test('stage delays align worker and browser timestamps using the quickest recent ping', () => {
  const metrics = createStreamMetrics();
  metrics.notePong(2000, 1005, 2010);
  metrics.notePong(3000, 2000, 3100); // A slower ping gives an offset 50 ms higher.
  const head = { captured: 1000, decoded: 1005, started: 1011, finished: 1041, rendered: 1043, sent: 1048 };
  assert.deepEqual(metrics.paint(head, 2060, 2066), {
    delay: { total: 66, worker: 43, decode: 5, queue: 6, render: 30, encode: 7, relay: 12, browser: 6 },
    throughput: noThroughput,
    rtt: 100,
  });
  for (let i = 0; i < 7; i++) metrics.notePong(3000 + i * 100, 2000 + i * 100, 3100 + i * 100);
  const delay = metrics.paint(head, 2060, 2066).delay;
  assert.equal(delay.relay, 0); // Old clock sample expires. An estimated negative delay clamps to zero.
  assert.equal(delay.total, 54); // The total still includes the measured worker and browser intervals.
});

test('legacy frames still report available delays and use the render timestamp for encoding', () => {
  const metrics = createStreamMetrics();
  assert.deepEqual(metrics.paint({ captured: 1200, rendered: 1240, sent: 1250 }, 5000, 5008).delay,
    { total: null, worker: 40, decode: null, queue: null, render: null, encode: 10, relay: null, browser: 8 });
  assert.equal(metrics.paint({ captured: 1200, finished: 1235 }, 5000, 5008).delay.worker, 35);
});

test('the rolling window separates renderer FPS, receipt FPS and encoded traffic', () => {
  const metrics = createStreamMetrics();
  metrics.receive({ produced: 100, rendered: 1000 }, 1000000, 4000);
  assert.deepEqual(metrics.paint({}, 4000, 4005).throughput, noThroughput);
  metrics.receive({ produced: 108, rendered: 1400 }, 100000, 4400);
  metrics.receive({ produced: 124, rendered: 2000 }, 200000, 5000);
  assert.deepEqual(metrics.paint({}, 5000, 5005).throughput, { renderedFps: 24, receivedFps: 2, mbps: 2.4 });
  metrics.receive({ produced: 130, rendered: 2250 }, 300000, 5500);
  assert.deepEqual(metrics.paint({}, 5500, 5505).throughput, { renderedFps: 24, receivedFps: 2, mbps: 4.8 });
});

test('selection reset drops prior frame samples and keeps the clock on this socket', () => {
  const metrics = createStreamMetrics();
  metrics.notePong(5000, 4005, 5010);
  metrics.receive({ produced: 400, rendered: 4010 }, 10000, 5030);
  metrics.receive({ produced: 401, rendered: 4050 }, 10000, 5070);
  metrics.reset();
  metrics.receive({ produced: 1, rendered: 4080 }, 20000, 5100);
  const head = { captured: 4065, rendered: 4080, sent: 4090 };
  const result = metrics.paint(head, 5100, 5105);
  assert.deepEqual(result.throughput, noThroughput);
  assert.equal(result.delay.total, 40);
  assert.equal(result.rtt, 10);
  metrics.receive({ produced: 2, rendered: 4105 }, 20000, 5125);
  assert.deepEqual(metrics.paint({}, 5125, 5130).throughput, { renderedFps: 40, receivedFps: 40, mbps: 6.4 });
});

test('unavailable or inconsistent fields stay null without hiding valid measurements', () => {
  const metrics = createStreamMetrics();
  metrics.notePong(2000, 1000, 1999);
  metrics.receive({ produced: 3, rendered: 1000 }, 40000, 3000);
  metrics.receive({ produced: 2, rendered: 1250 }, Infinity, 3250);
  metrics.receive({}, 10000, NaN);
  const malformed = { captured: NaN, decoded: 100, started: 99, finished: 102, rendered: '111', sent: Infinity };
  assert.deepEqual(metrics.paint(malformed, 3250, 3257), {
    delay: { total: null, worker: null, decode: null, queue: null, render: 3, encode: null, relay: null, browser: 7 },
    throughput: { renderedFps: null, receivedFps: 4, mbps: null },
    rtt: null,
  });
  metrics.receive({ produced: 1, rendered: 1251 }, 20000, 3200);
  assert.deepEqual(metrics.paint({}, 3200, 3205).throughput, noThroughput);
});
