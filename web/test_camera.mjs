// Tests of web/camera.js, the virtual camera's maths: node --test web/test_camera.mjs
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { footPixel, units, wall, limits, step, objectZ, sourcePixel, groundAt } from './camera.js';

// A teammate's test cameras without roll: [v0 (horizon row), f, h]; all 1280 x 720 with the centre as principal point.
const CAMERAS = [[296.7, 1201.1, 1.77], [15.5, 1069.8, 3.3], [179.2, 852.0, 2.88], [226.7, 4387.0, 1.5], [-558.8, 8114.7, 1.71]]
  .map(([v0, f, h]) => ({ f, h, cx: 640, cy: 360, W: 1280, H: 720, theta_deg: Math.atan((360 - v0) / f) * 180 / Math.PI }));
const ZOOMS = [1, 1.2];
const near = (a, b, tol, what) => assert.ok(Math.abs(a - b) <= tol, `${what}: ${a} vs ${b}`);

// The object's start under view pixel (640, 520), the units, and a pose given in fractions of them.
function start(cam, zoom) {
  const pos = groundAt(cam, zoom, [0, 0], 640, 520);
  return { pos, un: units(cam, zoom, pos[1]) };
}
const metres = (un, [a, b]) => [a * un.side, b * un.D0];
const plus = (a, b) => [a[0] + b[0], a[1] + b[1]];

test('1. the foot stays on its ground spot', () => {
  for (const cam of CAMERAS) for (const zoom of ZOOMS) {
    const { pos: p0, un } = start(cam, zoom);
    for (const co of [[0, 0], [0.2, 0], [-0.3, 0.3], [0.1, -0.4], [0, 0.55]])
      for (const po of [[0, 0], [0.2, 0], [-0.1, 0.4], [0.1, 3.0]]) {
        const o = metres(un, co), pos = plus(p0, metres(un, po));
        const drawn = footPixel(cam, zoom, pos, o), real = footPixel(cam, 1, pos);
        const s = sourcePixel(cam, zoom, o, wall(un, pos[1]), drawn.u, drawn.v);
        near(s.u, real.u, 1e-6, `u ${co} ${po}`);
        near(s.v, real.v, 1e-6, `v ${co} ${po}`);
        assert.ok(s.front);
        assert.equal(s.valid, real.u >= 0 && real.u <= cam.W && real.v >= 0 && real.v <= cam.H);
      }
  }
  // A foot outside the picture is kept: the horizon-above camera, object offset (0.1, 3.0).
  const cam = CAMERAS[4], { pos: p0, un } = start(cam, 1), real = footPixel(cam, 1, plus(p0, metres(un, [0.1, 3.0])));
  near(real.u, 672.4, 0.1, 'u');
  near(real.v, -286.1, 0.1, 'v');
});

test('2. placement depends only on position minus offset', () => {
  for (const cam of CAMERAS) {
    const { pos, un } = start(cam, 1.2), o = metres(un, [0.1, 0.2]), d = [0.7, 1.3];
    const a = footPixel(cam, 1.2, pos, o), b = footPixel(cam, 1.2, plus(pos, d), plus(o, d));
    for (const k of ['u', 'v', 'ppm']) near(a[k], b[k], 1e-9, k);
    assert.ok(footPixel(cam, 1.2, pos, metres(un, [0, 0.2])).ppm > footPixel(cam, 1.2, pos).ppm, 'forward makes it larger');
  }
});

test('3. a change of world scale does not matter', () => {
  const s = 1.16;
  for (const cam of CAMERAS) for (const zoom of ZOOMS) {
    const big = { ...cam, h: cam.h * s };
    const pose = c => {
      const { pos: p0, un } = start(c, zoom), pos = plus(p0, metres(un, [0.1, 0.4])), o = metres(un, [0.2, 0.3]);
      const foot = footPixel(c, zoom, pos, o);
      return { foot, rel: un.zcStart / foot.zc, src: [[300, 600], [900, 100]].map(([x, y]) => sourcePixel(c, zoom, o, wall(un, pos[1]), x, y)) };
    };
    const a = pose(cam), b = pose(big);
    near(a.foot.u, b.foot.u, 1e-8, 'u');
    near(a.foot.v, b.foot.v, 1e-8, 'v');
    near(a.rel, b.rel, 1e-8, 'relative size');
    near(a.foot.ppm / s, b.foot.ppm, 1e-8, 'pixels per metre');
    a.src.forEach((p, k) => { near(p.u, b.src[k].u, 1e-8, 'src u'); near(p.v, b.src[k].v, 1e-8, 'src v'); });
  }
});

test('4. the ground/backdrop seam is continuous', () => {
  const biggestStep = (cam, zoom, o, zWall, n) => {
    let last = null, most = 0;
    for (let k = 0; k < n; k++) {
      const s = sourcePixel(cam, zoom, o, zWall, 900, cam.H * k / (n - 1));
      assert.ok(s.front);
      if (last) most = Math.max(most, Math.hypot(s.u - last.u, s.v - last.v));
      last = s;
    }
    return most;
  };
  for (const cam of CAMERAS) for (const zoom of ZOOMS) for (const fr of [[0.3, 0.4], [-0.4, -0.4]]) {
    const { pos, un } = start(cam, zoom), o = metres(un, fr), zWall = wall(un, pos[1]);
    const ratio = biggestStep(cam, zoom, o, zWall, 2881) / biggestStep(cam, zoom, o, zWall, 28801);
    near(ratio, 10, 0.5, `step ratio ${fr}`);
  }
});

test('5. a move and its reverse cancel; the side unit is right', () => {
  for (const cam of CAMERAS) for (const zoom of ZOOMS) {
    const { pos, un } = start(cam, zoom);
    let o = [0, 0];
    for (const [r, f, n] of [[0, 1, 8], [0, -1, 8], [1, 0, 4], [-1, 0, 4]])
      for (let k = 0; k < n; k++) o = step(cam, un, o, r, f, 0.1, pos[1]);
    near(o[0], 0, 1e-12, 'x');
    near(o[1], 0, 1e-12, 'z');
    for (let k = 0; k < 4; k++) o = step(cam, un, o, 1, 0, 0.1, pos[1]);
    near(footPixel(cam, zoom, pos, o).u - footPixel(cam, zoom, pos).u, -0.1 * cam.W, 1e-6, 'start spot moves left by 0.1 W');
  }
});

test('6. the limits hold', () => {
  let seed = 52;
  const random = () => {  // mulberry32: a small seeded generator, so the test is repeatable
    seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  for (const cam of CAMERAS) for (const zoom of ZOOMS) {
    const { pos, un } = start(cam, zoom), hold = (r, f) => {
      let o = [0, 0];
      for (let k = 0; k < 100; k++) o = step(cam, un, o, r, f, 0.1, pos[1]);
      return [o[0] / un.side, o[1] / un.D0];
    };
    assert.deepEqual(hold(1, 1).map(v => +v.toFixed(12)), [0.3, 0.6]);
    assert.deepEqual(hold(-1, -1).map(v => +v.toFixed(12)), [-0.3, -0.5]);
    let o = [0, 0], z = pos[1];
    for (let k = 0; k < 500; k++) {
      const pick = () => Math.floor(random() * 3) - 1, dt = 0.1 * (1 + 4 * random());
      const [lo, hi] = objectZ(cam, un, o[1], [4, 30]);  // the object walks first, as on the page (move in web/main.js)
      z = Math.min(Math.max(z + pick() * 2 * dt, lo), hi);
      o = step(cam, un, o, pick(), pick(), dt, z);
      const size = un.zcStart / footPixel(cam, zoom, [pos[0], z], o).zc, lim = limits(cam, un, z);
      assert.ok(size >= 0.05 - 1e-12 && size <= 4 + 1e-12, `size ${size}`);
      assert.ok(o[0] >= lim.x[0] && o[0] <= lim.x[1] && o[1] >= lim.z[0] && o[1] <= lim.z[1], `offset ${o}`);
      assert.ok(wall(un, z) >= 1.1 * z);
    }
  }
});

test('7. identity at home', () => {
  for (const cam of CAMERAS) {
    const { pos, un } = start(cam, 1);
    for (let x = 0; x <= cam.W; x += 80) for (let y = 0; y <= cam.H; y += 60) {
      const s = sourcePixel(cam, 1, [0, 0], wall(un, pos[1]), x, y);
      near(s.u, x, 1e-9, 'u');
      near(s.v, y, 1e-9, 'v');
      assert.ok(s.valid);
    }
  }
});

test('8. the picture’s edge is inside', () => {
  const cam = { f: 1244.44, h: 1.7, cx: 640, cy: 360, W: 1280, H: 720, theta_deg: 10 }, zoom = 1.2, zWall = 12, [x, y] = [1279.5, 600];
  const a = sourcePixel(cam, zoom, [0, 0], zWall, x, y), b = sourcePixel(cam, zoom, [1, 0], zWall, x, y);
  const oX = (cam.W - a.u) / (b.u - a.u);  // u is linear in oX when oZ = 0
  near(oX, 0.4407, 1e-4, 'offset');
  const s = sourcePixel(cam, zoom, [oX, 0], zWall, x, y);
  assert.equal(s.u, cam.W);
  assert.ok(s.valid, 'u exactly W is inside');
  assert.ok(!sourcePixel(cam, zoom, [oX + 1e-6, 0], zWall, x, y).valid, 'just past the edge');
});
