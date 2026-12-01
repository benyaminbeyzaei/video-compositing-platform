// Walks the object slowly along a straight line, as holding one of W A S D would, and prints per pass how much of it
// is visible: the share of its pixels, the share of its lowest 10 % (the feet), and the number of visibility flips.
// The server must already run (see web/README.md).
// Usage: node tools/occlusion_pass.mjs --obj park-v1 --bg park-v1 --pass=0.2,9.6,2.2,9.6 [--pass=...] [--query band=0.03] [--port 8000]
//        [--screen] [--truth park-v1]
// A pass is x0,z0,x1,z1 in metres, walked in steps of --step metres (default 0.1). The video frame
// and the object's loop frame stay at --frame, so only the position changes. The shadow is turned off (darkness 1), so the
// difference to ?noobject=1 is the object alone: visible share = sum |on - plain| / sum |off - plain| with off = ?occlusion=0.
// Flips: the number of times the share starts to fall or to rise (by more than 0.002); a pass behind something gives 2.
// --screen: each pass is u0,v0,u1,v1, the foot's screen pixels, turned into metres with the page's own camera, so a
// background prepared with an estimated camera is walked over the same picture positions as the render.
// --truth <rendered clip>: also the true visible share at the same screen positions, from that clip's exact depth and
// camera with the page's depth test and default band (web/README.md, Occlusion), weighted like the visible share.
import { chromium } from 'playwright-core';
import { readFileSync } from 'node:fs';
import { parseArgs } from 'node:util';

const { values: opt } = parseArgs({
  options: {
    obj: { type: 'string' },
    bg: { type: 'string' },
    pass: { type: 'string', multiple: true },
    query: { type: 'string', default: '' },
    step: { type: 'string', default: '0.1' },
    frame: { type: 'string', default: '0' },
    port: { type: 'string', default: '8000' },
    screen: { type: 'boolean', default: false },
    truth: { type: 'string' },
  },
});
const browser = await chromium.launch({ channel: 'chrome' });

async function open(extra) {
  const page = await browser.newPage();
  page.on('pageerror', e => console.error('page error:', e.message));
  await page.goto(`http://127.0.0.1:${opt.port}/web/?obj=${opt.obj}&bg=${opt.bg}&${opt.query}&${extra}`);
  await page.waitForFunction(() => window.ready);
  await page.evaluate(() => {
    window.setSetup({ ...window.setup, shadow: [1, 1, 1] });
    window.bg.track = null;
  });
  return page;
}

// Draws the object at (x, z) and returns the RGBA values of its box (top row first): 0.8 m to each side of the foot,
// from 0.8 m above the ground to 0.1 m in front of the foot (the object is 0.6 m tall), the foot row inside the box, and
// with --truth the exact depth's 1/zc bytes (red, green) of the box and the foot's screen position.
const grab = (page, x, z) =>
  page.evaluate(
    async ([x, z, i]) => {
      Object.assign(window.state, { x, z });
      await window.renderFrame(i);
      const [l] = window.project(x - 0.8, 0, z),
        [r] = window.project(x + 0.8, 0, z),
        [, t] = window.project(x, 0.8, z);
      const [, fv] = window.project(x, 0, z),
        [, b] = window.project(x, 0, z - 0.1);
      const left = Math.floor(l),
        top = Math.floor(t),
        w = Math.ceil(r) - left,
        h = Math.ceil(b) - top;
      const v = document.getElementById('view'),
        c = new OffscreenCanvas(w, h),
        g = c.getContext('2d');
      g.drawImage(v, -left, -top);
      const px = [...g.getImageData(0, 0, w, h).data];
      let truth = null;
      if (window.truthDepth) {
        g.clearRect(0, 0, w, h);
        g.drawImage(window.truthDepth, -left, -top);
        truth = [...g.getImageData(0, 0, w, h).data];
      }
      return { px, foot: fv - top, width: w, top, truth, fv };
    },
    [x, z, +opt.frame],
  );

const on = await open(''),
  off = await open('occlusion=0'),
  plain = await open('noobject=1');
// The rendered clip's camera and depth scale; its depth picture is read with the bytes untouched, as the page reads it.
const T = opt.truth && {
  cam: JSON.parse(readFileSync(`data/clips/${opt.truth}/clip.json`)).camera,
  invMax: JSON.parse(readFileSync(`web/clips/${opt.truth}.json`)).depth.inv_zc_max,
  band: 0.015,
};
if (T)
  await on.evaluate(async url => {
    window.truthDepth = await createImageBitmap(await (await fetch(url)).blob(), {
      premultiplyAlpha: 'none',
      colorSpaceConversion: 'none',
    });
  }, `/data/clips/${opt.truth}/depth/0000.png`);
const smooth = (a, b, x) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};
function groundZc(cam, v) {
  // the flat ground's zc seen through screen row v (pixel centres at + 0.5); Infinity above the horizon
  const t = (cam.theta_deg * Math.PI) / 180,
    down = ((v - cam.cy) / cam.f) * Math.cos(t) + Math.sin(t);
  return down > 0 ? cam.h / down : Infinity;
}
const toMetres = (page, u, v) =>
  page.evaluate(
    ([u, v]) => {
      // the ground point under screen pixel (u, v), page camera
      const cam = { ...window.bg.clip.camera, ...window.setup },
        t = (cam.theta_deg * Math.PI) / 180,
        q = (v - cam.cy) / cam.f;
      const d = cam.h / (q * Math.cos(t) + Math.sin(t));
      return [(d * (u - cam.cx)) / cam.f, d * (Math.cos(t) - q * Math.sin(t))];
    },
    [u, v],
  );
const step = +opt.step;
for (const pass of opt.pass) {
  let [x0, z0, x1, z1] = pass.split(',').map(Number);
  if (opt.screen) [[x0, z0], [x1, z1]] = [await toMetres(on, x0, z0), await toMetres(on, x1, z1)];
  const n = Math.round(Math.hypot(x1 - x0, z1 - z0) / step);
  const shares = [],
    feet = [],
    truths = [];
  for (let k = 0; k <= n; k++) {
    const x = x0 + ((x1 - x0) * k) / n,
      z = z0 + ((z1 - z0) * k) / n;
    const a = await grab(on, x, z),
      b = (await grab(off, x, z)).px,
      base = (await grab(plain, x, z)).px;
    // Rows of the object: from its top changed row down to the foot row; the feet are the lowest 10 % of them.
    let top = Infinity;
    for (let p = 0; p < b.length; p += 4)
      if (b[p] !== base[p] || b[p + 1] !== base[p + 1] || b[p + 2] !== base[p + 2]) {
        top = Math.floor(p / 4 / a.width);
        break;
      }
    const footRow = a.foot,
      feetRow = footRow - 0.1 * (footRow - top);
    let sa = 0,
      sb = 0,
      fa = 0,
      fb = 0,
      st = 0;
    const zo = T && groundZc(T.cam, a.fv);
    for (let p = 0; p < b.length; p += 4) {
      let da = 0,
        db = 0;
      for (let c = 0; c < 3; c++) {
        da += Math.abs(a.px[p + c] - base[p + c]);
        db += Math.abs(b[p + c] - base[p + c]);
      }
      sa += da;
      sb += db;
      if (Math.floor(p / 4 / a.width) + 0.5 >= feetRow) {
        fa += da;
        fb += db;
      }
      if (T) {
        // web/main.js's metric test on the exact depth
        const zb = 1 / Math.max(((a.truth[p] * 256 + a.truth[p + 1]) / 65535) * T.invMax, 1e-10);
        const zg = groundZc(T.cam, a.top + Math.floor(p / 4 / a.width) + 0.5);
        st +=
          db *
          Math.max(smooth(-T.band * zo, T.band * zo, zb - zo), 1 - smooth(T.band, 2 * T.band, Math.abs(zb - zg) / zg));
      }
    }
    shares.push(sb ? sa / sb : 1);
    feet.push(fb ? fa / fb : 1);
    truths.push(sb ? st / sb : 1);
  }
  const flipCount = list => {
    let flips = 0,
      dir = 0;
    for (let k = 1, last = list[0]; k < list.length; k++) {
      const d = list[k] - last;
      if (Math.abs(d) <= 0.002) continue;
      if (Math.sign(d) !== dir) {
        flips++;
        dir = Math.sign(d);
      }
      last = list[k];
    }
    return flips;
  };
  const fmt = v => v.toFixed(3);
  const vsTruth = T
    ? `; truth: min ${fmt(Math.min(...truths))}, flips ${flipCount(truths)}, mean |share - truth| ${fmt(
        shares.reduce((e, v, k) => e + Math.abs(v - truths[k]), 0) / shares.length,
      )}`
    : '';
  console.log(
    `pass ${pass}: ${n + 1} positions, visible share min ${fmt(Math.min(...shares))}, feet share min ${fmt(Math.min(...feet))}, flips ${flipCount(shares)}${vsTruth}`,
  );
  console.log(`  shares ${shares.map(fmt).join(' ')}`);
  if (T) console.log(`  truth  ${truths.map(fmt).join(' ')}`);
  console.log(`  feet   ${feet.map(fmt).join(' ')}`);
}
await browser.close();
