// Walks the object slowly along a straight line, as holding one of W A S D would, and prints per pass how much of it
// is visible: the share of its pixels, the share of its lowest 10 % (the feet), and the number of visibility flips.
// The server must already run (see web/README.md).
// Usage: node tools/occlusion_pass.mjs --obj park-v1 --bg park-v1 --pass=0.2,9.6,2.2,9.6 [--pass=...] [--query band=0.03] [--port 8000]
// A pass is x0,z0,x1,z1 in metres, walked in steps of --step metres (default 0.1). The video frame
// and the object's loop frame stay at --frame, so only the position changes. The shadow is turned off (darkness 1), so the
// difference to ?noobject=1 is the object alone: visible share = sum |on - plain| / sum |off - plain| with off = ?occlusion=0.
// Flips: the number of times the share starts to fall or to rise (by more than 0.002); a pass behind something gives 2.
import { chromium } from 'playwright-core';
import { parseArgs } from 'node:util';

const { values: opt } = parseArgs({ options: {
  obj: { type: 'string' }, bg: { type: 'string' }, pass: { type: 'string', multiple: true }, query: { type: 'string', default: '' },
  step: { type: 'string', default: '0.1' }, frame: { type: 'string', default: '0' }, port: { type: 'string', default: '8000' } } });
const browser = await chromium.launch({ channel: 'chrome' });

async function open(extra) {
  const page = await browser.newPage();
  page.on('pageerror', e => console.error('page error:', e.message));
  await page.goto(`http://127.0.0.1:${opt.port}/web/?obj=${opt.obj}&bg=${opt.bg}&${opt.query}&${extra}`);
  await page.waitForFunction(() => window.ready);
  await page.evaluate(() => { window.setSetup({ ...window.setup, shadow: [1, 1, 1] }); window.bg.track = null; });
  return page;
}

// Draws the object at (x, z) and returns the RGBA values of its box (top row first): 0.8 m to each side of the foot,
// from 0.8 m above the ground to 0.1 m in front of the foot (the object is 0.6 m tall), and the foot row inside the box.
const grab = (page, x, z) => page.evaluate(async ([x, z, i]) => {
  Object.assign(window.state, { x, z });
  await window.renderFrame(i);
  const [l] = window.project(x - 0.8, 0, z), [r] = window.project(x + 0.8, 0, z), [, t] = window.project(x, 0.8, z);
  const [, fv] = window.project(x, 0, z), [, b] = window.project(x, 0, z - 0.1);
  const left = Math.floor(l), top = Math.floor(t), w = Math.ceil(r) - left, h = Math.ceil(b) - top;
  const v = document.getElementById('view'), c = new OffscreenCanvas(w, h), g = c.getContext('2d');
  g.drawImage(v, -left, -top);
  return { px: [...g.getImageData(0, 0, w, h).data], foot: fv - top, width: w };
}, [x, z, +opt.frame]);

const on = await open(''), off = await open('occlusion=0'), plain = await open('noobject=1');
const step = +opt.step;
for (const pass of opt.pass) {
  const [x0, z0, x1, z1] = pass.split(',').map(Number), n = Math.round(Math.hypot(x1 - x0, z1 - z0) / step);
  const shares = [], feet = [];
  for (let k = 0; k <= n; k++) {
    const x = x0 + (x1 - x0) * k / n, z = z0 + (z1 - z0) * k / n;
    const a = await grab(on, x, z), b = (await grab(off, x, z)).px, base = (await grab(plain, x, z)).px;
    // Rows of the object: from its top changed row down to the foot row; the feet are the lowest 10 % of them.
    let top = Infinity;
    for (let p = 0; p < b.length; p += 4) if (b[p] !== base[p] || b[p + 1] !== base[p + 1] || b[p + 2] !== base[p + 2]) { top = Math.floor(p / 4 / a.width); break; }
    const footRow = a.foot, feetRow = footRow - 0.1 * (footRow - top);
    let sa = 0, sb = 0, fa = 0, fb = 0;
    for (let p = 0; p < b.length; p += 4) {
      let da = 0, db = 0;
      for (let c = 0; c < 3; c++) { da += Math.abs(a.px[p + c] - base[p + c]); db += Math.abs(b[p + c] - base[p + c]); }
      sa += da; sb += db;
      if (Math.floor(p / 4 / a.width) + 0.5 >= feetRow) { fa += da; fb += db; }
    }
    shares.push(sb ? sa / sb : 1);
    feet.push(fb ? fa / fb : 1);
  }
  let flips = 0, dir = 0;
  for (let k = 1, last = shares[0]; k < shares.length; k++) {
    const d = shares[k] - last;
    if (Math.abs(d) <= 0.002) continue;
    if (Math.sign(d) !== dir) { flips++; dir = Math.sign(d); }
    last = shares[k];
  }
  const fmt = v => v.toFixed(3);
  console.log(`pass ${pass}: ${n + 1} positions, visible share min ${fmt(Math.min(...shares))}, feet share min ${fmt(Math.min(...feet))}, flips ${flips}`);
  console.log(`  shares ${shares.map(fmt).join(' ')}`);
  console.log(`  feet   ${feet.map(fmt).join(' ')}`);
}
await browser.close();
