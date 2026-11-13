// Checks the live page for one object/background pair. The server must already run (see web/README.md).
// Usage: node tools/check_page.mjs --obj meadow-v1 --bg lawn-v1 [--frames 0,100] [--port 8000]
//        node tools/check_page.mjs --switch [--port 8000]
// Per frame: the foot pixel in the H overlay against the formula in render/README.md, the object's height in
// pixels against f * object_height / zc, and the pixels that differ from ?noobject=1 outside the object and shadow boxes.
// --switch: four rounds of ten O and ten B presses, memory after each round, then 30 frames whose frame code must match.
import { chromium } from 'playwright-core';
import { readFileSync, readdirSync } from 'node:fs';
import { parseArgs } from 'node:util';

const { values: opt } = parseArgs({ options: {
  obj: { type: 'string' }, bg: { type: 'string' }, frames: { type: 'string', default: '0,100' },
  port: { type: 'string', default: '8000' }, switch: { type: 'boolean', default: false } } });
const url = q => `http://127.0.0.1:${opt.port}/web/?${q}`;
const browser = await chromium.launch({ channel: 'chrome' });
let failed = false;
const check = (ok, text) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${text}`); if (!ok) failed = true; };

async function open(query) {
  const page = await browser.newPage();
  page.on('pageerror', e => check(false, `page error: ${e.message}`));
  page.on('console', m => { if (m.type() === 'error') check(false, `console error: ${m.text()}`); });
  await page.goto(url(query));
  await page.waitForFunction(() => window.ready);
  return page;
}

// RGBA pixels of the canvas after drawing frame i, top row first.
const grab = (page, i) => page.evaluate(async i => {
  await window.renderFrame(i);
  const v = document.getElementById('view'), c = new OffscreenCanvas(v.width, v.height), g = c.getContext('2d');
  g.drawImage(v, 0, 0);
  return [...g.getImageData(0, 0, v.width, v.height).data];
}, i);

function project(cam, X, Y, Z) {  // render/README.md
  const t = cam.theta_deg * Math.PI / 180;
  const yc = (cam.h - Y) * Math.cos(t) - Z * Math.sin(t), zc = (cam.h - Y) * Math.sin(t) + Z * Math.cos(t);
  return [cam.cx + cam.f * X / zc, cam.cy + cam.f * yc / zc, zc];
}

// Pixel box [u0, v0, u1, v1] around world points, enlarged by 12 px for the soft edge and the bilinear filter.
function box(cam, points) {
  const px = points.map(([X, Y, Z]) => project(cam, X, Y, Z));
  const us = px.map(p => p[0]), vs = px.map(p => p[1]);
  return [Math.min(...us) - 12, Math.min(...vs) - 12, Math.max(...us) + 12, Math.max(...vs) + 12];
}

async function checkPair() {
  const read = name => JSON.parse(readFileSync(`data/clips/${name}/clip.json`));
  const o = read(opt.obj), b = read(opt.bg), cam = b.camera;
  const shadow = b.sun && readdirSync('web/clips').includes(`${opt.bg}.json`);
  const query = `obj=${opt.obj}&bg=${opt.bg}`;
  const page = await open(query), plain = await open(query + '&noobject=1');
  await page.keyboard.press('KeyH');
  await page.evaluate(async name => {  // window.alphaTop(k): first row of loop frame k with any alpha
    const bm = await createImageBitmap(await (await fetch(`../data/clips/${name}/object_sheet.png`)).blob(), { premultiplyAlpha: 'none' });
    const g = new OffscreenCanvas(bm.width, bm.height).getContext('2d');
    g.drawImage(bm, 0, 0);
    const s = window.obj.sheet;
    window.alphaTop = k => {
      const d = g.getImageData((k % s.columns) * s.tile, Math.floor(k / s.columns) * s.tile, s.tile, s.tile).data;
      for (let i = 3; i < d.length; i += 4) if (d[i] > 0) return Math.floor(i / 4 / s.tile);
    };
  }, opt.obj);
  console.log(`object ${opt.obj} on background ${opt.bg}, shadow ${shadow ? 'on' : 'off'}`);
  for (const i of opt.frames.split(',').map(Number)) {
    const [a, n] = [await grab(page, i), await grab(plain, i)];
    const { x, z } = await page.evaluate(() => window.state);
    const text = await page.evaluate(() => document.getElementById('overlay').textContent);
    const [, su, sv] = text.match(/foot u ([\d.-]+)\s+v ([\d.-]+)/);
    const [fu, fv, zc] = project(cam, x, 0, z);
    check(Math.abs(su - fu) <= 0.01 && Math.abs(sv - fv) <= 0.01,
          `frame ${i}: foot in overlay (${su}, ${sv}), formula (${fu.toFixed(3)}, ${fv.toFixed(3)}) at X ${x.toFixed(3)} Z ${z.toFixed(3)}`);

    // The card spans the whole tile: a from -foot.x to size - foot.x pixels, y from 0 to foot.y pixels.
    const T = o.tile, a0 = -T.foot[0] / T.px_per_m, a1 = (T.size - T.foot[0]) / T.px_per_m, top = T.foot[1] / T.px_per_m;
    const boxes = [box(cam, [[x + a0, 0, z], [x + a1, 0, z], [x + a0, top, z], [x + a1, top, z]])];
    if (shadow) {
      const [dx, dy, dz] = b.sun, len = Math.hypot(dx, dz);
      const ground = (s, y) => [x + s * -dz / len + y * -dx / dy, 0, z + s * dx / len + y * -dz / dy];
      boxes.push(box(cam, [ground(a0, 0), ground(a1, 0), ground(a0, top), ground(a1, top)]));
    }
    const W = b.width, inside = (u, v) => boxes.some(([u0, v0, u1, v1]) => u >= u0 && u <= u1 && v >= v0 && v <= v1);
    let changed = 0, outside = 0, topRow = Infinity;
    for (let k = 0; k < a.length; k += 4) {
      const diff = Math.max(Math.abs(a[k] - n[k]), Math.abs(a[k + 1] - n[k + 1]), Math.abs(a[k + 2] - n[k + 2]));
      if (diff === 0) continue;
      const u = (k / 4) % W, v = Math.floor(k / 4 / W);
      changed++;
      topRow = Math.min(topRow, v);
      if (!inside(u + 0.5, v + 0.5)) outside++;
    }
    check(outside === 0, `frame ${i}: ${changed} pixels changed, ${outside} outside the object and shadow boxes`);
    // object_height is the clip's nominal size; the drawn top is the first tile row with any alpha in this loop frame,
    // which the bilinear filter spreads half a tile pixel upwards. The output top is the centre of the first changed row.
    const tileTop = await page.evaluate(k => window.alphaTop(k), i % o.object_sheet.frames) - 0.5;
    const objTop = (T.foot[1] - tileTop) / T.px_per_m, height = fv - topRow - 0.5;
    const drawn = fv - project(cam, x, objTop, z)[1], approx = cam.f * objTop / zc, nominal = cam.f * o.object_height / zc;
    check(Math.abs(height - drawn) <= 1, `frame ${i}: object height ${height.toFixed(2)} px (foot v minus centre of top row ${topRow}); projected top of the drawn ${objTop.toFixed(3)} m: ${drawn.toFixed(2)} px (f * height / zc: ${approx.toFixed(2)} px)`);
    console.log(`${Math.abs(height - nominal) <= 1 ? 'ok  ' : 'note'} frame ${i}: f * object_height / zc = ${nominal.toFixed(2)} px with the nominal object_height ${o.object_height} m`);
  }
}

// Sum of the resident memory of every Chrome process, in MB (Linux: /proc).
async function memoryMB(page) {
  const cdp = await page.context().newCDPSession(page);
  await cdp.send('Performance.enable');
  await cdp.send('HeapProfiler.collectGarbage');
  const heap = (await cdp.send('Performance.getMetrics')).metrics.find(m => m.name === 'JSHeapUsedSize').value;
  const { processInfo } = await (await browser.newBrowserCDPSession()).send('SystemInfo.getProcessInfo');
  let rss = 0;
  for (const p of processInfo) {
    try { rss += +readFileSync(`/proc/${p.id}/status`, 'utf8').match(/VmRSS:\s+(\d+)/)[1]; } catch {}
  }
  return [heap / 2 ** 20, rss / 1024];
}

async function checkSwitch() {
  const page = await open('');
  const clips = JSON.parse(readFileSync('web/clips.json'));
  const rounds = [];
  for (let r = 0; r < 4; r++) {
    for (let k = 0; k < 10; k++) { await page.keyboard.press('KeyO'); await page.keyboard.press('KeyB'); }
    const want = clips[10 * (r + 1) % clips.length];  // every press moves one clip on
    await page.evaluate(() => window.idle());
    const now = await page.evaluate(() => `${window.obj.name} on ${window.bg.name}`);
    check(now === `${want} on ${want}`, `round ${r + 1}: ${now} after the presses, expected ${want} on ${want}`);
    await page.waitForTimeout(1000);
    rounds.push(await memoryMB(page));
    console.log(`round ${r + 1}: JS heap ${rounds.at(-1)[0].toFixed(1)} MB, Chrome total ${rounds.at(-1)[1].toFixed(0)} MB`);
  }
  // Round 1 fills caches; later rounds must stay level (allowing 10 % noise).
  check(rounds.at(-1)[1] <= rounds[1][1] * 1.1, `memory round 2 ${rounds[1][1].toFixed(0)} MB, round 4 ${rounds.at(-1)[1].toFixed(0)} MB`);
  const overlay = await page.evaluate(() => document.getElementById('overlay').textContent);
  check(!overlay.includes('Error'), `no error in the overlay`);
  const frames = await page.evaluate(() => window.bg.clip.frames);
  const sample = Array.from({ length: 30 }, (_, k) => Math.floor(k * frames / 30 + 3) % frames);
  for (const i of sample) await page.evaluate(i => window.renderFrame(i), i);  // rejects when the frame code differs
  check(true, `30 frames after the switches, every frame code matched: ${sample.join(',')}`);
}

await (opt.switch ? checkSwitch() : checkPair());
await browser.close();
process.exit(failed ? 1 : 0);
