// Checks the live page for one object/background pair. The server must already run (see web/README.md).
// Usage: node tools/check_page.mjs --obj meadow-v1 --bg lawn-v1 [--frames 0,100] [--port 8000]
//        node tools/check_page.mjs --switch [--port 8000]
//        node tools/check_page.mjs --setup --obj lawn-v1 --bg lawn-v1-prepared [--port 8000]
// Per frame: the foot pixel in the H overlay against the formula in render/README.md, the object's height in
// pixels against f * object_height / zc, and the pixels that differ from ?noobject=1 outside the object and shadow boxes.
// --switch: four rounds of ten O and ten B presses, memory after each round, then 30 frames whose frame code must match.
// --setup: every set-up key with and without Shift changes its value by its step; f keeps the horizon row, H the foot pixel.
import { chromium } from 'playwright-core';
import { readFileSync } from 'node:fs';
import { parseArgs } from 'node:util';

const { values: opt } = parseArgs({ options: {
  obj: { type: 'string' }, bg: { type: 'string' }, frames: { type: 'string', default: '0,100' },
  port: { type: 'string', default: '8000' }, switch: { type: 'boolean', default: false },
  setup: { type: 'boolean', default: false } } });
const url = q => `http://127.0.0.1:${opt.port}/web/?${q}`;
const browser = await chromium.launch({ channel: 'chrome' });
let failed = false;
const check = (ok, text) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${text}`); if (!ok) failed = true; };

async function open(query) {
  const page = await browser.newPage();
  page.on('pageerror', e => check(false, `page error: ${e.message}`));
  // A 404 is an optional file (track.json, web/clips/<bg>.json); a missing required file shows in the overlay instead.
  page.on('console', m => { if (m.type() === 'error' && !m.text().includes('status of 404')) check(false, `console error: ${m.text()}`); });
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
  const query = `obj=${opt.obj}&bg=${opt.bg}`;
  const page = await open(query), plain = await open(query + '&noobject=1');
  // Clips and set-up values as the page uses them (estimate, web/clips/<bg>.json, then localStorage).
  const { o, b, setup } = await page.evaluate(() => ({ o: window.obj.clip, b: window.bg.clip, setup: window.setup }));
  const cam = { ...b.camera, theta_deg: setup.theta_deg, f: setup.f };
  await page.keyboard.press('KeyH');
  await page.evaluate(async () => {  // window.alphaTop(k): first row of loop frame k with any alpha
    const bm = await createImageBitmap(await (await fetch(window.obj.dir + 'object_sheet.png')).blob(), { premultiplyAlpha: 'none' });
    const g = new OffscreenCanvas(bm.width, bm.height).getContext('2d');
    g.drawImage(bm, 0, 0);
    const s = window.obj.sheet;
    window.alphaTop = k => {
      const d = g.getImageData((k % s.columns) * s.tile, Math.floor(k / s.columns) * s.tile, s.tile, s.tile).data;
      for (let i = 3; i < d.length; i += 4) if (d[i] > 0) return Math.floor(i / 4 / s.tile);
    };
  });
  console.log(`object ${opt.obj} on background ${opt.bg}, set-up ${JSON.stringify(setup)}`);
  for (const i of opt.frames.split(',').map(Number)) {
    const [a, n] = [await grab(page, i), await grab(plain, i)];
    const { x, z } = await page.evaluate(() => window.state);
    const text = await page.evaluate(() => document.getElementById('overlay').textContent);
    const [, su, sv] = text.match(/foot u ([\d.-]+)\s+v ([\d.-]+)/);
    const [fu, fv, zc] = project(cam, x, 0, z);
    check(Math.abs(su - fu) <= 0.01 && Math.abs(sv - fv) <= 0.01,
          `frame ${i}: foot in overlay (${su}, ${sv}), formula (${fu.toFixed(3)}, ${fv.toFixed(3)}) at X ${x.toFixed(3)} Z ${z.toFixed(3)}`);

    // The card spans the whole tile: a from -foot.x to size - foot.x pixels, y from 0 to foot.y pixels.
    const T = o.tile, ppm = T.px_per_m * (o.object_height / setup.object_height);
    const a0 = -T.foot[0] / ppm, a1 = (T.size - T.foot[0]) / ppm, top = T.foot[1] / ppm;
    const boxes = [box(cam, [[x + a0, 0, z], [x + a1, 0, z], [x + a0, top, z], [x + a1, top, z]])];
    const [dx, dy, dz] = setup.sun, len = Math.hypot(dx, dz);
    const ground = (s, y) => [x + s * -dz / len + y * -dx / dy, 0, z + s * dx / len + y * -dz / dy];
    boxes.push(box(cam, [ground(a0, 0), ground(a1, 0), ground(a0, top), ground(a1, top)]));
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
    const objTop = (T.foot[1] - tileTop) / ppm, height = fv - topRow - 0.5;
    const drawn = fv - project(cam, x, objTop, z)[1], approx = cam.f * objTop / zc, nominal = cam.f * setup.object_height / zc;
    // 1.5 px, not 1: besides the whole-row rounding (up to 1 px), the first tile row with any alpha holds only 3 to 24
    // of 255 (an anti-aliased edge), which on screen often changes no 8-bit pixel, so the first changed row can sit
    // lower still. Measured on park-v1, meadow-v1 and a prepared fox (plan 016): always lower, by up to 1.37 px.
    if (!changed) { console.log(`skip frame ${i}: no pixel changed (the object is hidden), no height to measure`); continue; }
    check(height <= drawn + 0.5 && drawn - height <= 1.5, `frame ${i}: object height ${height.toFixed(2)} px (foot v minus centre of top row ${topRow}); projected top of the drawn ${objTop.toFixed(3)} m: ${drawn.toFixed(2)} px (f * height / zc: ${approx.toFixed(2)} px)`);
    console.log(`${Math.abs(height - nominal) <= 1 ? 'ok  ' : 'note'} frame ${i}: f * object_height / zc = ${nominal.toFixed(2)} px with the nominal object_height ${setup.object_height} m`);
  }
  if (await page.evaluate(() => !!window.bg.light?.[0]?.gain)) {  // estimated light: 8 to its cap must not make 0 / 0 (NaN, drawn black)
    for (let k = 0; k < 30; k++) await page.keyboard.press('Digit8');
    const i = +opt.frames.split(',')[0], [a, n] = [await grab(page, i), await grab(plain, i)];
    let black = 0;
    for (let k = 0; k < a.length; k += 4) if (a[k] + a[k + 1] + a[k + 2] === 0 && n[k] + n[k + 1] + n[k + 2] > 0) black++;
    const shadow = await page.evaluate(() => window.setup.shadow);
    check(black === 0, `frame ${i}, shadow key 8 to its cap ${shadow.join(' ')}: ${black} pixels black where the background is not`);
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
  const list = sel => page.$$eval(`#${sel} option`, o => o.map(x => x.value));  // objects and backgrounds differ
  const objs = await list('obj'), bgs = await list('bg');
  const rounds = [];
  for (let r = 0; r < 4; r++) {
    for (let k = 0; k < 10; k++) { await page.keyboard.press('KeyO'); await page.keyboard.press('KeyB'); }
    const want = `${objs[10 * (r + 1) % objs.length]} on ${bgs[10 * (r + 1) % bgs.length]}`;  // every press moves one clip on
    await page.evaluate(() => window.idle());
    const now = await page.evaluate(() => `${window.obj.name} on ${window.bg.name}`);
    check(now === want, `round ${r + 1}: ${now} after the presses, expected ${want}`);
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

async function checkSetup() {
  const page = await open(`obj=${opt.obj}&bg=${opt.bg}`);
  const read = () => page.evaluate(() => {
    const s = window.setup, [x, y, z] = s.sun;
    return { horizon: window.bg.clip.camera.cy - s.f * Math.tan(s.theta_deg * Math.PI / 180), f: s.f, H: s.object_height,
             compass: Math.atan2(x, z) * 180 / Math.PI, height: Math.atan2(y, Math.hypot(x, z)) * 180 / Math.PI,
             shadow: s.shadow[0], foot: window.project(window.state.x, 0, window.state.z) };
  });
  const keys = [['BracketLeft', 'horizon', -1], ['BracketRight', 'horizon', 1], ['Minus', 'H', -0.01], ['Equal', 'H', 0.01],
    ['Comma', 'f', -10], ['Period', 'f', 10], ['Semicolon', 'compass', -5], ['Quote', 'compass', 5],
    ['Digit9', 'height', -2], ['Digit0', 'height', 2], ['Digit7', 'shadow', -0.02], ['Digit8', 'shadow', 0.02]];
  for (const [key, field, step] of keys) for (const shift of [false, true]) {
    const a = await read();
    await page.keyboard.press(shift ? `Shift+${key}` : key);
    if (field === 'compass' || field === 'height') await page.keyboard.press('KeyP');  // light keys turn the light; P makes it the set-up sun
    const b = await read(), want = shift ? step / 10 : step;
    check(Math.abs(b[field] - a[field] - want) < 1e-9, `${shift ? 'Shift+' : ''}${key}: ${field} changed by ${(b[field] - a[field]).toFixed(6)}, step ${want}`);
    if (field === 'f') check(Math.abs(b.horizon - a.horizon) < 0.01, `  horizon row moved ${(b.horizon - a.horizon).toExponential(1)} px`);
    if (field === 'H') check(Math.hypot(b.foot[0] - a.foot[0], b.foot[1] - a.foot[1]) < 1e-9, `  foot pixel unchanged`);
  }
  await page.keyboard.press('KeyP');  // save, then a reload must show the same values
  const saved = await page.evaluate(() => window.setup), text = JSON.parse(await page.inputValue('#save textarea'));
  check(JSON.stringify(text) === JSON.stringify({ setup: { theta_deg: saved.theta_deg, f: saved.f, sun: saved.sun, shadow: saved.shadow },
        objects: { [opt.obj]: { object_height: saved.object_height } } }), 'P: the text box holds the values in use');
  await page.reload();
  await page.waitForFunction(() => window.ready);
  check(JSON.stringify(await page.evaluate(() => window.setup)) === JSON.stringify(saved), 'after P and a reload: the same values');
}

await (opt.setup ? checkSetup() : opt.switch ? checkSwitch() : checkPair());
await browser.close();
process.exit(failed ? 1 : 0);
