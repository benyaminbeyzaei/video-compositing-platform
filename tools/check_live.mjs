// Checks the live object source (web/README.md, Live object) against known truth. The server must already run.
// Usage: node tools/check_live.mjs [--clip data/live-test/lawn-v1] [--bg park-v1] [--frames 0,5,10,15,20,25] [--port 8000]
//        node tools/check_live.mjs --camera [--clip ...]    the same clip through Chrome's fake camera
// The clip folder comes from tools/make_green.py: green.mp4 and alpha/NNNN.png. Per frame: the frame is keyed when the
// playing video presents it, and the tile's alpha compared with the true alpha: mean absolute error over the tile, inside the
// object's box, and in a band of 3 px around the true edge (alpha 0.5). Then ?bench=1 runs with and without the live
// source for the frame times. --camera: the page with ?live=camera must find the object. Writes <clip>/check_live.json,
// or the file --out names.
import { chromium } from 'playwright-core';
import { execFileSync } from 'node:child_process';
import { existsSync, readdirSync, writeFileSync } from 'node:fs';
import { parseArgs } from 'node:util';

const { values: opt } = parseArgs({ options: {
  clip: { type: 'string', default: 'data/live-test/lawn-v1' }, bg: { type: 'string', default: 'park-v1' },
  frames: { type: 'string', default: '0,5,10,15,20,25' }, port: { type: 'string', default: '8000' },
  camera: { type: 'boolean', default: false }, query: { type: 'string', default: '' },
  'skip-bench': { type: 'boolean', default: false }, out: { type: 'string' } } });
const url = q => `http://127.0.0.1:${opt.port}/web/?${q}`;
// --query: more page values, such as key settings ("t1=0.04&t2=0.2"), for the live page and its benchmark.
const live = `live=${encodeURIComponent(`../${opt.clip}/green.mp4`)}${opt.query ? '&' + opt.query : ''}`;
const GPU = ['--enable-gpu', '--use-angle=vulkan', '--enable-features=Vulkan'];  // as tools/bench.mjs: headless otherwise draws in software

async function open(browser, query, waitBench = false) {
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  await page.goto(url(query));
  await page.waitForFunction(() => window.ready !== undefined, null, { timeout: 60000 });
  const error = await page.evaluate(() => document.getElementById('overlay').textContent.match(/Error: .*/)?.[0]);
  if (error || errors.length) throw new Error(`${query}: ${error ?? errors[0]}`);
  if (waitBench) await page.waitForFunction(() => window.benchResult, null, { timeout: 120000 });
  return page;
}

// In the page, while the video plays: key each wanted frame when it is presented (its frame number from the browser's
// own timestamp, so no seeking is involved) and keep its alpha in window.keyed (n: frames in the loop).
async function collect(page, frames, n) {
  await page.evaluate(([frames, n]) => new Promise((done, fail) => {
    const v = window.obj.live.video, fps = 30;
    window.keyed = {};
    setTimeout(() => fail(new Error(`frames never presented: ${frames.filter(i => !window.keyed[i])}`)), 30000);
    const onFrame = (now, meta) => {
      const i = Math.round(meta.mediaTime * fps) % n;
      if (frames.includes(i) && !window.keyed[i]) window.keyed[i] = window.liveTile();
      if (frames.every(i => window.keyed[i])) done();
      else v.requestVideoFrameCallback(onFrame);
    };
    v.requestVideoFrameCallback(onFrame);
  }), [frames, n]);
}

// In the page: compare the kept alpha of frame i with the true alpha of frame i.
async function score(page, i) {
  return page.evaluate(async ([i, dir]) => {
    const T = 512, a = window.keyed[i];
    const truth = async j => {
      const bm = await createImageBitmap(await (await fetch(`${dir}${String(j).padStart(4, '0')}.png`)).blob(), { premultiplyAlpha: 'none', colorSpaceConversion: 'none' });
      const g = new OffscreenCanvas(T, T).getContext('2d');
      g.drawImage(bm, 0, 0);
      const d = g.getImageData(0, 0, T, T).data, t = new Uint8Array(T * T);
      for (let k = 0; k < t.length; k++) t[k] = d[4 * k];  // a grey PNG: the value in every channel
      return t;
    };
    const t = await truth(i);
    // The band: pixels within 3 px of a pixel whose 0.5 side differs from a neighbour's.
    const inside = k => t[k] >= 128, edge = new Uint8Array(T * T), band = new Uint8Array(T * T), R = 3;
    for (let y = 0; y < T; y++) for (let x = 0; x < T; x++) {
      const k = y * T + x;
      if ((x + 1 < T && inside(k) !== inside(k + 1)) || (y + 1 < T && inside(k) !== inside(k + T))) edge[k] = 1;
    }
    for (let y = 0; y < T; y++) for (let x = 0; x < T; x++) if (edge[y * T + x])
      for (let dy = -R; dy <= R; dy++) for (let dx = -R; dx <= R; dx++) {
        const yy = y + dy, xx = x + dx;
        if (yy >= 0 && yy < T && xx >= 0 && xx < T) band[yy * T + xx] = 1;
      }
    let x0 = T, y0 = T, x1 = -1, y1 = -1;
    for (let k = 0; k < t.length; k++) if (t[k]) { const x = k % T, y = Math.floor(k / T);
      x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
    const inBox = k => { const x = k % T, y = Math.floor(k / T); return x >= x0 && x <= x1 && y >= y0 && y <= y1; };
    const mean = (t, use, f = (a, b) => Math.abs(a - b)) => {
      let s = 0, c = 0;
      for (let k = 0; k < t.length; k++) if (use(k)) { s += f(a[k], t[k]) / 255; c++; }
      return +(s / c).toFixed(5);
    };
    const tile = window.obj.clip.tile;
    return { frame: i, mae_tile: mean(t, () => true), mae_box: mean(t, inBox), mae_band: mean(t, k => band[k]),
             bias_band: mean(t, k => band[k], (a, b) => a - b), band_pixels: band.reduce((s, b) => s + b, 0),
             true_top: y0, true_bottom: y1 + 1,
             found_foot: tile.foot.map(v => +v.toFixed(1)), found_height: +(tile.px_per_m * window.obj.clip.object_height).toFixed(1) };
  }, [i, `/${opt.clip}/alpha/`]);
}

const result = { clip: opt.clip, bg: opt.bg, date: new Date().toISOString() };
if (opt.camera) {
  // Chrome's fake camera plays a .y4m file in a loop; made once from the green clip.
  const y4m = `${opt.clip}/green.y4m`;
  if (!existsSync(y4m)) execFileSync('ffmpeg', ['-v', 'error', '-i', `${opt.clip}/green.mp4`, '-pix_fmt', 'yuv420p', y4m]);
  const browser = await chromium.launch({ channel: 'chrome', args: [...GPU, '--use-fake-ui-for-media-stream',
    '--use-fake-device-for-media-stream', `--use-file-for-fake-video-capture=${y4m}`] });
  const page = await open(browser, `bg=${opt.bg}&live=camera${opt.query ? '&' + opt.query : ''}`);
  await page.waitForTimeout(2000);
  result.camera = await page.evaluate(() => {
    const L = window.obj.live, v = L.video;
    return { found: L.found, video: `${v.videoWidth}x${v.videoHeight}`, track: v.srcObject.getVideoTracks()[0].label,
             foot: window.obj.clip.tile.foot.map(x => +x.toFixed(1)), height: +(window.obj.clip.tile.px_per_m * window.obj.clip.object_height).toFixed(1) };
  });
  await page.screenshot({ path: `${opt.clip}/camera.png` });
  console.log(JSON.stringify(result.camera));
  await browser.close();
  writeFileSync(`${opt.clip}/check_live_camera.json`, JSON.stringify(result, null, 2));
  process.exit(result.camera.found ? 0 : 1);
}

const browser = await chromium.launch({ channel: 'chrome', args: GPU });
const page = await open(browser, `bg=${opt.bg}&${live}`);
const n = readdirSync(`${opt.clip}/alpha`).length;
result.query = opt.query;
result.frames = [];
const frames = opt.frames.split(',').map(Number);
await collect(page, frames, n);
for (const i of frames) {
  result.frames.push(await score(page, i));
  console.log(JSON.stringify(result.frames.at(-1)));
}
const mean = k => +(result.frames.reduce((s, f) => s + f[k], 0) / result.frames.length).toFixed(5);
result.mae_tile = mean('mae_tile');
result.mae_box = mean('mae_box');
result.mae_band = mean('mae_band');
result.bias_band = mean('bias_band');
await page.close();
console.log(`mean alpha error: tile ${result.mae_tile}, object box ${result.mae_box}, edge band ${result.mae_band} (bias ${result.bias_band})`);

// Frame times: the benchmark replays the background's walk for 600 video frames, with the live object and with the
// background's own object; liveMs: CPU time of each key pass (and of each foot search, about five a second).
result.bench = {};
if (!opt['skip-bench']) for (const [name, query] of [['live', `bg=${opt.bg}&${live}&bench=1`], ['prepared', `obj=${opt.bg}&bg=${opt.bg}&bench=1`]]) {
  const p = await open(browser, query, true);
  result.bench[name] = await p.evaluate(() => {
    const pick = (xs, q) => { const s = [...xs].sort((a, b) => a - b); return s.length ? +s[Math.floor(q * (s.length - 1))].toFixed(3) : null; };
    const gpu = window.benchLog.map(r => r[6]).filter(x => x !== null);
    const L = window.obj.live;
    return { ...window.benchResult, gpu_ms_median: pick(gpu, 0.5), gpu_ms_p95: pick(gpu, 0.95),
             ...(L ? { key_ms_median: pick(L.keyMs, 0.5), key_ms_p95: pick(L.keyMs, 0.95), find_ms_median: pick(L.findLog, 0.5),
                       find_ms_max: pick(L.findLog, 1), keyed_frames: L.keyMs.length } : {}) };
  });
  console.log(name, JSON.stringify(result.bench[name]));
  await p.close();
}
await browser.close();
if (!opt['skip-bench']) writeFileSync(opt.out ?? `${opt.clip}/check_live.json`, JSON.stringify(result, null, 2));
