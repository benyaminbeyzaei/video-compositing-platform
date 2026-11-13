// Benchmarks the live page on an idle machine. The server must already run (web/README.md).
// Usage: node tools/bench.mjs [--window headless|visible|plain|manual] [--query "obj=park-v1&bg=park-v1"] [--runs 3] [--port 8000]
//                              [--args=--ozone-platform=wayland]   (extra Chrome switches, for every window) [--bare]
// --bare: instead of the page, a plain <video> of data/clips/<bg>/atlas.mp4 (30 fps, 150 frames) with no WebGL,
// counting its skipped frames, to tell the cost of the page from the browser's video presentation.
// Before every run it waits (up to 30 min) until no Blender or prep/ process runs and the 1-minute load is under 1.5,
// then measures an empty requestAnimationFrame loop for 10 s in the same window, then ?bench=1.
// Prints one JSON line per run: window, load, empty-loop interval median and share of missed refreshes, bench numbers.
// Windows: visible = Chrome started by Playwright (which adds --disable-backgrounding-occluded-windows,
// --disable-renderer-backgrounding, --disable-background-timer-throttling); plain = the same without those three;
// manual = google-chrome --new-window --user-data-dir=<temp>, as from a terminal, read over a debugging port;
// headless = Chrome's new headless mode on the graphics chip through Vulkan (no display needed).
// Run it from a terminal of the desktop session (DISPLAY / WAYLAND_DISPLAY set) with the screen unlocked:
// on a locked GNOME screen an X (XWayland) window gets one refresh per second.
import { chromium } from 'playwright-core';
import { execSync, spawn } from 'node:child_process';
import { loadavg, tmpdir } from 'node:os';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { parseArgs } from 'node:util';

const { values: opt } = parseArgs({ options: {
  window: { type: 'string', default: 'visible' }, query: { type: 'string', default: 'obj=park-v1&bg=park-v1' },
  runs: { type: 'string', default: '3' }, port: { type: 'string', default: '8000' }, args: { type: 'string', default: '' },
  bare: { type: 'boolean', default: false } } });
const extra = opt.args.split(' ').filter(Boolean);
const THROTTLE = ['--disable-backgrounding-occluded-windows', '--disable-renderer-backgrounding', '--disable-background-timer-throttling'];
const GPU = ['--enable-gpu', '--use-angle=vulkan', '--enable-features=Vulkan'];  // headless otherwise draws in software
const busy = () => { try { return execSync("pgrep -af '[b]lender|python.*[p]rep/|[c]apture\\.mjs'").toString().trim(); } catch { return ''; } };
const sleep = ms => new Promise(r => setTimeout(r, ms));

async function waitIdle() {
  for (const end = Date.now() + 30 * 60e3; ; await sleep(10e3)) {
    const load = loadavg()[0], other = busy();
    if (load < 1.5 && !other) return load;
    if (Date.now() > end) throw new Error(`machine not idle after 30 min: load ${load.toFixed(2)} ${other}`);
  }
}

async function open() {
  if (opt.window !== 'manual') {
    const browser = await chromium.launch({ channel: 'chrome', headless: opt.window === 'headless',
      args: [...(opt.window === 'headless' ? GPU : []), ...extra], ignoreDefaultArgs: opt.window === 'plain' ? THROTTLE : [] });
    return { browser, page: await browser.newPage({ viewport: { width: 1300, height: 800 } }), close: () => browser.close() };
  }
  const port = 9300 + Math.floor(Math.random() * 600);
  const dir = mkdtempSync(join(tmpdir(), 'bench-'));
  const chrome = spawn('google-chrome', ['--new-window', `--user-data-dir=${dir}`,
    `--remote-debugging-port=${port}`, '--no-first-run', ...extra, 'about:blank'], { stdio: 'ignore' });
  for (let i = 0; ; i++) {
    try { const browser = await chromium.connectOverCDP(`http://127.0.0.1:${port}`);
      return { browser, page: browser.contexts()[0].pages()[0], close: async () => {
        await browser.close();
        if (chrome.exitCode === null && chrome.signalCode === null) await new Promise(r => { chrome.once('exit', r); chrome.kill(); });  // the profile is still in use until Chrome exits
        rmSync(dir, { recursive: true, force: true }); } };
    } catch (e) { if (i === 50) { chrome.kill(); rmSync(dir, { recursive: true, force: true }); throw e; } await sleep(200); }
  }
}

// rAF intervals for 10 s on an empty page: the best the window can do.
const emptyLoop = page => page.evaluate(() => new Promise(done => {
  const t = [];
  const tick = now => { t.push(now); if (now - t[0] < 10000) requestAnimationFrame(tick); else done(t); };
  requestAnimationFrame(tick);
})).then(t => {
  const d = t.slice(1).map((v, i) => v - t[i]).sort((a, b) => a - b), med = d[Math.floor(d.length / 2)];
  return { raf_median_ms: +med.toFixed(2), raf_missed: +(d.filter(v => v > 1.5 * med).length / d.length).toFixed(3) };
});

// A plain <video> of the background's atlas, no WebGL: 600 presented frames, skipped frames and frame times.
const bareVideo = (page, src) => page.evaluate(src => new Promise(done => {
  document.body.innerHTML = `<video muted loop src="${src}" style="width:640px"></video>`;
  const v = document.querySelector('video'), ms = [];
  let last = null, skipped = 0;
  const f = (now, m) => {
    const i = Math.round(m.mediaTime * 30) % 150;
    if (last) { skipped += Math.max(0, (i - last[0] + 150) % 150 - 1); ms.push(now - last[1]); }
    last = [i, now];
    if (ms.length < 600) return v.requestVideoFrameCallback(f);
    ms.sort((a, b) => a - b);
    done({ skipped, median: ms[300], p95: ms[570], max: ms.at(-1) });
  };
  v.requestVideoFrameCallback(f);
  v.play();
}), src);

async function benchPage(page) {
  await page.goto(`http://127.0.0.1:${opt.port}/web/?bench=1&${opt.query}`);
  await page.waitForFunction(() => window.benchResult || document.getElementById('overlay').textContent.startsWith('Error'),
    null, { timeout: 120e3 });
  const r = await page.evaluate(() => window.benchResult ?? { error: document.getElementById('overlay').textContent.slice(0, 300) });
  if (r.error) return r;
  // Inside a frame (web/main.js benchLog): median and 95th percentile of each column, and frames the video never presented.
  const [log, fps] = await page.evaluate(() => [window.benchLog, window.bg.clip.fps]);
  const stat = col => { const v = log.map(row => row[col]).filter(x => x !== null).sort((a, b) => a - b);
    return v.length ? [+v[Math.floor(v.length / 2)].toFixed(2), +v[Math.floor(v.length * 0.95)].toFixed(2)] : null; };
  const { renderer, ...numbers } = r;
  return { ...numbers, callback_delay: stat(3), upload: stat(4), draw: stat(5), gpu: stat(6),
    unpresented: log.slice(1).reduce((n, row, i) => n + row[2] - log[i][2] - 1, 0),
    // presented-frame numbers where a frame took more than 1.5 video frames: where the stutter is
    slow_at: log.slice(1).flatMap((row, i) => row[1] - log[i][1] > 1500 / fps ? [i + 1] : []).slice(0, 20), renderer };
}

const bg = new URLSearchParams(opt.query).get('bg') ?? 'lawn-v1';
if (opt.bare) {  // bareVideo counts frames of a 30 fps, 150-frame clip in data/clips/
  const { fps, frames } = JSON.parse(readFileSync(`data/clips/${bg}/clip.json`));
  if (fps !== 30 || frames !== 150) throw new Error(`--bare needs a 30 fps, 150-frame clip; ${bg} has ${fps} fps, ${frames} frames`);
}

for (let run = 0; run < +opt.runs; run++) {
  const load = await waitIdle();
  const { page, close } = await open();
  try {
    await page.goto(opt.bare ? `http://127.0.0.1:${opt.port}/web/clips.json` : 'about:blank');  // bare: the server's origin
    const empty = await emptyLoop(page);
    const r = opt.bare ? { page: 'bare video', ...await bareVideo(page, `/data/clips/${bg}/atlas.mp4`) } : await benchPage(page);
    console.log(JSON.stringify({ window: opt.window + (extra.length ? ' ' + opt.args : ''), query: opt.query,
      load: +load.toFixed(2), ...empty, ...r }));
  } finally {
    await close();
  }
}
