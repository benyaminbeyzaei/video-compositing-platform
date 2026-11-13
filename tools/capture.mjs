// Saves the live page's frames as PNGs. The server must already run: python3 -m http.server 8000 --bind 127.0.0.1
// Usage: node tools/capture.mjs <name> [--query noobject=1] [--frames 0,45,100] [--port 8000]
import { chromium } from 'playwright-core';
import { existsSync, mkdirSync, readdirSync, writeFileSync } from 'node:fs';
import { parseArgs } from 'node:util';

const { values: opt, positionals: [name] } = parseArgs({
  allowPositionals: true,
  options: { query: { type: 'string', default: '' }, frames: { type: 'string' }, port: { type: 'string', default: '8000' } },
});
if (!name) throw new Error('usage: node tools/capture.mjs <name> [--query ...] [--frames ...] [--port ...]');

const dir = `data/out/${name}`;
if (opt.frames && existsSync(dir) && readdirSync(dir).some(f => f.endsWith('.png') && !opt.frames.split(',').map(Number).includes(parseInt(f))))
  throw new Error(`${dir}/ already holds other frames: use a new name, so a measurement never mixes two captures`);

const browser = await chromium.launch({ channel: 'chrome' });
const page = await browser.newPage();
page.on('pageerror', e => console.error('page error:', e.message));
await page.goto(`http://127.0.0.1:${opt.port}/web/` + (opt.query ? '?' + opt.query : ''));
await page.waitForFunction(() => window.ready);

const total = await page.evaluate(() => window.bg.clip.frames);
const frames = opt.frames ? opt.frames.split(',').map(Number) : [...Array(total).keys()];
mkdirSync(dir, { recursive: true });
for (const i of frames) {
  const png = await page.evaluate(async i => {
    await window.renderFrame(i);
    return document.getElementById('view').toDataURL('image/png').split(',')[1];
  }, i);
  writeFileSync(`${dir}/${String(i).padStart(4, '0')}.png`, Buffer.from(png, 'base64'));
}
console.log(`${frames.length} frames, every frame code matched, saved to ${dir}/`);
await browser.close();
