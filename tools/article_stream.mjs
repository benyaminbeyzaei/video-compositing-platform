// For the story article (tools/build_article.py): the page composes one recorded message of a live GPU method, so the
// article shows what arrived and what the page made of it at the same moment. The page's stream (/api/live/stream) is
// answered here, not by tools/serve.py: the recorded hello, then the recorded picture message, nothing else.
// Usage: node tools/article_stream.mjs --port <static server> --dir <folder with hello.json and picture.bin> --frame 75
import { chromium } from 'playwright-core';
import { readFileSync, writeFileSync } from 'node:fs';
import { parseArgs } from 'node:util';

const { values: opt } = parseArgs({ options: { port: { type: 'string' }, dir: { type: 'string' }, frame: { type: 'string', default: '75' },
                                               bg: { type: 'string', default: 'depthpro-dav2.park-v1' }, method: { type: 'string' } } });
const hello = readFileSync(`${opt.dir}/hello.json`, 'utf8'), picture = readFileSync(`${opt.dir}/picture.bin`);

const browser = await chromium.launch({ channel: 'chrome' });
const page = await browser.newPage();
const errors = [];
page.on('pageerror', e => errors.push(e.message));
await page.routeWebSocket(/\/api\/live\/stream$/, ws => ws.onMessage(m => {
  if (JSON.parse(m).type !== 'open') return;
  ws.send(hello);
  ws.send(picture);
}));
await page.goto(`http://127.0.0.1:${opt.port}/web/?bg=${opt.bg}&live=gpu:${opt.method}`);
await page.waitForFunction(() => window.ready && window.obj?.live?.found, null, { timeout: 30000 });
const shown = await page.evaluate(() => window.bg.name);
if (shown !== opt.bg) throw new Error(`the page shows ${shown}, not ${opt.bg} (run tools/build_catalog.py)`);
await page.waitForTimeout(1500);  // the foot is smoothed over a few searches (five a second); the picture does not change
const png = await page.evaluate(async i => {
  await window.renderFrame(i);
  return document.getElementById('view').toDataURL('image/png').split(',')[1];
}, Number(opt.frame));
writeFileSync(`${opt.dir}/composite.png`, Buffer.from(png, 'base64'));
await browser.close();
if (errors.length) throw new Error(`page errors: ${errors.join('; ')}`);
