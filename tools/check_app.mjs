// Checks the studio client (app/) in Chrome. The server must already run (web/README.md), the catalogue be built.
// Usage: node tools/check_app.mjs [--port 8000] [--shots data/out/app-shots]
// Without --shots: keyboard use of the Library, the Stage's controls and switches, and no console errors or failed
// requests on any view; exits with 1 when a check fails. --shots: screenshots of every view, both widths, both themes.
import { chromium } from 'playwright-core';
import { mkdirSync } from 'node:fs';
import { parseArgs } from 'node:util';

const { values: opt } = parseArgs({ options: { port: { type: 'string', default: '8000' }, shots: { type: 'string' } } });
const base = `http://127.0.0.1:${opt.port}/app/`;
const browser = await chromium.launch({ channel: 'chrome', args: ['--autoplay-policy=no-user-gesture-required'] });
let failed = false;
const check = (ok, text) => { console.log(`${ok ? 'ok  ' : 'FAIL'} ${text}`); if (!ok) failed = true; };
const problems = [], optional = new Set();

async function open(hash = '', { width = 1440, height = 900, scheme = 'light' } = {}) {
  const page = await browser.newPage({ viewport: { width, height }, colorScheme: scheme });
  page.on('pageerror', e => problems.push(`page error: ${e.message}`));
  // The embedded page (web/) asks for optional files and takes a 404 as "not there" (track.json, light.json,
  // web/clips/<bg>.json, a normal sheet), and drops its own blob URLs on a switch; those are listed, not counted.
  page.on('console', m => { if (m.type() === 'error' && !m.text().includes('status of 404')) problems.push(`console: ${m.text()} (${page.url()})`); });
  // A load the browser gave up because the view moved on (ERR_ABORTED: a poster when the cards are redrawn) is not a failure.
  page.on('requestfailed', r => { if (!r.url().startsWith('blob:') && r.failure()?.errorText !== 'net::ERR_ABORTED') problems.push(`request failed: ${r.url()} ${r.failure()?.errorText}`); });
  page.on('response', r => { if (r.status() >= 400) (r.frame() !== page.mainFrame() && r.status() === 404 ? optional : problems).add?.(r.url()) ?? problems.push(`HTTP ${r.status()}: ${r.url()}`); });
  await page.goto(base + hash);
  await page.waitForSelector('main > *');
  return page;
}
const stageReady = page => page.waitForFunction(() => document.getElementById('pos')?.textContent.startsWith('Position'), null, { timeout: 30000 });
const frameState = page => page.frames()[1].evaluate(() => ({ x: window.state.x, z: window.state.z }));
// The sum of the frame's pixels at background frame 60, the object at walk position 60 (window.renderFrame stops the clock).
const pixels = page => page.frames()[1].evaluate(async () => {
  await window.idle();
  await window.renderFrame(60);
  const v = document.getElementById('view'), c = new OffscreenCanvas(v.width, v.height), g = c.getContext('2d');
  g.drawImage(v, 0, 0);
  return g.getImageData(0, 0, v.width, v.height).data.reduce((a, b) => a + b, 0);
});

const VIEWS = ['library', 'process/bg/eval-park-bg', 'process/obj/plain-obj', 'process/bg/park-v1', 'process/obj/park-v1',
               'process/obj/eval-park-obj', 'process/bg/p017-garden', 'stage/park-v1/park-v1'];

if (opt.shots) {
  mkdirSync(opt.shots, { recursive: true });
  for (const [width, height] of [[1440, 900], [390, 844]]) for (const scheme of ['light', 'dark']) for (const view of VIEWS) {
    const page = await open('#' + view, { width, height, scheme });
    if (view.startsWith('stage')) { await stageReady(page); await page.waitForTimeout(800); }
    else await page.waitForTimeout(600);
    await page.screenshot({ path: `${opt.shots}/${view.replaceAll('/', '_')}-${width}-${scheme}.png`, fullPage: !view.startsWith('stage') || width < 600 });
    await page.close();
  }
  console.log(`screenshots in ${opt.shots}/`);
} else {
  // Library: every card has a title, a description and a preview; keyboard alone reaches each card and Compose.
  const page = await open('#library');
  const cards = await page.$$eval('.card', cs => cs.map(c => ({ title: c.querySelector('.title')?.textContent.trim(),
    text: c.querySelector('p')?.textContent.trim(), preview: c.querySelector('video')?.getAttribute('src') })));
  check(cards.length >= 9 && cards.every(c => c.title && c.text && c.preview), `${cards.length} cards, each with a title, a description and a preview`);
  const reached = new Set();
  for (let k = 0; k < 80; k++) {
    await page.keyboard.press('Tab');
    reached.add(await page.evaluate(() => { const a = document.activeElement;
      return a.classList.contains('title') ? 'card:' + a.textContent.trim() : a.id === 'compose' ? 'compose' : ''; }));
  }
  check(cards.every(c => reached.has('card:' + c.title)), 'Tab reaches every card');
  check(reached.has('compose'), 'Tab reaches the Compose button');
  await page.focus('.card[data-shelf="bg"][data-item="park"] .title');
  await page.keyboard.press('Enter');
  await page.focus('.card[data-shelf="obj"][data-item="fox-towards"] .title');
  await page.keyboard.press('Enter');
  check(await page.$eval('#compose', a => a.getAttribute('aria-disabled') === 'false' && a.getAttribute('href') === '#stage/park-v1/park-v1'),
    'Enter selects a background and an object; Compose is enabled');
  for (const view of VIEWS.slice(1, -1)) { await page.goto(base + '#' + view); await page.waitForSelector('.step'); await page.waitForTimeout(300); }

  // Stage: Compose shows the object; pad and keys move it; switches change the picture; light; status; switching; reference.
  await page.goto(base + '#library');
  await page.reload();  // a fresh selection
  await page.waitForSelector('.card');
  await page.click('.card[data-shelf="bg"][data-item="park"] .title');
  await page.click('.card[data-shelf="obj"][data-item="fox-towards"] .title');
  await page.click('#compose');
  await stageReady(page);
  const f = () => page.frames()[1];
  check(await f().evaluate(() => window.obj?.name === 'park-v1' && window.bg?.name === 'park-v1'), 'Compose opens the stage with the chosen pair');
  check(await f().evaluate(() => getComputedStyle(document.getElementById('controls')).display === 'none' &&
    getComputedStyle(document.getElementById('overlay')).display === 'none'), 'embed=1: the old lists and overlay are hidden');
  let s0 = await frameState(page);
  const pad = await page.$('.pad .up');
  const box = await pad.boundingBox();
  await page.mouse.move(box.x + 5, box.y + 5); await page.mouse.down(); await page.waitForTimeout(600); await page.mouse.up();
  let s1 = await frameState(page);
  check(s1.z > s0.z + 0.5, `the on-screen pad moves it away: Z ${s0.z.toFixed(2)} -> ${s1.z.toFixed(2)}`);
  await page.locator('body').click({ position: { x: 5, y: 300 } });
  await page.keyboard.down('KeyD'); await page.waitForTimeout(500); await page.keyboard.up('KeyD');
  const s2 = await frameState(page);
  check(s2.x > s1.x + 0.5, `the D key moves it right: X ${s1.x.toFixed(2)} -> ${s2.x.toFixed(2)}`);
  await page.frames()[1].evaluate(() => { dispatchEvent(new KeyboardEvent('keydown', { code: 'KeyB' })); dispatchEvent(new KeyboardEvent('keydown', { code: 'KeyO' })); });
  await page.waitForTimeout(500);
  check(await f().evaluate(() => window.bg.name === 'park-v1' && window.obj.name === 'park-v1'), 'embed=1: B and O inside the frame do not switch the pair');
  for (let k = 0; k < 6; k++) await page.click('[data-press="Semicolon"]');
  await page.waitForFunction(() => document.getElementById('turn').textContent.startsWith('Turned'));
  const turned = await page.$eval('#turn', e => e.textContent), lit = await pixels(page);
  await page.click('[data-press="KeyL"]');
  check(turned.startsWith('Turned 30° left') && lit !== await pixels(page), `the light buttons turn the light and its shadow: "${turned}"`);
  for (const id of ['shadow', 'occlusion', 'light', 'bgrelight', 'plain']) {
    const el = await page.$(`[data-switch="${id}"]`);
    if (await el.isDisabled()) { check(true, `switch ${id}: disabled for this pair (${await page.$eval(`[data-switch="${id}"] + *`, e => e?.textContent ?? '')})`); continue; }
    if (id === 'bgrelight') await page.click('[data-press="Quote"]');  // the background follows only a turned light
    const before = await pixels(page), again = await pixels(page);
    await el.click();
    await page.waitForTimeout(300);
    const after = await pixels(page);
    check(before === again && before !== after, `switch ${id} changes the picture (pixel sum ${before} -> ${after})`);
    await el.click();
    await page.waitForTimeout(300);
    if (id === 'bgrelight') await page.click('[data-press="KeyL"]');
  }
  // The light switch acts only where the light changes: the cloud clip.
  await page.selectOption('#pick-bg', 'lawn-cloud-v1');
  await page.frames()[1].waitForFunction(() => window.bg?.name === 'lawn-cloud-v1', null, { timeout: 30000 });
  await page.waitForFunction(() => !document.querySelector('[data-switch="light"]').disabled, null, { timeout: 30000 });
  { const p0 = await pixels(page), el = await page.$('[data-switch="light"]');
    await el.click(); await page.waitForTimeout(300);
    const p1 = await pixels(page);
    check(p0 !== p1, `switch light changes the picture on lawn-cloud-v1 (pixel sum ${p0} -> ${p1})`);
    await el.click(); await page.waitForTimeout(300); }
  await page.selectOption('#pick-bg', 'park-v1');
  await page.frames()[1].waitForFunction(() => window.bg?.name === 'park-v1', null, { timeout: 30000 });
  await page.waitForTimeout(500);
  check((await page.$eval('#estimated', e => e.textContent)).startsWith('Nothing estimated'), 'status for park-v1 on park-v1: nothing estimated');
  await page.selectOption('#pick-bg', 'eval-park-bg');
  await page.waitForFunction(() => document.getElementById('estimated').textContent.includes('camera (low confidence'), null, { timeout: 30000 });
  check(true, `switching the background on the stage: "${await page.$eval('#estimated', e => e.textContent)}"`);
  await page.selectOption('#pick-obj', 'plain-obj');
  await page.waitForFunction(() => document.querySelector('iframe').contentWindow.obj?.name === 'plain-obj', null, { timeout: 30000 });
  check(true, 'switching the object on the stage');
  check(await page.$eval('#reference', e => e.disabled), 'no reference for a background from a plain video');
  await page.selectOption('#pick-bg', 'park-v1');
  await page.selectOption('#pick-obj', 'park-v1');
  await page.waitForTimeout(300);
  await page.click('#reference');
  await page.waitForFunction(() => { const v = document.querySelector('#ref video'); return !document.getElementById('ref').hidden && v.readyState >= 2 && v.src.endsWith('data/clips/park-v1/reference.mp4'); }, null, { timeout: 15000 });
  check(true, 'the Reference toggle shows data/clips/park-v1/reference.mp4 beside the stage');
  await page.close();
  // A missing catalogue says what to run (the file is hidden from this page only; nothing on disk changes).
  const empty = await browser.newPage();
  await empty.route('**/data/catalog/catalog.json', r => r.fulfill({ status: 404, body: 'not found' }));
  await empty.goto(base);
  await empty.waitForSelector('.empty');
  check((await empty.textContent('main')).includes('tools/build_catalog.py'), 'a missing catalogue says to run tools/build_catalog.py');
  if (process.env.EMPTY_SHOT) await empty.screenshot({ path: process.env.EMPTY_SHOT });
  await empty.close();
  console.log(`note optional files the embedded page asked for and did not find: ${[...optional].map(u => u.replace(base.replace('app/', ''), '')).join(', ')}`);
  check(problems.length === 0, `no console errors or failed requests${problems.length ? ':\n  ' + problems.join('\n  ') : ''}`);
}
await browser.close();
process.exit(failed ? 1 : 0);
