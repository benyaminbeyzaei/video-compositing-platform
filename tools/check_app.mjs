// Checks the studio client (app/) in Chrome. The server must already run (web/README.md), the catalogue be built.
// Usage: node tools/check_app.mjs [--port 8000] [--shots data/out/app-shots]
// Without --shots: keyboard use of the Library, the Configs and Compare views, the Stage's controls and switches, switching
// configs on the Stage, the live stage with the test video and without camera permission, and no console errors or failed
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
// Every real config has run (plan 034), so the pages get the catalogue plus one made-up config with no runs that never ran,
// for the notices that show the commands to make and score it.
const FAKE = 'never-run';
async function withFakeConfig(route) {
  const catalog = await (await route.fetch()).json();
  const c = catalog.configs.find(c => c.name === 'depth-fit');
  catalog.configs.push({ ...c, name: FAKE, title: 'Never run', untested: true, runs: {}, cost: null, result: null });
  await route.fulfill({ json: catalog });
}

async function open(hash = '', { width = 1440, height = 900, scheme = 'light' } = {}) {
  const page = await browser.newPage({ viewport: { width, height }, colorScheme: scheme });
  if (!opt.shots) await page.route('**/data/catalog/catalog.json', withFakeConfig);  // screenshots show the real catalogue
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

const VIEWS = ['library', 'process/bg/default.park-v1', 'process/obj/plain-obj', 'process/bg/park-v1', 'process/obj/park-v1',
               'process/obj/default.park-v1-obj', 'process/bg/p017-garden', 'configs', 'compare', 'stage/park-v1/park-v1/default',
               'stage/live-chroma.park-v1/live:test/live-chroma'];
const STEPS = VIEWS.filter(v => v.startsWith('process'));

if (opt.shots) {
  mkdirSync(opt.shots, { recursive: true });
  for (const [width, height] of [[1440, 900], [390, 844]]) for (const scheme of ['light', 'dark']) for (const view of VIEWS) {
    const page = await open('#' + view, { width, height, scheme });
    if (view.startsWith('stage')) { await stageReady(page); await page.waitForTimeout(800); }
    else await page.waitForTimeout(600);
    await page.screenshot({ path: `${opt.shots}/${view.replaceAll(/[/:]/g, '_')}-${width}-${scheme}.png`, fullPage: !view.startsWith('stage') || width < 600 });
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
  check(await page.$eval('#compose', a => a.getAttribute('aria-disabled') === 'false' && a.getAttribute('href') === '#stage/park-v1/park-v1/default'),
    'Enter selects a background and an object; Compose is enabled');
  for (const view of STEPS) { await page.goto(base + '#' + view); await page.waitForSelector('.step'); await page.waitForTimeout(300); }
  // The Library follows the config chosen at the top: the park card shows that config's run, or the command to make it.
  await page.goto(base + '#library');
  await page.selectOption('#library-config', 'depth-fit');
  check(await page.$eval('.card[data-shelf="bg"][data-item="park"]', c => c.querySelector('[data-version="depth-fit.park-v1"]') !== null),
    'the Library shows the chosen config’s run of the park');
  await page.selectOption('#library-config', FAKE);
  check((await page.textContent('.card[data-shelf="bg"][data-item="park"] .run-missing')).includes(`--config ${FAKE} --background park-v1`),
    'a missing run shows the command to make it');
  await page.selectOption('#library-config', 'default');

  // Configs: every config is a card with its type, methods, cost and verdict; untested ones say so.
  await page.goto(base + '#configs');
  await page.waitForSelector('.config');
  const configs = await page.$$eval('.config', cs => cs.map(c => ({ id: c.id, badge: c.querySelector('.badge').textContent,
    methods: c.querySelectorAll('.methods li').length, verdict: c.querySelector('.verdict').textContent, cost: c.querySelector('.verdict + p').textContent, text: c.textContent })));
  check(configs.length >= 7 && configs.every(c => ['Prepared', 'Live'].includes(c.badge) && c.methods >= 7 && c.verdict),
    `${configs.length} config cards, each with a type, its methods and a verdict`);
  const card = id => configs.find(c => c.id === 'config-' + id);
  check(card('default').verdict.startsWith('Not real time: prepared ahead.') && card('default').verdict.includes('Cutting the object out takes')
    && card('default').verdict.includes('on the cluster ('), `default: "${card('default').verdict}"`);
  check(card('live-chroma').badge === 'Live' && card('live-chroma').verdict.startsWith('Real time: no on the laptop (')
    && card('live-chroma').verdict.includes('the page draws 19 of 20 frames within'), `live-chroma: "${card('live-chroma').verdict}"`);
  check(card('depthpro2').cost.startsWith('Preparation took') && card('depthpro2').cost.includes('ran on the cluster (')
    && card('depthpro2').cost.includes('the rest on the laptop ('), `depthpro2 names the machine of each stage: "${card('depthpro2').cost}"`);
  const jargon = configs.filter(c => /park-v1|budget|percentile|p95/i.test(c.verdict + c.cost)).map(c => c.id);
  check(!jargon.length, `no folder names, "budget" or "percentile" in the real-time and cost text${jargon.length ? `: ${jargon}` : ''}`);
  check(card('depth-fit').text.includes('Depth for hiding fit on cluster changed'), 'depth-fit marks its changed stage');
  check(card(FAKE).text.includes('Untested') && card(FAKE).verdict.includes('never run') && card(FAKE).text.includes(`prep/run.py --config ${FAKE}`),
    'an untested config says so and shows the command to run it');
  await page.click('#config-default summary');
  check(await page.$$eval('#config-default table.stages tbody tr', rs => rs.length) === 9, 'opening a card shows the table of its nine stages');

  // Compare: default against depth-fit, same camera rows, different depth rows, the better side the right way round.
  await page.goto(base + '#compare');
  await page.waitForSelector('.compare-table');
  const row = key => page.$$eval('.compare-table tbody tr', (rs, key) => [...(rs.find(r => r.querySelector('th code')?.textContent === key)
    ?.querySelectorAll('td') ?? [])].map(t => t.textContent), key);
  const col = (await page.$$eval('.compare-table thead th', hs => hs.map(h => h.textContent))).findIndex(t => t.startsWith('Depth by scale fit')) - 1;
  const [horizon, order, edge] = [await row('camera.horizon_px'), await row('depth.order_pct'), await row('depth.edge_px')];
  check(horizon[col].includes('same'), `camera.horizon_px: depth-fit "${horizon[col]}"`);
  check(order[col].includes('worse') && parseFloat(order[col]) < parseFloat(order[0]), `depth.order_pct (higher is better): default ${order[0]}, depth-fit "${order[col]}"`);
  check(edge[col].includes('worse') && parseFloat(edge[col]) > parseFloat(edge[0]), `depth.edge_px (lower is better): default ${edge[0]}, depth-fit "${edge[col]}"`);
  await page.click(`.compare-table tbody tr:has(code:text-is("depth.order_pct")) td:nth-of-type(${col + 1}) a`);
  await stageReady(page);
  check(await page.frames()[1].evaluate(() => window.bg?.name === 'depth-fit.park-v1'), 'a Compare cell opens its case with that config on the Stage');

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
  await page.selectOption('#pick-bg', 'default.park-v1');
  await page.waitForFunction(() => document.getElementById('estimated').textContent.includes('camera (low confidence'), null, { timeout: 30000 });
  check(true, `switching the background on the stage: "${await page.$eval('#estimated', e => e.textContent)}"`);
  await page.selectOption('#pick-obj', 'default.park-v1-obj');
  await page.waitForFunction(() => document.querySelector('iframe').contentWindow.obj?.name === 'default.park-v1-obj', null, { timeout: 30000 });
  check(true, 'switching the object on the stage');
  // Two prepared configs on the same spot: the object keeps its place.
  await page.click('[data-press="KeyL"]');
  await page.locator('body').click({ position: { x: 5, y: 300 } });
  await page.keyboard.down('KeyA'); await page.waitForTimeout(400); await page.keyboard.up('KeyA');
  await page.waitForTimeout(300);
  const before = await frameState(page);
  await page.selectOption('#pick-config', 'depth-fit');
  await page.frames()[1].waitForFunction(() => window.bg?.name === 'depth-fit.park-v1' && window.obj?.name === 'depth-fit.park-v1-obj', null, { timeout: 30000 });
  const after = await frameState(page);
  check(Math.abs(after.x - before.x) < 0.01 && Math.abs(after.z - before.z) < 0.01,
    `switching default -> depth-fit keeps the object's place: (${before.x.toFixed(2)}, ${before.z.toFixed(2)}) -> (${after.x.toFixed(2)}, ${after.z.toFixed(2)})`);
  check((await page.textContent('#cost')).includes('Not real time: prepared ahead.'), `the cost line: "${(await page.textContent('#cost')).trim()}"`);
  // A config with no run of this background: the command, not a blank frame.
  await page.selectOption('#pick-config', FAKE);
  check(await page.$eval('#notice', (n, name) => !n.hidden && n.textContent.includes(`prep/run.py --config ${name} --background park-v1`), FAKE),
    'a config without a run shows the command to make it over the stage');
  // The live config with the test video: the keyed object on the park, in the same place; a threshold changes the cut-out.
  await page.selectOption('#pick-config', 'live-chroma');
  await page.frames().at(-1).waitForFunction(() => window.obj?.name === 'live' && window.bg?.name === 'live-chroma.park-v1', null, { timeout: 30000 });
  await page.waitForFunction(() => !document.getElementById('live-panel').hidden && document.querySelector('[data-live="t1"]').value === '0.05', null, { timeout: 15000 });
  const lf = () => page.frames().find(f => f.url().includes('live='));
  await lf().waitForFunction(() => window.obj.live.found, null, { timeout: 15000 });
  const placed = await lf().evaluate(() => ({ x: window.state.x, z: window.state.z }));
  check(Math.abs(placed.x - after.x) < 0.01 && Math.abs(placed.z - after.z) < 0.01, `the live stage keeps the object's place: (${placed.x.toFixed(2)}, ${placed.z.toFixed(2)})`);
  await page.locator('body').click({ position: { x: 5, y: 300 } });
  await page.keyboard.down('KeyD'); await page.waitForTimeout(500); await page.keyboard.up('KeyD');
  const walked = await lf().evaluate(() => window.state.x);
  check(walked > placed.x + 0.5, `the keyed object walks on the park: X ${placed.x.toFixed(2)} -> ${walked.toFixed(2)}`);
  const alpha = () => lf().evaluate(() => { window.obj.live.video.pause(); return window.liveTile().reduce((a, b) => a + b, 0); });
  const a0 = await alpha();
  await page.$eval('[data-live="t2"]', el => { el.value = '0.1'; el.dispatchEvent(new Event('input', { bubbles: true })); });
  await lf().waitForFunction(() => window.obj.live.settings.t2 === 0.1, null, { timeout: 5000 });
  const a1 = await alpha();
  check(a1 > a0, `moving the "Fully object above" slider changes the cut-out: alpha sum ${a0} -> ${a1}`);
  await lf().evaluate(() => window.obj.live.video.play());
  check(await page.$eval('#reference', e => e.disabled), 'no reference for a background from a plain video');
  await page.selectOption('#pick-bg', 'park-v1');
  // The page reports its state while a switch loads; picking again before it lands makes the Stage go back (a follow-up).
  await page.frames()[1].waitForFunction(() => window.bg?.name === 'park-v1', null, { timeout: 30000 });
  await page.selectOption('#pick-obj', 'park-v1');
  await page.waitForTimeout(300);
  await page.click('#reference');
  await page.waitForFunction(() => { const v = document.querySelector('#ref video'); return !document.getElementById('ref').hidden && v.readyState >= 2 && v.src.endsWith('data/clips/park-v1/reference.mp4'); }, null, { timeout: 15000 });
  check(true, 'the Reference toggle shows data/clips/park-v1/reference.mp4 beside the stage');
  await page.close();
  // The camera without permission: the Stage says so over the picture instead of showing a blank frame.
  const cam = await open('#stage/live-chroma.park-v1/live:camera/live-chroma');
  await cam.waitForFunction(() => !document.getElementById('notice').hidden, null, { timeout: 20000 });
  const said = (await cam.textContent('#notice')).trim();
  check(/camera/i.test(said), `without camera permission the Stage says: "${said}"`);
  await cam.close();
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
