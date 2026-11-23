// Checks the studio client (app/) in Chrome. The server must already run (web/README.md), the catalogue be built.
// Usage: node tools/check_app.mjs [--port 8000] [--shots data/out/app-shots]
// Without --shots: keyboard use of the Library, the Configs and Compare views, the Stage's controls and switches, switching
// configs on the Stage, the live stage with the test video and without camera permission, and no console errors or failed
// requests on any view; the header's GPU status on every view agrees with /api/live/status (served by tools/serve.py; a plain
// file server has no such address and the header must say the back end is not running); with a connected GPU session
// (tools/live_session.py start, --local will do), the Stage's Online (GPU) sources: an object streamed into the park, the two
// methods that send surface directions with it (lit by them, the time per part shown), and a whole-frame method with the
// keys reaching it. Exits with 1 when a check fails. --shots: screenshots of every view, both
// widths, both themes (with a session, also the Stage with each GPU source).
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
  page.on('response', r => { if (r.status() === 404 && r.url().endsWith('/api/live/status')) return;  // no back end: said in the header
    if (r.status() >= 400) (r.frame() !== page.mainFrame() && r.status() === 404 ? optional : problems).add?.(r.url()) ?? problems.push(`HTTP ${r.status()}: ${r.url()}`); });
  await page.goto(base + hash);
  await page.waitForSelector('main > *');
  return page;
}
const stageReady = page => page.waitForFunction(() => document.getElementById('pos')?.textContent.startsWith('Position'), null, { timeout: 30000 });
// A switch landed: the frame shows the picked pair, a run comes from the chosen config's folder (data/runs/<config>/),
// and the line above the picture names what is on screen.
const landed = page => page.waitForFunction(() => {
  const w = document.querySelector('iframe').contentWindow, pick = k => document.getElementById('pick-' + k).value;
  const ours = dir => !dir.includes('/runs/') || dir.includes(`/runs/${pick('config')}/`);
  return w.bg?.name === pick('bg') && ours(w.bg.dir) && document.getElementById('onscreen').textContent.startsWith('On screen:')
    && (/^(live|gpu):/.test(pick('obj')) ? w.obj?.name === 'live' : w.obj?.name === pick('obj') && ours(w.obj.dir));
}, null, { timeout: 30000 });
// Held until the object has gone half a metre, at most 3 s: the page moves at most 0.1 s per refresh, and a busy machine
// refreshes slowly (four times a second on the live stage).
const walked = (frame, axis, from) => frame.waitForFunction(([a, v]) => window.state[a] > v + 0.5, [axis, from], { timeout: 3000 }).catch(() => {});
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
// The live session as the back end reports it; a plain file server has no /api/live/status.
const liveStatus = await fetch(`http://127.0.0.1:${opt.port}/api/live/status`).then(r => r.ok ? r.json() : { state: 'nobackend' });
const connected = liveStatus.state === 'connected';
const HEADER = { connected: `GPU connected: ${liveStatus.gpu}`, queued: 'GPU session waiting in the queue', running: 'GPU session starting',
                 none: 'No GPU session', ended: 'No GPU session', nobackend: 'Live back end not running' }[liveStatus.state];
if (connected) VIEWS.push('stage/park-v1/gpu:given_mask/default', 'stage/park-v1/gpu:normals_inflate/default', 'stage/park-v1/gpu:normals_model/default', 'stage/park-v1/gpu:test_frame/default');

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
  // The header's GPU status, on every view and the article, as the back end reports it.
  for (const view of ['#library', '#configs', '#compare', '#stage/park-v1/park-v1/default', 'ARTICLE']) {
    const p = await browser.newPage();
    p.on('response', r => { if (r.status() >= 400 && !r.url().endsWith('/api/live/status')) problems.push(`HTTP ${r.status()}: ${r.url()}`); });
    await p.goto(view === 'ARTICLE' ? base + 'article.html' : base + view);
    const text = await p.waitForFunction(() => document.querySelector('.live-status:not([data-state="unknown"])')?.textContent, null, { timeout: 15000 })
      .then(h => h.jsonValue(), () => null);
    check(text?.startsWith(HEADER), `${view === 'ARTICLE' ? 'article' : view}: the header says "${text}" (back end: ${liveStatus.state})`);
    await p.close();
  }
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
  for (const view of ['process/bg/default.park-v1', 'process/obj/default.park-v1-obj']) {  // a run's time per stage, the machine named
    await page.goto(base + '#' + view);
    const times = await page.textContent('table.stages:has(caption:text("with this config"))');
    check(/Total/.test(times) && /the (cluster|laptop) \(/.test(times), `${view} shows the time of every stage and the total`);
    check(await page.$$eval('.pair.even figure:has(video) + figure:has(img)', f => f.length) === 1, `${view} opens with the original next to what the steps make`);
  }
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
  const front = await page.$eval('#config-depth-fit .config-body', b => ({ methods: b.querySelectorAll('.methods li').length, text: b.textContent }));
  check(front.methods === 1 && front.text.includes('Depth for hiding') && front.text.includes('▼ worse'),
    `depth-fit shows only its changed stage up front, with its scores against the default (${front.methods} method lines)`);
  check(card(FAKE).text.includes('Untested') && card(FAKE).verdict.includes('never run') && card(FAKE).text.includes(`prep/run.py --config ${FAKE}`),
    'an untested config says so and shows the command to run it');
  await page.click('#config-default summary');
  check(await page.$$eval('#config-default table.stages tbody tr', rs => rs.length) === 10, 'opening a card shows the table of its ten stages');

  // Compare: default against depth-fit, same camera rows, different depth rows, the better side the right way round.
  await page.goto(base + '#compare');
  await page.waitForSelector('.compare-table');
  const row = key => page.$$eval('.compare-table tbody tr', (rs, key) => [...(rs.find(r => r.querySelector('th code')?.textContent === key)
    ?.querySelectorAll('td') ?? [])].map(t => t.textContent), key);
  const col = (await page.$$eval('.compare-table thead th', hs => hs.map(h => h.textContent))).findIndex(t => t.startsWith('Depth by scale fit')) - 1;
  const [horizon, order, edge] = [await row('camera.horizon_px'), await row('depth.order_pct'), await row('depth.edge_px')];
  check(await page.$eval('.compare-table', t => getComputedStyle(t.querySelector('thead th')).position === 'sticky'
    && getComputedStyle(t.querySelector('tbody th[scope="row"]')).position === 'sticky'), 'Compare keeps its header row and score column in view');
  check(horizon[col].includes('same'), `camera.horizon_px: depth-fit "${horizon[col]}"`);
  check(order[col].includes('worse') && parseFloat(order[col]) < parseFloat(order[0]), `depth.order_pct (higher is better): default ${order[0]}, depth-fit "${order[col]}"`);
  check(edge[col].includes('worse') && parseFloat(edge[col]) > parseFloat(edge[0]), `depth.edge_px (lower is better): default ${edge[0]}, depth-fit "${edge[col]}"`);
  await page.click(`.compare-table tbody tr:has(code:text-is("depth.order_pct")) td:nth-of-type(${col + 1}) a`);
  await stageReady(page);
  await landed(page);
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
  await page.mouse.move(box.x + 5, box.y + 5); await page.mouse.down(); await walked(f(), 'z', s0.z); await page.mouse.up();
  let s1 = await frameState(page);
  check(s1.z > s0.z + 0.5, `the on-screen pad moves it away: Z ${s0.z.toFixed(2)} -> ${s1.z.toFixed(2)}`);
  await page.locator('body').click({ position: { x: 5, y: 300 } });
  await page.keyboard.down('KeyD'); await walked(f(), 'x', s1.x); await page.keyboard.up('KeyD');
  const s2 = await frameState(page);
  check(s2.x > s1.x + 0.5, `the D key moves it right: X ${s1.x.toFixed(2)} -> ${s2.x.toFixed(2)}`);
  await page.frames()[1].evaluate(() => { dispatchEvent(new KeyboardEvent('keydown', { code: 'KeyB' })); dispatchEvent(new KeyboardEvent('keydown', { code: 'KeyO' })); });
  await page.waitForTimeout(500);
  check(await f().evaluate(() => window.bg.name === 'park-v1' && window.obj.name === 'park-v1'), 'embed=1: B and O inside the frame do not switch the pair');
  for (let k = 0; k < 6; k++) await page.click('[data-press="Semicolon"]');
  // The page reports at most five times a second: wait for the report after the sixth press.
  await page.waitForFunction(() => document.getElementById('turn').textContent.startsWith('Turned 30° left'), null, { timeout: 5000 }).catch(() => {});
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
  await landed(page);
  await page.waitForFunction(() => !document.querySelector('[data-switch="light"]').disabled, null, { timeout: 30000 });
  { const p0 = await pixels(page), el = await page.$('[data-switch="light"]');
    await el.click(); await page.waitForTimeout(300);
    const p1 = await pixels(page);
    check(p0 !== p1, `switch light changes the picture on lawn-cloud-v1 (pixel sum ${p0} -> ${p1})`);
    await el.click(); await page.waitForTimeout(300); }
  await page.selectOption('#pick-bg', 'park-v1');
  await landed(page);
  check(await page.waitForFunction(() => document.getElementById('estimated').textContent.startsWith('Nothing estimated'), null, { timeout: 5000 })
    .then(() => true, () => false), 'status for park-v1 on park-v1: nothing estimated');
  await page.selectOption('#pick-bg', 'default.park-v1');
  await landed(page);
  await page.waitForFunction(() => document.getElementById('estimated').textContent.includes('camera (low confidence'), null, { timeout: 30000 });
  check(true, `switching the background on the stage: "${await page.$eval('#estimated', e => e.textContent)}"`);
  await page.selectOption('#pick-obj', 'default.park-v1-obj');
  await landed(page);
  check(true, `switching the object on the stage: "${await page.textContent('#onscreen')}"`);
  // Two prepared configs on the same spot: the object keeps its place.
  await page.click('[data-press="KeyL"]');
  await page.locator('body').click({ position: { x: 5, y: 300 } });
  await page.keyboard.down('KeyA'); await page.waitForTimeout(400); await page.keyboard.up('KeyA');
  await page.waitForTimeout(300);
  const before = await frameState(page);
  await page.selectOption('#pick-config', 'depth-fit');
  await landed(page);
  check(await f().evaluate(() => window.bg.name === 'depth-fit.park-v1' && window.obj.name === 'depth-fit.park-v1-obj'),
    `switching the config loads its runs: "${await page.textContent('#onscreen')}"`);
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
  await landed(page);
  await page.waitForFunction(() => !document.getElementById('live-panel').hidden && document.querySelector('[data-live="t1"]').value === '0.05', null, { timeout: 15000 });
  const lf = () => page.frames().find(f => f.url().includes('live='));
  await lf().waitForFunction(() => window.obj.live.found, null, { timeout: 15000 });
  const placed = await lf().evaluate(() => ({ x: window.state.x, z: window.state.z }));
  check(Math.abs(placed.x - after.x) < 0.01 && Math.abs(placed.z - after.z) < 0.01, `the live stage keeps the object's place: (${placed.x.toFixed(2)}, ${placed.z.toFixed(2)})`);
  await page.locator('body').click({ position: { x: 5, y: 300 } });
  await page.keyboard.down('KeyD'); await walked(lf(), 'x', placed.x); await page.keyboard.up('KeyD');
  const walkedX = await lf().evaluate(() => window.state.x);
  check(walkedX > placed.x + 0.5, `the keyed object walks on the park: X ${placed.x.toFixed(2)} -> ${walkedX.toFixed(2)}`);
  const alpha = () => lf().evaluate(() => { window.obj.live.video.pause(); return window.liveTile().reduce((a, b) => a + b, 0); });
  const a0 = await alpha();
  await page.$eval('[data-live="t2"]', el => { el.value = '0.1'; el.dispatchEvent(new Event('input', { bubbles: true })); });
  await lf().waitForFunction(() => window.obj.live.settings.t2 === 0.1, null, { timeout: 5000 });
  const a1 = await alpha();
  check(a1 > a0, `moving the "Fully object above" slider changes the cut-out: alpha sum ${a0} -> ${a1}`);
  await lf().evaluate(() => window.obj.live.video.play());
  check(await page.$eval('#reference', e => e.disabled), 'no reference for a background from a plain video');
  // Picking the object while the background still loads: both land.
  await page.selectOption('#pick-bg', 'park-v1');
  await page.selectOption('#pick-obj', 'park-v1');
  await landed(page);
  check(true, `picking twice quickly lands on both: "${await page.textContent('#onscreen')}"`);
  await page.click('#reference');
  await page.waitForFunction(() => { const v = document.querySelector('#ref video'); return !document.getElementById('ref').hidden && v.readyState >= 2 && v.src.endsWith('data/clips/park-v1/reference.mp4'); }, null, { timeout: 15000 });
  check(true, 'the Reference toggle shows data/clips/park-v1/reference.mp4 beside the stage');
  await page.close();
  // A switch that cannot load says so and names what stays on screen (the clip's video is hidden from this page only).
  const broken = await open('#stage/park-v1/park-v1/default');
  await broken.route('**/data/clips/lawn-v1/atlas.mp4', r => r.fulfill({ status: 404, body: 'not found' }));
  await stageReady(broken);
  await landed(broken);
  await broken.selectOption('#pick-bg', 'lawn-v1');
  await broken.waitForFunction(() => document.getElementById('onscreen').textContent.startsWith('Could not show'), null, { timeout: 30000 });
  await broken.waitForFunction(() => document.getElementById('error').textContent.includes('atlas.mp4: 404'), null, { timeout: 5000 });
  const line = await broken.textContent('#onscreen');
  check(line.includes('Still on screen:') && line.includes('Park'), `a failed switch says so: "${line}" ${await broken.textContent('#error')}`);
  await broken.close();
  // The camera without permission: the Stage says so over the picture instead of showing a blank frame.
  const cam = await open('#stage/live-chroma.park-v1/live:camera/live-chroma');
  await cam.waitForFunction(() => !document.getElementById('notice').hidden, null, { timeout: 20000 });
  const said = (await cam.textContent('#notice')).trim();
  check(/camera/i.test(said), `without camera permission the Stage says: "${said}"`);
  await cam.close();
  // The Online (GPU) sources: enabled only with a connected session.
  const online = await open('#stage/park-v1/park-v1/default');
  await stageReady(online);
  await online.waitForFunction(() => document.querySelector('.live-status:not([data-state="unknown"])'), null, { timeout: 15000 });
  const gpuOptions = await online.$$eval('#pick-obj optgroup[label^="Online"] option', os => os.map(o => ({ value: o.value, disabled: o.disabled })));
  check(gpuOptions.length > 0 && gpuOptions.every(o => o.disabled === !connected),
    `the Stage lists Online (GPU) sources, ${connected ? 'enabled' : 'disabled'} (${gpuOptions.map(o => o.value || 'none').join(', ')})`);
  if (connected) {
    // An object from the GPU on the park: it walks with W, and the Stage shows what arrives.
    await online.selectOption('#pick-obj', 'gpu:given_mask');
    await landed(online);
    const gf = () => online.frames().find(f => f.url().includes('live=gpu'));
    await gf().waitForFunction(() => window.obj.live.found, null, { timeout: 15000 });
    const z0 = await gf().evaluate(() => window.state.z);
    await online.locator('body').click({ position: { x: 5, y: 300 } });
    await online.keyboard.down('KeyW'); await walked(gf(), 'z', z0); await online.keyboard.up('KeyW');
    check(await gf().evaluate(z => window.state.z > z + 0.5, z0), 'the object streamed from the GPU walks on the park with W');
    await online.waitForFunction(() => /pictures\/s received/.test(document.getElementById('gpu-stats').textContent), null, { timeout: 10000 });
    check(true, `the Stage shows: "${await online.textContent('#gpu-stats')}"`);
    check(await gf().evaluate(() => window.obj.normals === null), 'given_mask sends no normals: the object gets one gain per colour channel, as before');
    // The surface-direction methods (plan 043): the page lights the streamed object by its normals, and the Stage shows the
    // GPU program's time per part and whether it keeps up.
    for (const m of ['normals_inflate', 'normals_model']) {
      await online.selectOption('#pick-obj', `gpu:${m}`);
      await landed(online);
      await gf().waitForFunction(() => window.obj.live.found, null, { timeout: 60000 });
      await online.waitForFunction(() => /normals [0-9.]+ ms.*= step.*pictures\/s/.test(document.getElementById('gpu-steps').textContent), null, { timeout: 30000 });
      check(await gf().evaluate(() => window.obj.normals !== null), `${m}: the page lights the streamed object by its normals; the Stage shows: "${await online.textContent('#gpu-steps')}"`);
    }
    // A whole-frame method: the keys held reach the GPU and come back in its pictures.
    await online.selectOption('#pick-obj', 'gpu:test_frame');
    await landed(online);
    await online.waitForFunction(() => /pictures\/s received/.test(document.getElementById('gpu-stats')?.textContent), null, { timeout: 15000 });
    await online.locator('body').click({ position: { x: 5, y: 300 } });
    await online.keyboard.down('KeyD');
    const delay = await gf().waitForFunction(() => window.obj.live.keyer.stats().delay_ms, null, { timeout: 5000 }).then(h => h.jsonValue(), () => null);
    await online.keyboard.up('KeyD');
    check(delay !== null && await gf().evaluate(() => getComputedStyle(document.querySelector('#wrap canvas + canvas')).display === 'block'),
      `the frame method shows its pictures and a held key reached it after ${Math.round(delay)} ms`);
  }
  await online.close();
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
