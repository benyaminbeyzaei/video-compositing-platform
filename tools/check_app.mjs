// Checks the studio client (app/) in Chrome. The server must already run (web/README.md), the catalogue be built.
// Usage: node tools/check_app.mjs [--port 8000] [--shots data/out/app-shots]
// Without --shots: the header (no selection text, no copy button, no Compare), keyboard use of the Library, the Configs view
// (only camera and hiding scores), the Stage's controls, its W A S D keys and switches, the virtual camera (I K J L C: report,
// limits, the foot on the same ground after a move, home and off give back the same pictures, home after a background
// switch, the frame rate with it off and on), switching configs on the Stage, and no
// console errors or failed requests on any view; the header's GPU status on every view agrees with /api/live/status (served by tools/serve.py; a plain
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

// The virtual camera on the Stage (web/README.md, Moving the camera). Fresh pages: window.renderFrame stops the page's
// refresh loop (no movement, no fps) for the rest of that frame's life, so the held-key checks come before any picture.
async function cameraChecks() {
  const STAGE = '#stage/park-v1/park-v1/depthpro-dav2';
  const page = await open(STAGE);
  await stageReady(page);
  await landed(page);
  const f = () => page.frames()[1];
  await page.evaluate(() => addEventListener('message', e => { if (e.data?.type === 'state') window.lastReport = e.data; }));
  const report = () => page.evaluate(() => window.lastReport?.camera);
  const focus = () => page.locator('body').click({ position: { x: 5, y: 300 } });
  const fps = async () => {  // hold W for 3 s and read the frame rate the Stage shows
    await focus();
    await page.keyboard.down('KeyW'); await page.waitForTimeout(3000);
    const text = await page.textContent('#pos');
    await page.keyboard.up('KeyW');
    return text.match(/(\d+) fps/)?.[1] ?? '–';
  };
  const fpsOff = await fps();
  await page.click('[data-switch="camera"]');
  await page.waitForFunction(() => window.lastReport?.camera, null, { timeout: 30000 });
  const c0 = await report();
  check(c0.right === 0 && c0.forward === 0 && Number.isFinite(c0.side) && c0.side > 0 && Number.isFinite(c0.D0) && c0.D0 > 0,
    `the camera switch on: the camera at home, units side ${c0.side.toFixed(2)} m, forward ${c0.D0.toFixed(2)} m`);
  for (const [key, part, [lo, hi]] of [['KeyL', 'right', [-0.3, 0.3]], ['KeyI', 'forward', [-0.5, 0.6]]]) {
    await focus();
    await page.keyboard.down(key);
    await page.waitForFunction(p => window.lastReport?.camera?.[p] !== 0, part, { timeout: 5000 }).catch(() => {});
    await page.keyboard.up(key);
    const c = await report();
    check(c[part] !== 0 && c[part] >= lo && c[part] <= hi, `${key} moves the camera ${part} ${c[part].toFixed(3)} of the starting view, inside ${lo} to ${hi}`);
  }
  const fpsOn = await fps();
  console.log(`note Stage frame rate holding W: camera off ${fpsOff} fps, on ${fpsOn} fps`);
  // Moved foot: the same ground stays under it. Picture B moved, picture A at home after C; shadow off, frame 60.
  await page.click('[data-switch="shadow"]');
  await page.waitForTimeout(300);
  const grabSrc = `const v = document.getElementById('view'), c = new OffscreenCanvas(v.width, v.height), g = c.getContext('2d');
    g.drawImage(v, 0, 0); return g.getImageData(0, 0, v.width, v.height).data;`;
  await f().evaluate(async src => {
    await window.idle();
    const V = window.camera;
    [V.x, V.z] = [0.15 * V.units.side, 0.2 * V.units.D0];
    await window.renderFrame(60);
    window.pictureB = { data: new Function(src)(), o: [V.x, V.z] };
  }, grabSrc);
  await focus();
  await page.keyboard.press('KeyC');
  const foot = await f().evaluate(async src => {
    const vc = await import('/web/camera.js'), V = window.camera;
    await window.renderFrame(60);
    const A = new Function(src)(), B = window.pictureB.data, oB = window.pictureB.o;
    const W = window.bg.clip.width, cam = { ...window.bg.clip.camera, theta_deg: window.setup.theta_deg, f: window.setup.f, W, H: window.bg.clip.height };
    const pos = [window.state.x, window.state.z], at = (img, ft) => { const k = 4 * (Math.round(ft.v) * W + Math.round(ft.u)); return [0, 1, 2].map(i => img[k + i]); };
    const diff = (a, b) => a.reduce((s, x, i) => s + Math.abs(x - b[i]), 0) / 3;
    let same = 0, shifted = 0, n = 0;
    for (const dz of [0.1, 0.2, 0.3]) for (const dx of [-0.2, 0, 0.2]) {
      const g = [pos[0] + dx, pos[1] - dz], a = vc.footPixel(cam, V.zoom, g), b = vc.footPixel(cam, V.zoom, g, oB);
      same += diff(at(A, a), at(B, b)); shifted += diff(at(A, a), at(B, a)); n++;
    }
    const fa = vc.footPixel(cam, V.zoom, pos), fb = vc.footPixel(cam, V.zoom, pos, oB);
    return { home: [V.x, V.z], moved: Math.hypot(fa.u - fb.u, fa.v - fb.v), same: same / n, shifted: shifted / n };
  }, grabSrc);
  check(foot.home[0] === 0 && foot.home[1] === 0, 'C brings the camera home');
  check(foot.moved >= 20 && foot.same <= 6 && foot.shifted >= 2 * foot.same,
    `after a move the foot stands on the same ground: the foot moved ${foot.moved.toFixed(0)} px on screen, the ground around it differs by ${foot.same.toFixed(2)} at the same spots and ${foot.shifted.toFixed(2)} at the old screen places`);
  await page.close();

  // Restored pictures: C gives the at-home picture back, and the switch off the picture from before it was on.
  const page2 = await open(STAGE);
  await stageReady(page2);
  await landed(page2);
  const f2 = () => page2.frames()[1];
  const store = name => f2().evaluate(async ([src, name]) => { await window.idle(); await window.renderFrame(60); window[name] = new Function(src)(); }, [grabSrc, name]);
  const largest = (a, b) => f2().evaluate(([a, b]) => window[a].reduce((m, x, i) => Math.max(m, Math.abs(x - window[b][i])), 0), [a, b]);
  await store('off0');
  await page2.click('[data-switch="camera"]');
  await f2().waitForFunction(() => window.camera.on, null, { timeout: 30000 });
  await store('home0');
  await f2().evaluate(() => { const V = window.camera; [V.x, V.z] = [-0.2 * V.units.side, 0.3 * V.units.D0]; });
  await store('moved');
  await page2.locator('body').click({ position: { x: 5, y: 300 } });
  await page2.keyboard.press('KeyC');
  await store('home1');
  check(await largest('home0', 'home1') === 0 && await largest('home0', 'moved') > 0, 'C after a move gives the at-home picture back exactly');
  await page2.click('[data-switch="camera"]');
  await f2().waitForFunction(() => !window.camera.on, null, { timeout: 30000 });
  await store('off1');
  check(await largest('off0', 'off1') === 0, 'the camera switch off gives the picture from before it was on exactly');
  // A background switch sends the camera home, with units from the new set-up; a place off the new picture takes the fallback.
  await page2.click('[data-switch="camera"]');
  await f2().waitForFunction(() => window.camera.on, null, { timeout: 30000 });
  for (const [bgName, place] of [['depthpro-dav2.park-v1', null], ['park-v1', { x: 6, z: 4 }]]) {
    const before = await f2().evaluate(p => { const V = window.camera; [V.x, V.z] = [0.1 * V.units.side, 0.1 * V.units.D0];
      if (p) Object.assign(window.state, p); return { ...V.units, f: window.setup.f }; }, place);
    const offPicture = place && await f2().evaluate(() => { const [u, v] = window.project(window.state.x, 0, window.state.z);
      return !(u >= 0 && u < window.bg.clip.width && v >= 0 && v < window.bg.clip.height); });
    await page2.selectOption('#pick-bg', bgName);
    await landed(page2);
    const after = await f2().evaluate(() => ({ x: window.camera.x, z: window.camera.z, ...window.camera.units, f: window.setup.f, state: { ...window.state } }));
    check(after.x === 0 && after.z === 0 && Number.isFinite(after.side) && Number.isFinite(after.D0) && after.zStart === after.state.z
      && (place ? offPicture && (after.state.x !== place.x || after.state.z !== place.z) : after.f !== before.f && after.side !== before.side),
      `switching the background to ${bgName}${place ? ` with the object off its picture (fallback place X ${after.state.x.toFixed(2)}, Z ${after.state.z.toFixed(2)})` : ''} sends the camera home, units side ${after.side.toFixed(2)} m, forward ${after.D0.toFixed(2)} m from the new set-up (f ${after.f.toFixed(1)})`);
  }
  await page2.close();
  // Opened directly with ?camera=move: home, with units.
  const direct = await browser.newPage();
  await direct.goto(`http://127.0.0.1:${opt.port}/web/?obj=park-v1&bg=park-v1&camera=move`);
  await direct.waitForFunction(() => window.ready, null, { timeout: 30000 });
  const d = await direct.evaluate(() => window.camera);
  check(d.on && d.zoom === 1.2 && d.x === 0 && d.z === 0 && Number.isFinite(d.units.side) && Number.isFinite(d.units.D0),
    `a page opened with ?camera=move starts at home, zoom 1.2, units side ${d.units.side.toFixed(2)} m, forward ${d.units.D0.toFixed(2)} m`);
  await direct.close();
}

const VIEWS = ['library', 'process/bg/depthpro-dav2.park-v1', 'process/obj/plain-obj', 'process/bg/park-v1', 'process/obj/park-v1',
               'process/obj/depthpro-dav2.park-v1-obj', 'process/bg/p017-garden', 'configs', 'stage/park-v1/park-v1/depthpro-dav2'];
const STEPS = VIEWS.filter(v => v.startsWith('process'));
// The live session as the back end reports it; a plain file server has no /api/live/status.
const liveStatus = await fetch(`http://127.0.0.1:${opt.port}/api/live/status`).then(r => r.ok ? r.json() : { state: 'nobackend' });
const connected = liveStatus.state === 'connected';
const HEADER = { connected: `GPU connected: ${liveStatus.gpu}`, queued: 'GPU session waiting in the queue', running: 'GPU session starting',
                 none: 'No GPU session', ended: 'No GPU session', nobackend: 'Live back end not running' }[liveStatus.state];
if (connected) VIEWS.push(...['given_mask', 'normals_inflate', 'normals_model', 'test_frame'].map(m => `stage/park-v1/gpu:${m}/depthpro-dav2`));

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
  for (const view of ['#library', '#configs', '#stage/park-v1/park-v1/depthpro-dav2', 'ARTICLE']) {
    const p = await browser.newPage();
    p.on('response', r => { if (r.status() >= 400 && !r.url().endsWith('/api/live/status')) problems.push(`HTTP ${r.status()}: ${r.url()}`); });
    await p.goto(view === 'ARTICLE' ? base + 'article.html' : base + view);
    const text = await p.waitForFunction(() => document.querySelector('.live-status:not([data-state="unknown"])')?.textContent, null, { timeout: 15000 })
      .then(h => h.jsonValue(), () => null);
    check(text?.startsWith(HEADER), `${view === 'ARTICLE' ? 'article' : view}: the header says "${text}" (back end: ${liveStatus.state})`);
    const bar = await p.$eval('.bar', b => ({ text: b.textContent, buttons: b.querySelectorAll('button').length, compare: !!b.querySelector('a[href*="compare"]') }));
    check(bar.buttons === 0 && !bar.compare && !/·|Copy/.test(bar.text), `${view === 'ARTICLE' ? 'article' : view}: no selection text, copy button or Compare link in the header`);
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
  check(await page.$eval('#compose', a => a.getAttribute('aria-disabled') === 'false' && a.getAttribute('href') === '#stage/park-v1/park-v1/depthpro-dav2'),
    'Enter selects a background and an object; Compose is enabled');
  for (const view of STEPS) { await page.goto(base + '#' + view); await page.waitForSelector('.step'); await page.waitForTimeout(300); }
  for (const view of ['process/bg/depthpro-dav2.park-v1', 'process/obj/depthpro-dav2.park-v1-obj']) {  // a run's time per stage, the machine named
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
  await page.selectOption('#library-config', 'depthpro-dav2');

  // Configs: every config is a card with its methods, cost and verdict, and only the camera and hiding scores; untested ones say so.
  await page.goto(base + '#configs');
  await page.waitForSelector('.config');
  const configs = await page.$$eval('.config', cs => cs.map(c => ({ id: c.id, scores: [...c.querySelectorAll('.scores th')].map(t => t.textContent),
    methods: c.querySelectorAll('.methods li').length, verdict: c.querySelector('.verdict').textContent, cost: c.querySelector('.verdict + p').textContent, text: c.textContent })));
  check(configs.length >= 6 && configs.every(c => c.methods >= 7 && c.verdict), `${configs.length} config cards, each with its methods and a verdict`);
  const SHOWN = ['Horizon off by', 'Tilt off by', 'Focal length off by', 'Walk off by', 'Ground rows order right', 'Visible share off by'];
  check(configs.every(c => !c.scores.length || c.scores.join() === SHOWN.join()), `the only scores shown: ${SHOWN.join(', ')}`);
  const scored = configs.filter(c => c.scores.length);
  check(scored.length >= 5 && scored.every(c => c.text.includes('Bench v3,')), `${scored.length} configs with scores, each from Bench v3`);
  check(!configs.some(c => /Final picture|Depth order|Cut-out edge|flicker|All scores/i.test(c.text)), 'no whole-approach scores and no link to them');
  const card = id => configs.find(c => c.id === 'config-' + id);
  check(configs[0].id === 'config-depthpro-dav2' && card('depthpro-dav2').text.includes('Depth Pro + Depth Anything V2'), 'the first card is Depth Pro + Depth Anything V2');
  check(card('depthpro-dav2').verdict.startsWith('Not real time: prepared ahead.') && card('depthpro-dav2').verdict.includes('Cutting the object out takes')
    && card('depthpro-dav2').verdict.includes('on the cluster ('), `depthpro-dav2: "${card('depthpro-dav2').verdict}"`);
  check(card('depthpro2').cost.startsWith('Preparation took') && card('depthpro2').cost.includes('ran on the cluster (')
    && card('depthpro2').cost.includes('the rest on the laptop ('), `depthpro2 names the machine of each stage: "${card('depthpro2').cost}"`);
  const jargon = configs.filter(c => /park-v1|budget|percentile|p95/i.test(c.verdict + c.cost)).map(c => c.id);
  check(!jargon.length, `no folder names, "budget" or "percentile" in the real-time and cost text${jargon.length ? `: ${jargon}` : ''}`);
  check(card('depth-fit').text.includes('Depth for hiding fit on cluster changed'), 'depth-fit marks its changed stage');
  const front = await page.$eval('#config-depth-fit .config-body', b => ({ methods: b.querySelectorAll('.methods li').length, text: b.textContent }));
  check(front.methods === 1 && front.text.includes('Depth for hiding') && front.text.includes('same'),
    `depth-fit shows only its changed stage up front, with its scores against depthpro-dav2 (${front.methods} method lines)`);
  check(card(FAKE).text.includes('Untested') && card(FAKE).verdict.includes('never run') && card(FAKE).text.includes(`prep/run.py --config ${FAKE}`),
    'an untested config says so and shows the command to run it');
  await page.click('#config-depthpro-dav2 summary');
  check(await page.$$eval('#config-depthpro-dav2 table.stages tbody tr', rs => rs.length) === 10, 'opening a card shows the table of its ten stages');

  // The old Compare address opens the Library; nothing links to it.
  await page.goto(base + '#compare');
  await page.waitForSelector('.card');
  check(!await page.$('nav a[href="#compare"]'), '#compare is gone: the Library opens, no navigation entry');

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
  const keys = await page.$$eval('.pad button', bs => bs.map(b => ({ text: b.textContent, name: b.getAttribute('aria-label'), col: getComputedStyle(b).gridColumnStart, row: getComputedStyle(b).gridRowStart })));
  check(keys.map(k => k.text).join('') === 'WASD' && keys.every(k => k.name) && keys.map(k => k.col + k.row).join() === '2auto,12,22,32'
    && !await page.$('.pad + p'), `the movement keys show only W A S D in the keyboard layout, each with an accessible name (${keys.map(k => k.name).join(', ')})`);
  const pad = await page.$('.pad .up');
  const box = await pad.boundingBox();
  await page.mouse.move(box.x + 5, box.y + 5); await page.mouse.down(); await walked(f(), 'z', s0.z); await page.mouse.up();
  let s1 = await frameState(page);
  check(s1.z > s0.z + 0.5, `the on-screen pad moves it away: Z ${s0.z.toFixed(2)} -> ${s1.z.toFixed(2)}`);
  await page.locator('body').click({ position: { x: 5, y: 300 } });
  await page.keyboard.down('KeyD'); await walked(f(), 'x', s1.x);
  const heldD = await page.$eval('.pad .right', b => b.classList.contains('held'));
  await page.keyboard.up('KeyD');
  check(heldD && !await page.$eval('.pad .right', b => b.classList.contains('held')), 'the D key looks pressed while the real key is held, and not after');
  const s2 = await frameState(page);
  check(s2.x > s1.x + 0.5, `the D key moves it right: X ${s1.x.toFixed(2)} -> ${s2.x.toFixed(2)}`);
  await page.frames()[1].evaluate(() => { dispatchEvent(new KeyboardEvent('keydown', { code: 'KeyB' })); dispatchEvent(new KeyboardEvent('keydown', { code: 'KeyO' })); });
  await page.waitForTimeout(500);
  check(await f().evaluate(() => window.bg.name === 'park-v1' && window.obj.name === 'park-v1'), 'embed=1: B and O inside the frame do not switch the pair');
  for (let k = 0; k < 6; k++) await page.click('[data-press="Semicolon"]');
  // The page reports at most five times a second: wait for the report after the sixth press.
  await page.waitForFunction(() => document.getElementById('turn').textContent.startsWith('Turned 30° left'), null, { timeout: 5000 }).catch(() => {});
  const turned = await page.$eval('#turn', e => e.textContent), lit = await pixels(page);
  await page.click('[data-press="KeyU"]');
  check(turned.startsWith('Turned 30° left') && lit !== await pixels(page), `the light buttons turn the light and its shadow: "${turned}"`);
  for (const id of ['shadow', 'occlusion', 'light', 'bgrelight', 'plain', 'camera']) {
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
    if (id === 'bgrelight') await page.click('[data-press="KeyU"]');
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
  await page.selectOption('#pick-bg', 'depthpro-dav2.park-v1');
  await landed(page);
  await page.waitForFunction(() => document.getElementById('estimated').textContent.includes('camera (low confidence'), null, { timeout: 30000 });
  check(true, `switching the background on the stage: "${await page.$eval('#estimated', e => e.textContent)}"`);
  await page.selectOption('#pick-obj', 'depthpro-dav2.park-v1-obj');
  await landed(page);
  check(true, `switching the object on the stage: "${await page.textContent('#onscreen')}"`);
  // Two prepared configs on the same spot: the object keeps its place.
  await page.click('[data-press="KeyU"]');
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
    `switching depthpro-dav2 -> depth-fit keeps the object's place: (${before.x.toFixed(2)}, ${before.z.toFixed(2)}) -> (${after.x.toFixed(2)}, ${after.z.toFixed(2)})`);
  check((await page.textContent('#cost')).includes('Not real time: prepared ahead.'), `the cost line: "${(await page.textContent('#cost')).trim()}"`);
  // A config with no run of this background: the command, not a blank frame.
  await page.selectOption('#pick-config', FAKE);
  check(await page.$eval('#notice', (n, name) => !n.hidden && n.textContent.includes(`prep/run.py --config ${name} --background park-v1`), FAKE),
    'a config without a run shows the command to make it over the stage');
  await page.selectOption('#pick-config', 'depth-fit');
  await landed(page);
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
  await cameraChecks();
  // A switch that cannot load says so and names what stays on screen (the clip's video is hidden from this page only).
  const broken = await open('#stage/park-v1/park-v1/depthpro-dav2');
  await broken.route('**/data/clips/lawn-v1/atlas.mp4', r => r.fulfill({ status: 404, body: 'not found' }));
  await stageReady(broken);
  await landed(broken);
  await broken.selectOption('#pick-bg', 'lawn-v1');
  await broken.waitForFunction(() => document.getElementById('onscreen').textContent.startsWith('Could not show'), null, { timeout: 30000 });
  await broken.waitForFunction(() => document.getElementById('error').textContent.includes('atlas.mp4: 404'), null, { timeout: 5000 });
  const line = await broken.textContent('#onscreen');
  check(line.includes('Still on screen:') && line.includes('Park'), `a failed switch says so: "${line}" ${await broken.textContent('#error')}`);
  await broken.close();
  // The Online (GPU) sources: enabled only with a connected session.
  const online = await open('#stage/park-v1/park-v1/depthpro-dav2');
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
