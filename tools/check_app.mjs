// Checks the studio client (app/) in Chrome against a running back end (tools/serve.py) with a catalogue.
// Usage: node tools/check_app.mjs [--port 8000] [--shots <folder>]
// Every view opens without a page error; a key's button looks pressed while its key is down; Ground truth and Prepared put a picture on screen and offer only what the
// catalogue says is there; Prepared lets the object's config differ from the background's; Connections shows the
// environments and every live method with its state; the header agrees with /api/session. With a connected session
// (start one on the Connections view; "This machine" will do): Live object composes a streamed object, and Live frames
// shows frames from every frame method that is ready, with W reaching it. Exits with 1 when a check fails.
import { chromium } from 'playwright-core';
import { mkdirSync } from 'node:fs';
import { parseArgs } from 'node:util';

const { values: opt } = parseArgs({
  options: { port: { type: 'string', default: '8000' }, shots: { type: 'string' } },
});
const origin = `http://127.0.0.1:${opt.port}`;
// --use-angle=swiftshader: the page's WebGL also draws on a machine without a graphics chip Chrome accepts
const browser = await chromium.launch({
  channel: 'chrome',
  args: ['--autoplay-policy=no-user-gesture-required', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'],
});
let failed = false;
const check = (ok, text) => {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${text}`);
  if (!ok) failed = true;
};
const api = async path => (await fetch(origin + path)).json();
if (opt.shots) mkdirSync(opt.shots, { recursive: true });

async function open(hash) {
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
  page.errors = [];
  page.on('pageerror', e => page.errors.push(e.message));
  await page.goto(`${origin}/app/#${hash}`);
  return page;
}
async function done(page, name) {
  check(page.errors.length === 0, `${name}: no page errors${page.errors.length ? ': ' + page.errors.join(' | ') : ''}`);
  if (opt.shots) await page.screenshot({ path: `${opt.shots}/${name.replaceAll(/[^a-z0-9]+/gi, '-')}.png` });
  await page.close();
}
const onScreen = page =>
  page
    .waitForFunction(() => document.getElementById('onscreen')?.textContent.startsWith('On screen'), null, {
      timeout: 30000,
    })
    .then(
      () => true,
      () => false,
    );
const values = (page, id) => page.locator(`#${id} option`).evaluateAll(list => list.map(o => o.value));

const catalog = await api('/api/catalog'),
  session = await api('/api/session');
const names = shelf => new Set(catalog[shelf].flatMap(i => i.versions.map(v => v.name)));

let page = await open('truth');
check(await onScreen(page), 'Ground truth: a rendered scene is on screen');
check(await page.locator('#by-bg').isHidden(), 'Ground truth: no config to pick');
check(
  (await values(page, 'pick-bg')).every(id =>
    catalog.backgrounds.find(i => i.id === id)?.versions.some(v => v.kind === 'exact'),
  ),
  'Ground truth: only rendered backgrounds are offered',
);
// a key's button looks pressed while the key is down: the real key, the pointer on the button, the key inside the frame
const isHeld = sel => page.locator(sel).evaluate(b => b.classList.contains('held'));
await page.locator('h1').click();
await page.keyboard.down('KeyW');
await page.waitForTimeout(80);
const wDown = await isHeld('.pad [data-hold="KeyW"]');
await page.keyboard.up('KeyW');
await page.waitForTimeout(80);
check(
  wDown && !(await isHeld('.pad [data-hold="KeyW"]')),
  'Ground truth: W on the keyboard shows the W button pressed, and releases it',
);
await page.keyboard.down('Semicolon');
await page.waitForTimeout(80);
const turnDown = await isHeld('[data-press="Semicolon"]');
await page.keyboard.up('Semicolon');
check(turnDown, 'Ground truth: ; on the keyboard shows "Turn left" pressed');
await page.locator('#frame').click();
await page.keyboard.down('KeyA');
await page.waitForTimeout(80);
const aDown = await isHeld('.pad [data-hold="KeyA"]');
await page.keyboard.up('KeyA');
await page.waitForTimeout(80);
check(
  aDown && !(await isHeld('.pad [data-hold="KeyA"]')),
  'Ground truth: A typed with the picture focused shows the A button pressed',
);
await done(page, 'truth');

page = await open('prepared');
check(await onScreen(page), 'Prepared: a prepared pair is on screen');
const [bgBy, objBy] = [await values(page, 'by-bg'), await values(page, 'by-obj')];
check(
  bgBy.every(n => names('backgrounds').has(n)) && objBy.every(n => names('objects').has(n)),
  'Prepared: only runs that are on the disk are offered',
);
const bgConfig = (await page.locator('#by-bg').inputValue()).split('.')[0];
const other = objBy.find(n => n.split('.')[0] !== bgConfig);
if (other) {
  await page.selectOption('#by-obj', other);
  check(
    (await onScreen(page)) && (await page.locator('#by-obj').inputValue()) === other,
    `Prepared: the object by another config (${other}) on the same background`,
  );
}
// Compare the same source pose with a moving lamp. Disable background relighting and cast shadows so a changed
// pixel has to belong to the subject. Returning to sunlight must restore the original frame.
for (const item of catalog.objects.filter(o => o.id === 'person' || o.id === 'fox-towards')) {
  if (!(await values(page, 'pick-obj')).includes(item.id)) continue;
  await page.selectOption('#pick-obj', item.id);
  await onScreen(page);
  const frame = page.frames().find(f => f.url().includes('/web/'));
  await frame.evaluate(async () => {
    await window.setSwitch({ bgrelight: '0', shadow: '0', occlusion: '0' });
    window.readSubjectFrame = async () => {
      await window.renderFrame(0);
      const canvas = document.querySelector('#view');
      const gl = canvas.getContext('webgl2');
      const pixels = new Uint8Array(canvas.width * canvas.height * 4);
      gl.readPixels(0, 0, canvas.width, canvas.height, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
      return pixels;
    };
    window.sunPixels = await window.readSubjectFrame();
  });
  await page.selectOption('#light-source', 'lamp');
  await page.locator('[data-lamp="x"]').fill('-2');
  await frame.evaluate(async () => {
    window.lampPixels = await window.readSubjectFrame();
  });
  await page.locator('[data-lamp="x"]').fill('3');
  const changed = await frame.evaluate(async () => {
    const pixels = await window.readSubjectFrame();
    return pixels.filter((v, i) => Math.abs(v - window.lampPixels[i]) > 3).length;
  });
  check(changed > 50, `Prepared: moving the lamp changes the fixed ${item.id} surface (${changed} channels)`);
  await page.selectOption('#light-source', 'sun');
  const restored = await frame.evaluate(async () =>
    (await window.readSubjectFrame()).every((v, i) => v === window.sunPixels[i]),
  );
  check(restored, `Prepared: returning to sunlight restores the ${item.id} frame`);
}
await done(page, 'prepared');

page = await open('connections');
await page.waitForSelector('.env');
await page.waitForSelector('.live-status[data-state]:not([data-state="unknown"])');
check((await page.locator('.env').count()) === 2, 'Connections: the cluster and this machine are listed');
check(
  (await page.locator('.connections tbody tr').count()) === session.methods.length,
  'Connections: every live method is listed with its state',
);
const header = await page.locator('.live-status').textContent();
check(
  session.state === 'connected' ? header.includes(session.gpu) : /No session|starting|queue/.test(header),
  `the header agrees with /api/session (${session.state})`,
);
await done(page, 'connections');

for (const view of ['object', 'frames', 'configs']) {
  page = await open(view);
  await page.waitForTimeout(1500);
  if (session.state !== 'connected' && ['object', 'frames'].includes(view))
    check(
      await page.locator('#notice a[href="#connections"]').isVisible(),
      `${view}: without a session it sends you to Connections`,
    );
  await done(page, view);
}

if (session.state === 'connected') {
  page = await open('object');
  check(await onScreen(page), 'Live object: a streamed object is composed on a background');
  await done(page, 'object-live');
  for (const m of session.methods.filter(m => m.kind === 'frame' && m.state === 'ready')) {
    page = await open(`frames/${m.name}`);
    const got = await page
      .waitForFunction(() => /frames\/s received/.test(document.getElementById('stats')?.textContent ?? ''), null, {
        timeout: 120000,
      })
      .then(
        () => true,
        () => false,
      );
    check(got, `Live frames: ${m.title} sends frames`);
    await page.keyboard.down('KeyW');
    await page.waitForTimeout(1500);
    await page.keyboard.up('KeyW');
    check(!(await page.locator('#error').isVisible()), `Live frames: ${m.title} takes a key without an error`);
    await done(page, `frames-${m.name}`);
  }
} else console.log('no session connected: the live stages were not checked');

await browser.close();
process.exit(failed ? 1 : 0);
