// Run against a serving platform with an attached compositor. Uses installed Chrome.
import assert from 'node:assert/strict';
import { setTimeout as delay } from 'node:timers/promises';
import { parseArgs } from 'node:util';
import { chromium } from 'playwright-core';

const { values } = parseArgs({ options: {
  port: { type: 'string', default: '8000' },
  presets: { type: 'string', default: '' },
} });
const wanted = values.presets.split(',').filter(Boolean);
const root = `http://127.0.0.1:${Number(values.port)}`;

async function waitUntil(probe, description, timeout = 10000) {
  const deadline = performance.now() + timeout;
  while (performance.now() < deadline) {
    const value = probe();
    if (value) return value;
    await delay(25);
  }
  assert.fail(description);
}

const browser = await chromium.launch({ channel: 'chrome' });
try {
  const page = await browser.newPage({ viewport: { width: 1200, height: 850 } });
  const errors = [], sessions = [];
  let prepared = false;
  const catalogue = {
    configs: [{ name: 'depthpro-dav2', title: 'Demo config' }],
    backgrounds: [{ title: 'Demo background', versions: [{ name: 'background', kind: 'exact' }] }],
    objects: [{ title: 'Demo object', versions: [{ name: 'object', kind: 'exact' }] }],
  };
  await page.route('**/data/catalog/catalog.json', route => route.fulfill(
    prepared ? { json: catalogue } : { status: 404 }));
  // Source switching needs catalogue entries, but does not depend on prepared video files.
  await page.route(`${root}/web/?embed=1&**`, route => route.fulfill({ contentType: 'text/html', body: '<p>Prepared preview</p>' }));
  page.on('pageerror', e => errors.push(e.message));
  page.on('websocket', socket => {
    if (new URL(socket.url()).pathname !== '/api/compositor/stream') return;
    const connection = { controls: [], replies: [], frames: new Set(), lastFrame: null, closed: false };
    sessions.push(connection);
    socket.on('framesent', ({ payload }) => {
      if (typeof payload === 'string') connection.controls.push(JSON.parse(payload));
    });
    socket.on('framereceived', ({ payload }) => {
      if (typeof payload === 'string') {
        connection.replies.push(JSON.parse(payload));
      } else {
        connection.lastFrame = JSON.parse(payload.subarray(0, payload.indexOf(10)).toString());
        connection.frames.add(connection.lastFrame.frame);
      }
    });
    socket.on('close', () => { connection.closed = true; });
  });

  const stage = `${root}/app/#stage/icf`;
  const nav = page.getByRole('navigation', { name: 'Views' });
  const source = page.locator('#pick-source');
  const icfSelected = source.locator('option[value="icf"]:checked');
  const screen = page.locator('#icf-frame');
  const preset = page.locator('#pick-preset');
  const button = page.locator('#icf-connect');
  const sent = (session, after, predicate) => waitUntil(
    () => session.controls.slice(after).find(predicate), 'Expected a control message from the Stage');
  const keyState = (session, after, keys) => sent(session, after,
    message => message.type === 'keys' && message.keys.join() === keys.join());
  const acknowledged = (session, message) => waitUntil(
    () => session.lastFrame?.input_seq >= message.seq, `The compositor did not acknowledge input ${message.seq}`);
  const ready = session => session.replies.find(message => message.type === 'ready');

  async function waitForLive(session) {
    await page.locator('#icf-frame[data-live]').waitFor({ timeout: 120000 });
    assert.deepEqual(await screen.evaluate(canvas => [canvas.width, canvas.height]), [1280, 720]);
    assert.ok(Number.isSafeInteger(session.lastFrame?.frame), 'The Stage received a numbered frame');
  }

  async function connect() {
    const count = sessions.length;
    assert.equal((await button.textContent()).trim(), 'Connect');
    await button.click();
    const session = await waitUntil(() => sessions[count], 'The Stage did not open its compositor socket');
    await waitForLive(session);
    assert.equal((await button.textContent()).trim(), 'Disconnect');
    return session;
  }

  await page.goto(stage);
  await icfSelected.waitFor({ state: 'attached' });
  assert.ok(await source.locator('option[value="prepared"]').isDisabled(), 'ICF works without a catalogue');
  assert.deepEqual(await nav.getByRole('link').allTextContents(), ['Library', 'Configs', 'Stage', 'Story']);
  assert.equal(await nav.getByRole('link', { name: 'Stage', exact: true }).getAttribute('aria-current'), 'page');
  const session = await connect();
  assert.equal(await preset.inputValue(), ready(session).active_preset ?? ready(session).default_preset);
  assert.equal(page.url(), stage, 'Automatically following the worker keeps the implicit Stage link');

  for (const choice of wanted) {
    if (await preset.inputValue() !== choice) {
      const initial = session.lastFrame.frame, replies = session.replies.length;
      await preset.selectOption(choice);
      await waitUntil(() => session.replies.slice(replies).some(m => m.type === 'hello' && m.preset === choice),
        `No hello for ${choice}`, 120000);
      await waitForLive(session);
      assert.ok(session.lastFrame.frame > initial, `${choice} returned a new frame`);
      assert.equal(page.url(), `${stage}/${encodeURIComponent(choice)}`, 'A manual choice updates the Stage link');
    }
    console.log(`played ${choice} at 1280×720`);
  }

  await screen.focus();
  let before = session.controls.length;
  await page.keyboard.down('w');
  const forward = await keyState(session, before, ['KeyW']);
  await acknowledged(session, forward);
  await page.keyboard.down('Control');  // A modifier pressed mid-move must not swallow W's release.
  await page.keyboard.up('w');
  await keyState(session, before, []);
  await page.keyboard.up('Control');

  const right = page.locator('[data-hold="KeyD"]');
  await right.scrollIntoViewIfNeeded();
  const rect = await right.boundingBox();
  assert.ok(rect, 'The Stage movement button is visible');
  await page.mouse.move(rect.x + rect.width / 2, rect.y + rect.height / 2);
  before = session.controls.length;
  await page.mouse.down();
  try {
    await acknowledged(session, await keyState(session, before, ['KeyD']));
  } finally {
    await page.mouse.up();
  }
  await keyState(session, before, []);

  before = session.controls.length;
  await screen.click();
  const click = await sent(session, before, message => message.type === 'click');
  assert.ok(click.x > 0 && click.x < 1 && click.y > 0 && click.y < 1, 'Placement uses normalized image coordinates');
  assert.ok(session.frames.has(click.frame), 'Placement names a received frame');
  await acknowledged(session, click);

  const priorScene = await preset.inputValue();
  await screen.focus();
  before = session.controls.length;
  await page.keyboard.down('w');
  await keyState(session, before, ['KeyW']);
  await nav.getByRole('link', { name: 'Library', exact: true }).click();
  await keyState(session, before, []);
  await waitUntil(() => session.closed, 'Leaving the Stage did not close the socket');
  await page.keyboard.up('w');
  assert.equal(await screen.count(), 0);

  prepared = true;
  await page.goto(stage);
  await page.reload();
  await icfSelected.waitFor({ state: 'attached' });
  let next = await connect();
  const resumed = ready(next);
  if (!resumed.presets.find(scene => scene.id === priorScene)?.requires_selection) {
    assert.equal(resumed.active_preset, priorScene, 'The worker holds its prerecorded scene across navigation');
  }
  assert.equal(await preset.inputValue(), resumed.active_preset ?? resumed.default_preset);
  assert.equal(page.url(), stage);
  assert.ok(next.controls.every(message => message.type !== 'keys'), 'Reattachment starts with neutral movement');
  const explicit = resumed.presets.find(scene => scene.id !== resumed.active_preset && !scene.requires_selection);
  if (explicit) {
    const prior = next;
    const path = `${stage}/${encodeURIComponent(explicit.id)}`;
    await page.goto(path);
    await waitUntil(() => prior.closed, 'Changing the explicit Stage link did not close the old socket');
    next = await connect();
    assert.equal(await preset.inputValue(), explicit.id, 'A deep link overrides the worker’s active scene');
    assert.equal(page.url(), path);
  }
  await screen.focus();
  before = next.controls.length;
  await page.keyboard.down('w');
  await keyState(next, before, ['KeyW']);
  await source.selectOption('prepared');
  await keyState(next, before, []);
  await waitUntil(() => next.closed, 'Changing the Stage source did not close the socket');
  await page.keyboard.up('w');
  assert.equal(await source.inputValue(), 'prepared');

  await page.goto(`${root}/web/compositor/`);
  await page.waitForURL(stage);
  await icfSelected.waitFor({ state: 'attached' });
  assert.deepEqual(errors, []);
  console.log('native ICF Stage, scene resume and explicit selection, controls, and connection cleanup passed');
} finally {
  await browser.close();
}
