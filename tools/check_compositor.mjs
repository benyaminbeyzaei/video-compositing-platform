// Run against a serving platform with an attached compositor. Uses installed Chrome.
import assert from 'node:assert/strict';
import { setTimeout as delay } from 'node:timers/promises';
import { parseArgs } from 'node:util';
import { chromium } from 'playwright-core';

const { values } = parseArgs({ options: {
  port: { type: 'string', default: '8000' },
  presets: { type: 'string', default: '' },
  relit: { type: 'boolean', default: false },
} });
const wanted = values.presets.split(',').filter(Boolean);
const root = `http://127.0.0.1:${Number(values.port)}`;

async function waitUntil(probe, description, timeout = 10000) {
  const deadline = performance.now() + timeout;
  while (performance.now() < deadline) {
    const value = await probe();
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
  const preparedConfigs = [
    { name: 'depthpro-dav2', title: 'Demo config' },
    { name: 'depth-fit', title: 'Demo alternative' },
  ];
  const preparedItem = (name, title) => ({ id: name, title, video: name, description: title, tags: [],
    versions: preparedConfigs.map(({ name: config }) => ({ name: `${config}.${name}`, config, kind: 'estimated',
      light: { series: null }, preview: 'data/catalog/demo.mp4', poster: 'data/catalog/demo.jpg' })) });
  const catalogue = {
    configs: preparedConfigs.map(config => ({ ...config, stages: [], runs: {}, description: config.title })),
    backgrounds: [preparedItem('background', 'Demo background')],
    objects: [preparedItem('object', 'Demo object')],
    cost_case: { background: 'background', object: 'object' },
  };
  await page.route('**/data/catalog/catalog.json', route => route.fulfill(
    prepared ? { json: catalogue } : { status: 404 }));
  // Switching back to a prepared config can be checked with a stand-in for the prepared iframe.
  await page.route(`${root}/web/?embed=1&**`, route => route.fulfill({ contentType: 'text/html', body: '<p>Prepared preview</p>' }));
  page.on('pageerror', e => errors.push(e.message));
  page.on('websocket', socket => {
    if (new URL(socket.url()).pathname !== '/api/compositor/stream') return;
    const connection = { controls: [], replies: [], frames: new Set(), lastFrame: null, lastPicture: null, closed: false };
    sessions.push(connection);
    socket.on('framesent', ({ payload }) => {
      if (typeof payload === 'string') connection.controls.push(JSON.parse(payload));
    });
    socket.on('framereceived', ({ payload }) => {
      if (typeof payload === 'string') {
        connection.replies.push(JSON.parse(payload));
      } else {
        connection.lastPicture = payload;
        connection.lastFrame = JSON.parse(payload.subarray(0, payload.indexOf(10)).toString());
        connection.frames.add(connection.lastFrame.frame);
      }
    });
    socket.on('close', () => { connection.closed = true; });
  });

  const stage = `${root}/app/#stage/icf`;
  const preparedStage = `${root}/app/#stage/depth-fit.background/depth-fit.object/depth-fit`;
  const nav = page.getByRole('navigation', { name: 'Views' });
  const config = page.locator('#pick-config');
  const icfSelected = config.locator('option[value="icf"]:checked');
  const screen = page.locator('#icf-frame');
  const preset = page.locator('#pick-preset');
  const actor = page.locator('#pick-actor');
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
    if (values.relit) await waitUntil(
      () => session.lastFrame?.placed && session.lastFrame.relit && session.lastFrame.shadowed,
      'The worker did not render a relit actor with a shadow', 120000);
  }

  async function attached(count) {
    const session = await waitUntil(() => sessions[count], 'The Stage did not open its compositor socket');
    await waitForLive(session);
    assert.equal((await button.textContent()).trim(), 'Disconnect');
    return session;
  }

  async function selectPair(session, sceneId, actorId, choose) {
    const initial = session.lastFrame.frame, controls = session.controls.length, replies = session.replies.length;
    await choose();
    await sent(session, controls, message => message.type === 'open' && message.preset === sceneId &&
      (actorId === null || message.actor === actorId));
    await waitUntil(() => session.replies.slice(replies).some(message => message.type === 'hello' &&
      message.preset === sceneId && (actorId === null || message.actor === actorId)),
    `No hello for ${sceneId}${actorId === null ? '' : ` with ${actorId}`}`, 120000);
    await waitForLive(session);
    assert.ok(session.lastFrame.frame > initial, `${sceneId} returned a new frame`);
  }

  await page.goto(`${root}/app/#stage`);
  await icfSelected.waitFor({ state: 'attached' });
  assert.deepEqual(await config.locator('option').evaluateAll(options => options.map(option => option.value)), ['icf']);
  assert.equal(await page.locator('#pick-source').count(), 0, 'Stage has one config picker');
  assert.deepEqual(await nav.getByRole('link').allTextContents(), ['Library', 'Configs', 'Stage', 'Story']);
  assert.equal(await nav.getByRole('link', { name: 'Stage', exact: true }).getAttribute('aria-current'), 'page');
  assert.equal((await button.textContent()).trim(), 'Connect');
  assert.equal(sessions.length, 0, 'The catalogue-free fallback waits for Connect');
  await button.click();
  const session = await attached(0);
  assert.equal(await preset.inputValue(), ready(session).active_preset ?? ready(session).default_preset);
  assert.match(page.url(), /#stage(?:\/icf)?$/, 'Automatically following the worker keeps an implicit Stage link');

  const actors = ready(session).actors ?? [];
  const options = await actor.locator('option').evaluateAll(entries => entries.map(entry => entry.value));
  const originalActor = await actor.inputValue();
  const alternateActor = actors.find(({ id }) => id !== originalActor)?.id ?? null;
  if (actors.length) {
    assert.deepEqual(options, actors.map(({ id }) => id), 'The foreground menu lists the worker\'s actors');
    assert.equal(originalActor, session.replies.find(reply => reply.type === 'hello')?.actor);
  } else {
    assert.equal(options.length, 1, 'A legacy preset offers only its default actor');
  }
  if (alternateActor) {
    const present = await preset.inputValue(), currentUrl = page.url();
    await selectPair(session, present, alternateActor, () => actor.selectOption(alternateActor));
    assert.equal(await preset.inputValue(), present, 'Changing actor preserves the scene');
    assert.equal(await actor.inputValue(), alternateActor);
    assert.equal(page.url(), currentUrl, 'Changing actor preserves the scene URL');
  }

  for (const choice of wanted) {
    if (await preset.inputValue() !== choice) {
      await selectPair(session, choice, alternateActor, () => preset.selectOption(choice));
      if (alternateActor) assert.equal(await actor.inputValue(), alternateActor, 'Changing scene keeps a chosen actor');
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

  if (ready(session).actor_resize) {
    const resizeActor = async (step, input) => {
      const offset = session.controls.length;
      await input();
      await acknowledged(session, await sent(session, offset, message => message.type === 'resize' && message.step === step));
    };
    const synthetic = actors.some(({ id }) => id === 'test-actor');
    const foregroundPixels = () => screen.evaluate(canvas => {
      const rgba = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
      let pixels = 0;
      for (let offset = 0; offset < rgba.length; offset += 4) {
        const r = rgba[offset], g = rgba[offset + 1], b = rgba[offset + 2];
        if ((r > 220 && g > 130 && g < 210 && b < 155) || (r > 95 && r < 180 && g > 160 && b > 230)) pixels++;
      }
      return pixels;
    });
    const initial = synthetic ? await foregroundPixels() : 0;
    await resizeActor(1, () => page.locator('#icf-larger').click());
    const enlarged = synthetic ? await waitUntil(async () => {
      const pixels = await foregroundPixels();
      return pixels > initial && pixels;
    }, 'The rendered foreground did not get larger') : 0;
    await resizeActor(-1, () => page.locator('#icf-smaller').click());
    if (synthetic) await waitUntil(async () => await foregroundPixels() < enlarged, 'The rendered foreground did not get smaller');
    await screen.focus();
    await resizeActor(1, () => page.keyboard.press('Shift+Equal'));
    await resizeActor(-1, () => page.keyboard.press('Minus'));
    console.log('Foreground resize buttons and keyboard shortcuts passed');
  }

  const priorScene = await preset.inputValue(), priorActor = await actor.inputValue();
  await screen.focus();
  before = session.controls.length;
  await page.keyboard.down('w');
  await keyState(session, before, ['KeyW']);
  await nav.getByRole('link', { name: 'Library', exact: true }).click();
  await keyState(session, before, []);
  await waitUntil(() => session.closed, 'Leaving the Stage did not close the socket');
  await page.keyboard.up('w');
  assert.equal(await screen.count(), 0);
  const libraryDemo = page.getByRole('link', { name: 'Open ICF compositor', exact: true });
  await libraryDemo.waitFor();
  assert.equal(await libraryDemo.getAttribute('href'), '#stage/icf', 'The catalogue-free Library links directly to the demo');
  assert.ok(await page.getByText('.venv/bin/python tools/build_catalog.py', { exact: true }).isVisible(),
    'The catalogue-free Library retains the prepared setup command');

  prepared = true;
  await page.goto(preparedStage);
  await page.reload();
  await config.locator('option[value="depth-fit"]:checked').waitFor({ state: 'attached' });
  assert.equal(await page.locator('#pick-bg').inputValue(), 'depth-fit.background');
  assert.equal(await page.locator('#pick-obj').inputValue(), 'depth-fit.object');
  assert.equal(await config.locator('option[value="icf"]').textContent(), 'ICF compositor');
  let count = sessions.length;
  await config.selectOption('icf');
  const next = await attached(count);
  const resumed = ready(next);
  if (!resumed.presets.find(scene => scene.id === priorScene)?.requires_selection) {
    assert.equal(resumed.active_preset, priorScene, 'The worker holds its prerecorded scene across navigation');
    if (actors.length) assert.equal(resumed.active_actor, priorActor, 'The worker holds its actor across navigation');
  }
  assert.equal(await preset.inputValue(), resumed.active_preset ?? resumed.default_preset);
  if (resumed.active_actor) assert.equal(await actor.inputValue(), resumed.active_actor, 'The Stage resumes the active actor');
  assert.equal(page.url(), stage);
  assert.ok(next.controls.every(message => message.type !== 'keys'), 'Reattachment starts with neutral movement');
  await screen.focus();
  before = next.controls.length;
  await page.keyboard.down('w');
  await keyState(next, before, ['KeyW']);
  await config.selectOption('depth-fit');
  await keyState(next, before, []);
  await waitUntil(() => next.closed, 'Selecting a prepared config did not close the socket');
  await page.keyboard.up('w');
  await page.waitForURL(preparedStage);
  assert.equal(await config.inputValue(), 'depth-fit');
  assert.equal(await actor.count(), 0, 'The ICF actor menu is scoped to the ICF config');
  assert.equal(await page.locator('#pick-bg').inputValue(), 'depth-fit.background');
  assert.equal(await page.locator('#pick-obj').inputValue(), 'depth-fit.object');
  const iframe = new URL(await page.locator('#frame').getAttribute('src'), root + '/app/');
  assert.equal(iframe.searchParams.get('bg'), 'depth-fit.background');
  assert.equal(iframe.searchParams.get('obj'), 'depth-fit.object');

  const explicit = resumed.presets.find(scene => scene.id !== resumed.active_preset && !scene.requires_selection);
  if (explicit) {
    const path = `${stage}/${encodeURIComponent(explicit.id)}`;
    count = sessions.length;
    await page.goto(path);
    const deepLinked = await attached(count);
    assert.equal(await preset.inputValue(), explicit.id, 'A deep link overrides the worker’s active scene');
    assert.equal(page.url(), path);
    await button.click();
    await waitUntil(() => deepLinked.closed, 'Disconnect did not close the socket');
    assert.equal((await button.textContent()).trim(), 'Connect');
    assert.equal(sessions.length, count + 1, 'Automatic connection happens once per Stage entry');
  }

  await nav.getByRole('link', { name: 'Configs', exact: true }).click();
  await page.getByRole('heading', { name: 'ICF compositor', exact: true }).waitFor();
  await nav.getByRole('link', { name: 'Library', exact: true }).click();
  const libraryConfig = page.locator('#library-config');
  await libraryConfig.waitFor();
  assert.deepEqual(await libraryConfig.locator('option').evaluateAll(options => options.map(option => option.value)),
    preparedConfigs.map(({ name }) => name), 'The Library filters prepared clips using prepared configs');

  count = sessions.length;
  await page.goto(`${root}/web/compositor/`);
  await page.waitForURL(stage);
  await icfSelected.waitFor({ state: 'attached' });
  const legacy = await attached(count);
  await button.click();
  await waitUntil(() => legacy.closed, 'Disconnect did not release the legacy-route connection');

  const oldProtocol = await browser.newPage();
  oldProtocol.on('pageerror', error => errors.push(error.message));
  let oldOpen;
  await oldProtocol.routeWebSocket('**/api/compositor/stream', socket => {
    socket.onMessage(payload => {
      const message = JSON.parse(payload);
      if (message.type !== 'open') return;
      oldOpen = message;
      socket.send(JSON.stringify({ type: 'loading', message: 'Starting compositor…' }));
      socket.send(JSON.stringify({ type: 'hello', preset: 'fixed', width: 1280, height: 720 }));
      socket.send(session.lastPicture);
    });
    socket.send(JSON.stringify({ type: 'ready', protocol: 1, default_preset: 'fixed', active_preset: 'fixed',
      presets: [{ id: 'fixed', label: 'Fixed camera' }] }));
  });
  await oldProtocol.goto(stage);
  await oldProtocol.locator('#icf-frame[data-live]').waitFor();
  const oldActor = oldProtocol.locator('#pick-actor');
  assert.equal(await oldActor.locator('option').count(), 1, 'Legacy workers offer a default-only actor menu');
  assert.equal(await oldProtocol.locator('#icf-larger').isVisible(), false, 'Resize controls require worker support');
  assert.deepEqual(oldOpen, { type: 'open', preset: 'fixed' }, 'Legacy open sends the scene without an actor field');
  await oldProtocol.close();
  assert.deepEqual(errors, []);
  console.log('ICF config switching, scene and actor selection, movement, legacy compatibility, and connection cleanup passed');
} finally {
  await browser.close();
}
