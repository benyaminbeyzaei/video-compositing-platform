// Run against a serving platform with an attached compositor. Uses installed Chrome.
import assert from 'node:assert/strict';
import { parseArgs } from 'node:util';
import { chromium } from 'playwright-core';

const { values } = parseArgs({ options: {
  port: { type: 'string', default: '8000' },
  presets: { type: 'string', default: '' },
} });
const wanted = values.presets.split(',').filter(Boolean);
const root = `http://127.0.0.1:${Number(values.port)}`;
const browser = await chromium.launch({ channel: 'chrome' });
try {
  const page = await browser.newPage({ viewport: { width: 1200, height: 850 } });
  const errors = [], controls = [];
  let lastFrame = null;
  page.on('pageerror', e => errors.push(e.message));
  page.on('websocket', socket => {
    socket.on('framesent', ({ payload }) => {
      if (typeof payload === 'string') controls.push(JSON.parse(payload));
    });
    socket.on('framereceived', ({ payload }) => {
      if (!Buffer.isBuffer(payload)) return;
      lastFrame = JSON.parse(payload.subarray(0, payload.indexOf(10)).toString());
    });
  });
  const screen = page.locator('#frame');
  const waitForLive = async () => {
    await screen.locator('xpath=self::*[@data-live]').waitFor({ timeout: 120000 });
    assert.deepEqual(await screen.evaluate(canvas => [canvas.width, canvas.height]), [1280, 720]);
    assert.ok(lastFrame && Number.isSafeInteger(lastFrame.frame));
  };
  await page.goto(`${root}/web/compositor/`);
  await page.getByRole('button', { name: 'Connect', exact: true }).click();
  await waitForLive();
  for (const choice of wanted) {
    const initial = lastFrame.frame;
    if (await page.locator('#preset').inputValue() !== choice) {
      await page.locator('#preset').selectOption(choice);
      await waitForLive();
      assert.ok(lastFrame.frame > initial, `${choice} returned a new frame`);
    }
    console.log(`played ${choice} at 1280×720`);
  }
  await screen.focus();
  await page.keyboard.down('w');
  await page.waitForTimeout(350);
  await page.keyboard.up('w');
  await screen.click();
  await page.getByRole('button', { name: 'Disconnect', exact: true }).click();
  assert.ok(controls.some(m => m.type === 'keys' && m.keys.includes('KeyW')));
  assert.ok(controls.some(m => m.type === 'keys' && m.keys.length === 0));
  assert.ok(controls.some(m => m.type === 'click' && Number.isSafeInteger(m.frame) && m.x > 0 && m.y > 0));
  assert.deepEqual(errors, []);
  console.log('keyboard, frame-aligned clicks, and disconnect passed');
} finally {
  await browser.close();
}
