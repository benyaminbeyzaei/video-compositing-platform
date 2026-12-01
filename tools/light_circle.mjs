// Turns the light a full circle in key-press steps on one frame of the page and prints, per step, the picture's mean
// brightness (0-255, all channels), and the largest change between two steps: a flash would show as a jump.
// Also the median time of a step (light turned: the light pass runs) against redrawing the same light (cached), each
// from the call to its finished picture. Saves the pictures at the --save angles. The server must already run.
// Usage: node tools/light_circle.mjs <name> --query "obj=...&bg=..." [--frame 0] [--step 5] [--save 0,120,240] [--port 8000]
//   -> data/out/<name>/turn-<deg>.png and result.json (what it prints)
import { chromium } from 'playwright-core';
import { mkdirSync, writeFileSync } from 'node:fs';
import { parseArgs } from 'node:util';

const {
  values: opt,
  positionals: [name],
} = parseArgs({
  allowPositionals: true,
  options: {
    query: { type: 'string', default: '' },
    frame: { type: 'string', default: '0' },
    step: { type: 'string', default: '5' },
    save: { type: 'string', default: '0,120,240' },
    port: { type: 'string', default: '8000' },
  },
});
if (!name)
  throw new Error('usage: node tools/light_circle.mjs <name> --query ... [--frame 0] [--step 5] [--port 8000]');

const browser = await chromium.launch({ channel: 'chrome' });
const page = await browser.newPage();
page.on('pageerror', e => console.error('page error:', e.message));
await page.goto(`http://127.0.0.1:${opt.port}/web/?${opt.query}`);
await page.waitForFunction(() => window.ready);
mkdirSync(`data/out/${name}`, { recursive: true });
const save = opt.save.split(',').map(Number),
  means = [],
  turnMs = [],
  sameMs = [];
for (let deg = 0; deg <= 360; deg += +opt.step) {
  const [mean, png, ms, same] = await page.evaluate(
    async ([deg, frame, keep]) => {
      const view = document.getElementById('view'),
        gl = view.getContext('webgl2'),
        one = new Uint8Array(4);
      const timed = async () => {
        // readPixels waits until the GPU has finished the picture
        const t0 = performance.now();
        await window.renderFrame(frame);
        gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, one);
        return performance.now() - t0;
      };
      window.setTurn(deg % 360, 0);
      const ms = await timed(),
        same = await timed();
      const c = document.createElement('canvas');
      [c.width, c.height] = [view.width, view.height];
      const px = c.getContext('2d');
      px.drawImage(view, 0, 0);
      const data = px.getImageData(0, 0, c.width, c.height).data;
      let sum = 0;
      for (let k = 0; k < data.length; k += 4) sum += data[k] + data[k + 1] + data[k + 2];
      return [sum / ((data.length / 4) * 3), keep ? view.toDataURL('image/png').split(',')[1] : null, ms, same];
    },
    [deg, +opt.frame, save.includes(deg)],
  );
  means.push(mean);
  if (deg) {
    turnMs.push(ms);
    sameMs.push(same);
  }
  if (png) writeFileSync(`data/out/${name}/turn-${deg}.png`, Buffer.from(png, 'base64'));
}
const steps = means.slice(1).map((m, k) => Math.abs(m - means[k]));
const median = a => +[...a].sort((x, y) => x - y)[a.length >> 1].toFixed(2);
const result = JSON.stringify({
  step_deg: +opt.step,
  ms_light_turned: median(turnMs),
  ms_same_light: median(sameMs),
  means: means.map(m => +m.toFixed(3)),
  largest_step_change: +Math.max(...steps).toFixed(3),
  at_deg: steps.indexOf(Math.max(...steps)) * +opt.step,
});
writeFileSync(`data/out/${name}/result.json`, result);
console.log(result);
await browser.close();
