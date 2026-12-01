// Records the demo videos into data/out/demo/<name>.mp4 (1280 x 720, H.264), each with a one-line <name>.txt caption.
// The server must already run (web/README.md). Frames go through window.renderFrame, as in tools/capture.mjs.
// Usage: node tools/demo.mjs [--port 8000] [--only walk,tree]
// Run tools/evaluate.py --prepare and tools/evaluate.py first: side-by-side uses its park-v1 captures, and they list the garden and the cut-out fox
// in web/clips.local.json.
import { chromium } from 'playwright-core';
import { execFileSync } from 'node:child_process';
import { mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { parseArgs } from 'node:util';

const { values: opt } = parseArgs({ options: { port: { type: 'string', default: '8000' }, only: { type: 'string' } } });
const OUT = 'data/out/demo',
  N = 150,
  STEP = 2 / 30; // 150 frames; 2 m/s at 30 fps

// Per frame: the pair, and optionally a position (x, z) instead of the background's walk, and a light turn.
const keysWalk = () => {
  // as if D, W, A, S were held in turn for 37 or 38 frames each
  let x = -1.2,
    z = 6;
  return Array.from({ length: N }, (_, i) => {
    const [dx, dz] = [
      [1, 0],
      [0, 1],
      [-1, 0],
      [0, -1],
    ][Math.min(3, Math.floor(i / 37.5))];
    x += dx * STEP;
    z += dz * STEP;
    return { obj: 'meadow-v1', bg: 'meadow-v1', x, z };
  });
};
const PAIRS = [
  ['lawn-v1', 'lawn-v1'],
  ['meadow-v1', 'lawn-v1'],
  ['park-v1', 'meadow-v1'],
  ['lawn-v1', 'park-v1'],
  ['meadow-v1', 'park-v1'],
];
const DEMOS = {
  walk: {
    frames: keysWalk(),
    fps: 30,
    caption:
      'meadow-v1: the fox walks right, away, left and back towards the camera at 2 m/s, the moves W, A, S, D make (positions set per frame by the script)',
  },
  tree: {
    frames: Array.from({ length: N }, () => ({ obj: 'park-v1', bg: 'park-v1' })),
    fps: 30,
    caption:
      'park-v1: the fox starts hidden behind the bench, passes behind the tree trunk (about frames 40 to 60) and in front of it (about frame 105); occlusion from one frozen depth picture',
  },
  switch: {
    frames: Array.from({ length: N }, (_, i) => {
      const [obj, bg] = PAIRS[Math.floor(i / 30)];
      return { obj, bg };
    }),
    fps: 30,
    caption:
      'switching every second: robot on lawn, fox on lawn, fox (park) on meadow, robot on park, fox (meadow) on park; each object and background as loaded by the O and B keys',
  },
  cloud: {
    frames: Array.from({ length: N }, () => ({ obj: 'lawn-cloud-v1', bg: 'lawn-cloud-v1' })),
    fps: 30,
    caption:
      'lawn-cloud-v1: a cloud dims the lawn around seconds 2 to 3; the robot and its shadow dim with it (light.json, nothing estimated live)',
  },
  light: {
    frames: Array.from({ length: N }, (_, i) => ({
      obj: 'lawn-sunmove-v1',
      bg: 'park-v1',
      x: -1,
      z: 6,
      turn: [(i * 360) / N, 0],
    })),
    fps: 30,
    caption:
      "park-v1, the light turned once around (what the ; and ' keys do): the robot's shadow swings and its shading follows, from the engine's normals; the background is relit from its estimated G-buffer: the trunk casts a new shadow where the light puts it, the bench casts a soft one, while part of the tree's old shadow stays as a ghost (its crown is mostly above the picture)",
  },
  garden: {
    query: 'normals=model',
    fps: 25,
    frames: Array.from({ length: N }, (_, i) => ({
      obj: 'eval-park-obj',
      bg: 'p017-garden',
      x: -1.5 + (3 * i) / N,
      z: 5,
      turn: [(i * 360) / N, 0],
    })),
    caption:
      'two plain videos, no hand set-up: the fox cut out by prep/object.py on a real garden video (Pittigrilli, Wikimedia Commons, CC BY-SA 4.0), camera estimated (confidence low), normals by prep/normals.py; its feet do not touch the lawn until the horizon is set with [ and ]',
  },
};

const encode = (input, fps, out, filter = []) =>
  execFileSync('ffmpeg', [
    '-v',
    'error',
    '-y',
    '-framerate',
    String(fps),
    ...input,
    ...filter,
    '-c:v',
    'libx264',
    '-crf',
    '18',
    '-pix_fmt',
    'yuv420p',
    '-movflags',
    '+faststart',
    out,
  ]);
const wanted = name => !opt.only || opt.only.split(',').includes(name);
mkdirSync(OUT, { recursive: true });

const browser = await chromium.launch({ channel: 'chrome' });
for (const [name, demo] of Object.entries(DEMOS).filter(([n]) => wanted(n))) {
  const page = await browser.newPage();
  page.on('pageerror', e => console.error('page error:', e.message));
  const [first] = demo.frames;
  await page.goto(`http://127.0.0.1:${opt.port}/web/?obj=${first.obj}&bg=${first.bg}&${demo.query ?? ''}`);
  await page.waitForFunction(() => window.ready);
  const dir = `${OUT}/${name}`;
  rmSync(dir, { recursive: true, force: true });
  mkdirSync(dir);
  for (const [i, f] of demo.frames.entries()) {
    const png = await page.evaluate(
      async ([i, f]) => {
        if (f.obj !== window.obj.name || f.bg !== window.bg.name) await window.switchTo(f.obj, f.bg);
        if (f.x !== undefined) {
          window.bg.track = null;
          Object.assign(window.state, { x: f.x, z: f.z });
        }
        window.setTurn(...(f.turn ?? [0, 0]));
        await window.renderFrame(i % window.bg.clip.frames);
        return document.getElementById('view').toDataURL('image/png').split(',')[1];
      },
      [i, f],
    );
    writeFileSync(`${dir}/${String(i).padStart(4, '0')}.png`, Buffer.from(png, 'base64'));
  }
  await page.close();
  encode(['-i', `${dir}/%04d.png`], demo.fps, `${OUT}/${name}.mp4`);
  writeFileSync(`${OUT}/${name}.txt`, demo.caption + '\n');
  console.log(`${OUT}/${name}.mp4: ${demo.frames.length} frames at ${demo.fps} fps`);
}
await browser.close();

if (wanted('side-by-side')) {
  // plain composite left, ours right, the same walk; each half 640 x 360 on a 1280 x 720 frame
  const [a, b] = ['plain', 'ours'].map(v => `data/out/p029-eval/exact/park-v1/${v}/%04d.png`);
  const label = t => `drawtext=text='${t}':x=12:y=12:fontsize=24:fontcolor=white:box=1:boxcolor=black@0.6`;
  encode(['-i', a, '-framerate', '30', '-i', b], 30, `${OUT}/side-by-side.mp4`, [
    '-filter_complex',
    `[0]scale=640:360,${label('plain composite')}[l];[1]scale=640:360,${label('ours')}[r];[l][r]hstack,pad=1280:720:0:180`,
  ]);
  writeFileSync(
    `${OUT}/side-by-side.txt`,
    'park-v1, the same walk: left the plain composite (hard mask, no shadow, no occlusion), right ours (soft edge, shadow, occlusion behind the trunk and bench)\n',
  );
  console.log(`${OUT}/side-by-side.mp4`);
}
