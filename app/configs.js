// The Configs view: every config's methods, cost, real-time verdict, and its camera and occlusion scores (catalog.configs, made by
// tools/build_catalog.py from configs/, data/runs/ and results/). Score explanations come from docs/EVALUATION.md.
import {
  esc,
  commandBox,
  runCommand,
  runName,
  getCatalog,
  configOf,
  BASE,
  sentence,
  intro,
  facts,
  table,
} from './app.js';

let catalog = null;
const STAGES = {
  plate: 'Clean plate',
  camera: 'Camera',
  light: 'Light over time',
  movers: 'Moving things',
  rows: 'Ground rows',
  shadow: 'Light direction',
  gbuffer: 'Surface data',
  depth: 'Depth for hiding',
  matte: 'Cut-out',
  normals: 'Object surface directions',
};
const SLOW = { matte: 'cutting the object out', normals: 'finding the object’s surface directions' };
// The only scores shown: the camera's and hiding behind still things. Whole approaches are compared by eye (docs/EVALUATION.md).
const SHOWN = [
  ['camera.horizon_px', 'Horizon off by', ' px'],
  ['camera.tilt_deg', 'Tilt off by', '°'],
  ['camera.f_pct', 'Focal length off by', ' %'],
  ['camera.walk_px', 'Walk off by', ' px'],
  ['rows.order_pct', 'Ground rows order right', ' %'],
  ['end_to_end.occlusion_share_error', 'Visible share off by'],
];

export const time = s =>
  s >= 3600
    ? `${Math.floor(s / 3600)} h ${Math.round((s % 3600) / 60)} min`
    : s >= 60
      ? `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`
      : s >= 1
        ? `${s.toFixed(1)} s`
        : s >= 0.01
          ? `${Math.round(s * 1000)} ms`
          : `${(s * 1000).toFixed(1)} ms`;
const memory = mb => (mb >= 1024 ? `${(mb / 1024).toFixed(1)} GB` : `${mb} MB`);
const num = x => (x === null || x === undefined ? 'not measured' : String(Number(x.toPrecision(3))));
const title = (items, video) => items.find(i => i.video === video)?.title ?? video;
const caseName = () => {
  // the cost case by its titles in the catalogue
  const k = getCatalog().cost_case;
  return `“${title(getCatalog().backgrounds, k.background)}” and “${title(getCatalog().objects, k.object)}”`;
};
const scoreHelp = key => esc(`${key}: ${catalog.scores[key].text} (${catalog.scores[key].better} is better)`);
export const stageTitle = s => STAGES[s] ?? s;
const stageName = s => stageTitle(s).toLowerCase();
const device = d => (d === 'cpu' ? 'CPU' : d === 'cuda' ? 'GPU' : d ? esc(d) : '–');
const list = xs => (xs.length < 2 ? xs.join('') : `${xs.slice(0, -1).join(', ')} and ${xs.at(-1)}`);
// "the laptop (Intel …)" for the machine the local stages ran on, "the cluster (… L40S)" for the cluster's.
const ranOn = r => `the ${r.runtime === 'local' ? 'laptop' : r.runtime} (${r.machine})`;
function place(c, machine) {
  const r = c.cost?.stages.find(s => s.machine === machine);
  return r ? ranOn(r) : machine;
}

// The three facts of a prepared version (a run of a config on a video, tools/build_catalog.py): what preparing it took and
// on which GPU, the video's length and frame rate, and the preparation's speed beside the video's. null without a run record.
export const rate = x => String(Number(x.toPrecision(2)));
export const COMPUTE =
  'Compute only: the sum of every stage’s own time, loading its models included. Waiting in the cluster’s queue is not counted.';
export function prepFacts(v) {
  if (!v?.run || !v.frames || !v.fps) return null;
  const n = v.frames,
    s = v.run.seconds;
  return [
    ['Preparation', `<span title="${esc(COMPUTE)}">${time(s)}</span>${v.run.gpu ? ` on ${esc(v.run.gpu)}` : ''}`],
    ['Video', `${time(n / v.fps)} at ${rate(v.fps)} pictures per second`],
    ['Speed', `${n} pictures in ${time(s)}: ${rate(n / s)} per second; the video plays ${rate(v.fps)} per second`],
  ];
}

// The real-time verdict in plain words: a bold head and the reason with the number that decides it and the machine it was
// measured on. Every config is prepared ahead.
function realTime(c) {
  const rt = c.result?.real_time;
  if (!rt)
    return {
      head: 'Real time: not known.',
      text: c.untested ? 'This config has never run.' : 'It has not been measured yet: no result file.',
    };
  const [slow, s] = Object.entries(rt.object_stages).sort((a, b) => b[1].seconds_per_frame - a[1].seconds_per_frame)[0];
  const where = place(c, c.cost?.stages.find(r => r.stage === slow)?.machine ?? c.result.machine);
  const perFrame = `${sentence(SLOW[slow] ?? slow)} takes ${time(s.seconds_per_frame)} per frame on ${where}.`;
  return {
    head: 'Not real time: prepared ahead.',
    text: `The videos are processed once, before playing; after that the page plays live. ${perFrame} Real time would need ${Math.round(rt.budget_ms)} ms per frame or less.`,
  };
}

function verdict(c) {
  // as HTML, for the card's disclosure
  const v = realTime(c);
  return `<b>${esc(v.head)}</b> ${esc(v.text)}`;
}

// What preparing the cost case cost, and on which machine each stage ran.
function preparation(c) {
  const slow = c.cost.slowest,
    most = slow.seconds > c.cost.seconds / 2;
  const away = c.cost.stages.filter(r => r.runtime !== 'local'),
    home = c.cost.stages.find(r => r.runtime === 'local');
  const ran =
    !away.length || !home
      ? `Everything ran on ${place(c, (home ?? away[0]).machine)}.`
      : `The ${list(away.map(r => stageName(r.stage)))} ran on ${place(c, away[0].machine)}; the rest on ${place(c, home.machine)}.`;
  return `<b>Preparation took ${esc(time(c.cost.seconds))}</b> for ${esc(caseName(c))}. ${most ? 'Most of it is' : 'The longest step is'} the ${esc(
    stageName(slow.stage),
  )} (${esc(time(slow.seconds))}). ${esc(ran)}`;
}

// The method of every stage, or only the ones that differ from the base config (marked "changed" in the full list).
function methods(c, onlyChanged = false) {
  const row = (stage, method, where, changed) =>
    `<li><span class="muted">${esc(stageTitle(stage))}</span> <code>${esc(method)}</code>${
      where ? ` <span class="muted">${esc(where)}</span>` : ''
    }${changed && !onlyChanged ? ' <span class="badge">changed</span>' : ''}</li>`;
  const rows = c.stages
    .filter(s => s.differs || !onlyChanged)
    .map(s => row(s.stage, s.method, s.runtime !== 'local' && `on ${s.runtime}`, s.differs));
  return rows.length
    ? `<ul class="methods">${rows.join('')}</ul>`
    : '<p class="muted">The same methods as the base config.</p>';
}

// The difference to the base config by which way is better for the score: "▲ better −0.4", "▼ worse +2", "same" or nothing.
function diff(key, x, b) {
  if (x === null || x === undefined || b === null || b === undefined) return '';
  const d = x - b;
  if (Math.abs(d) < 1e-9) return '<span class="mark">same</span>';
  const better = d < 0 === (catalog.scores[key].better === 'lower');
  return `<span class="mark ${better ? 'better">▲ better' : 'worse">▼ worse'}</span> ${d > 0 ? '+' : '−'}${num(Math.abs(d))}`;
}

function stageTable(c) {
  const records = Object.fromEntries((c.cost?.stages ?? []).map(r => [r.stage, r]));
  const rows = c.stages.map(s => {
    const r = records[s.stage],
      params = Object.keys(s.params ?? {}).length ? JSON.stringify(s.params) : '–';
    return `<tr><th scope="row">${esc(stageTitle(s.stage))}</th><td><code>${esc(s.method)}</code></td><td><code>${esc(params)}</code></td>
      <td class="num">${r ? time(r.seconds) : `not run${s.runtime !== 'local' ? ` (${esc(s.runtime)})` : ''}`}</td><td class="num">${r?.seconds_per_frame ? time(r.seconds_per_frame) : '–'}</td>
      <td class="num">${r ? memory(r.peak_mb) : '–'}</td><td>${device(r?.device)}</td></tr>`;
  });
  return table(
    `Every stage for ${esc(caseName(c))}${c.cost ? ` on ${esc(c.cost.machines.join(' and '))}` : ''}`,
    [
      'Stage',
      'Method',
      'Settings',
      '<th scope="col" class="num">Seconds</th>',
      '<th scope="col" class="num">Per frame</th>',
      '<th scope="col" class="num">Memory</th>',
      'Device',
    ],
    `<tbody>${rows.join('')}</tbody>`,
    'stages',
  );
}

// A config in one short card: what differs from the base config, the camera and occlusion scores against it, and the three
// preparation facts of the cost case's two videos; the full sentences, every method and the per-stage table are behind the disclosure.
function card(c, base) {
  const r = c.result,
    isBase = c === base;
  const scores = r
    ? `<table class="scores compact"><tbody>${SHOWN.map(
        ([k, label, unit = '']) => `<tr><th scope="row"><span title="${scoreHelp(k)}">${label}</span></th>
      <td class="num">${num(r.summary[k])}${r.summary[k] === null ? '' : unit}</td>${isBase ? '' : `<td>${diff(k, r.summary[k], base?.result?.summary[k])}</td>`}</tr>`,
      ).join('')}</tbody></table>
    <p class="small muted">Bench ${esc(r.bench)}, ${esc(r.date)}.</p>`
    : `<p class="small">${c.untested ? 'Untested: its methods have never run, so there are no scores yet.' : 'No scores yet.'} To score it, with a page server running:</p>
       ${commandBox(`.venv/bin/python tools/evaluate.py --config ${c.name} --port 8000`)}`;
  const bg = catalog.cost_case.background,
    obj = catalog.cost_case.object;
  const make =
    !c.runs[bg] || !c.runs[obj]
      ? runCommand(
          c.name,
          catalog.objects.find(i => i.video === obj),
        )
      : null;
  const cost = make
    ? `<p class="small">Not prepared for ${esc(caseName(c))} yet. To make it, run from the repository root:</p>${commandBox(make)}`
    : facts(
        [
          ['Background', catalog.backgrounds, bg],
          ['Object', catalog.objects, obj],
        ].flatMap(([label, items, video]) => {
          const item = items.find(i => i.video === video),
            f = prepFacts(item?.versions.find(v => v.config === c.name));
          return f ? [[label, esc(item.title)], ...f] : [];
        }),
      );
  return `<li class="config card-box" id="config-${esc(c.name)}">
  <div class="config-head"><h2>${esc(c.title)}</h2>${c.untested ? '<span class="badge quiet">Untested</span>' : ''}
    ${
      catalog.not_on_stage?.includes(c.name)
        ? ''
        : `<a class="button" href="#stage/${esc(
            runName(
              catalog.backgrounds.find(i => i.video === bg),
              c.name,
            ),
          )}/${esc(
            runName(
              catalog.objects.find(i => i.video === obj),
              c.name,
            ),
          )}/${esc(c.name)}">Try it on the Stage</a>`
    }</div>
  <p>${esc(c.description)}</p>
  <div class="config-body">
    <div><h3>${isBase ? 'Methods' : `Differs from ${esc(base.title)}`}</h3>${methods(c, !isBase)}</div>
    <div><h3>Camera and hiding${isBase ? '' : ` against ${esc(base.title)}`}</h3>${scores}</div>
    <div><h3>Preparation</h3>${cost}</div>
  </div>
  <details${c.name === opened ? ' open' : ''}><summary>The verdict in full, ${isBase ? '' : 'every method, '}every stage’s time and memory</summary>
    <p class="verdict">${verdict(c)}</p>
    <p>${make ? 'Not prepared yet: the command is above.' : preparation(c)}</p>
    ${isBase ? '' : `<h3>Every method</h3>${methods(c)}`}
    ${stageTable(c)}</details>
</li>`;
}

let opened = null;
export function renderConfigs(main, name) {
  catalog = getCatalog();
  opened = name;
  const base = configOf(BASE);
  main.innerHTML = `${intro(
    'Configs',
    `A config names the method of every step that turns a video into something the page can show; each card says how it differs from ${esc(base.title)}, the config the others build on.`,
    `<p class="small muted">Every config does every step ahead of time. Configs are compared by eye on the Stage; the only scores shown are the camera’s and
  hiding behind still things. A preparation time is compute only: the sum of every stage’s own time, loading its models included, without
  waiting in the cluster’s queue. Times and the real-time verdict hold for the machine named with them.</p>`,
  )}
  <ul class="configs">${catalog.configs.map(c => card(c, base)).join('')}</ul>`;
  if (name) document.getElementById(`config-${name}`)?.scrollIntoView();
}
