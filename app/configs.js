// The Configs and Compare views: every config's methods, cost, real-time verdict and scores (catalog.configs, made by
// tools/build_catalog.py from configs/, data/runs/ and results/). Score explanations come from docs/EVALUATION.md.
import { esc, commandBox, runCommand, runName, getCatalog, sentence, kindLabel, intro, facts, table } from './app.js';

let catalog = null;
const STAGES = { plate: 'Clean plate', camera: 'Camera', light: 'Light over time', rows: 'Ground rows', shadow: 'Light direction',
  gbuffer: 'Surface data', depth: 'Depth for hiding', matte: 'Cut-out', normals: 'Object surface directions' };
const SLOW = { matte: 'cutting the object out', normals: 'finding the object’s surface directions', 'live chroma key': 'cutting the object out' };
const HEADLINE = [['end_to_end.box', 'Final picture error'], ['depth.order_pct', 'Depth order right', ' %'],
  ['cutout.alpha_edge', 'Cut-out edge error'], ['camera.horizon_px', 'Horizon off by', ' px']];

export const time = s => s >= 3600 ? `${Math.floor(s / 3600)} h ${Math.round(s % 3600 / 60)} min`
  : s >= 60 ? `${Math.floor(s / 60)} min ${Math.round(s % 60)} s` : s >= 1 ? `${s.toFixed(1)} s` : s >= 0.01 ? `${Math.round(s * 1000)} ms` : `${(s * 1000).toFixed(1)} ms`;
const memory = mb => mb >= 1024 ? `${(mb / 1024).toFixed(1)} GB` : `${mb} MB`;
const num = x => x === null || x === undefined ? 'not measured' : String(Number(x.toPrecision(3)));
const title = (items, video) => items.find(i => i.video === video)?.title ?? video;
const caseName = c => {  // the cost case by the titles the Library shows; a live config prepares no object
  const k = getCatalog().cost_case, bg = title(getCatalog().backgrounds, k.background);
  return c?.kind === 'live' ? `“${bg}”` : `“${bg}” and “${title(getCatalog().objects, k.object)}”`;
};
const scoreHelp = key => esc(`${key}: ${catalog.scores[key].text} (${catalog.scores[key].better} is better)`);
const stageTitle = s => STAGES[s] ?? s;
const stageName = s => stageTitle(s).toLowerCase();
const device = d => d === 'cpu' ? 'CPU' : d === 'cuda' ? 'GPU' : d ? esc(d) : '–';
const list = xs => xs.length < 2 ? xs.join('') : `${xs.slice(0, -1).join(', ')} and ${xs.at(-1)}`;
// "the laptop (Intel …)" for the machine the local stages ran on, "the cluster (… L40S)" for the cluster's.
const ranOn = r => `the ${r.runtime === 'local' ? 'laptop' : r.runtime} (${r.machine})`;
function place(c, machine) {
  const r = c.cost?.stages.find(s => s.machine === machine);
  return r ? ranOn(r) : machine;
}

// The real-time verdict in plain words: a bold head, the reason with the numbers that decide it and the machine each was
// measured on, and a short form with one number for the Stage and Compare.
function realTime(c) {
  const rt = c.result?.real_time;
  if (!rt) return { brief: 'Not known', head: 'Real time: not known.', text: c.untested ? 'This config has never run.' : 'It has not been measured yet: no result file.' };
  const need = `${Math.round(rt.budget_ms)} ms`, page = rt.page.frame_ms_p95, browser = place(c, c.result.machine);
  const drawn = `the page draws 19 of 20 frames within ${page} ms`;
  const [slow, s] = Object.entries(rt.object_stages).sort((a, b) => b[1].seconds_per_frame - a[1].seconds_per_frame)[0];
  const what = sentence(SLOW[slow] ?? slow);
  if (c.kind === 'prepared') {
    const where = place(c, c.cost?.stages.find(r => r.stage === slow)?.machine ?? c.result.machine);
    const perFrame = `${what} takes ${time(s.seconds_per_frame)} per frame on ${where}.`;
    return { brief: 'No, prepared ahead', head: 'Not real time: prepared ahead.',
      text: `The videos are processed once, before playing; after that the page plays live. ${perFrame} Real time would need ${need} per frame or less.`,
      short: perFrame };
  }
  const key = `${what} takes ${time(s.seconds_per_frame)} per frame`;
  if (rt.real_time === 'yes') return { brief: 'Yes', head: `Real time: yes on ${browser}.`,
    text: `${key} and ${drawn}; real time needs ${need} or less.`, short: `19 of 20 frames are drawn within ${page} ms.` };
  const over = ms => `${Math.round(ms - rt.budget_ms)} ms too slow`;
  const why = !s.fast_enough ? `${key}, ${over(s.seconds_per_frame * 1000)}.`
    : `${what} is fast enough (${time(s.seconds_per_frame)} per frame), but ${drawn}, ${over(page)}.`;
  return { brief: `No, ${over(!s.fast_enough ? s.seconds_per_frame * 1000 : page)}`, head: `Real time: no on ${browser}.`, text: `${why} Real time needs ${need} per frame or less.`,
    short: !s.fast_enough ? `${key}.` : `${sentence(drawn)}.` };
}

// The verdict as HTML: the whole for a card, the bold head and one number for the Stage and Compare.
export function verdict(c, short = false) {
  const v = realTime(c);
  return `<b>${esc(v.head)}</b> ${esc(short ? v.short ?? v.text : v.text)}`;
}

// What preparing the cost case cost, and on which machine each stage ran.
function preparation(c) {
  const slow = c.cost.slowest, most = slow.seconds > c.cost.seconds / 2;
  const away = c.cost.stages.filter(r => r.runtime !== 'local'), home = c.cost.stages.find(r => r.runtime === 'local');
  const ran = !away.length || !home ? `Everything ran on ${place(c, (home ?? away[0]).machine)}.`
    : `The ${list(away.map(r => stageName(r.stage)))} ran on ${place(c, away[0].machine)}; the rest on ${place(c, home.machine)}.`;
  return `<b>Preparation took ${esc(time(c.cost.seconds))}</b> for ${esc(caseName(c))}${c.kind === 'live' ? ' (the background only: the object is cut out live)' : ''}. ${most ? 'Most of it is' : 'The longest step is'} the ${
    esc(stageName(slow.stage))} (${esc(time(slow.seconds))}). ${esc(ran)}`;
}

// The method of every stage, or only the ones that differ from the default (marked "changed" in the full list).
function methods(c, onlyChanged = false) {
  const row = (stage, method, where, changed) => `<li><span class="muted">${esc(stageTitle(stage))}</span> <code>${esc(method)}</code>${
    where ? ` <span class="muted">${esc(where)}</span>` : ''}${changed && !onlyChanged ? ' <span class="badge">changed</span>' : ''}</li>`;
  const rows = c.stages.filter(s => s.differs || !onlyChanged).map(s => row(s.stage, s.method, s.runtime !== 'local' && `on ${s.runtime}`, s.differs));
  if (c.live) rows.push(row('matte', c.live.method, 'live, in the browser', true));
  return rows.length ? `<ul class="methods">${rows.join('')}</ul>` : '<p class="muted">The same methods as the default.</p>';
}

// The difference to the default by which way is better for the score: "▲ better −0.4", "▼ worse +2", "same" or nothing.
function diff(key, x, b) {
  if (x === null || x === undefined || b === null || b === undefined) return '';
  const d = x - b;
  if (Math.abs(d) < 1e-9) return '<span class="mark">same</span>';
  const better = (d < 0) === (catalog.scores[key].better === 'lower');
  return `<span class="mark ${better ? 'better">▲ better' : 'worse">▼ worse'}</span> ${d > 0 ? '+' : '−'}${num(Math.abs(d))}`;
}

function stageTable(c) {
  const records = Object.fromEntries((c.cost?.stages ?? []).map(r => [r.stage, r]));
  const rows = c.stages.map(s => {
    const r = records[s.stage], params = Object.keys(s.params ?? {}).length ? JSON.stringify(s.params) : '–';
    return `<tr><th scope="row">${esc(stageTitle(s.stage))}</th><td><code>${esc(s.method)}</code></td><td><code>${esc(params)}</code></td>
      <td class="num">${r ? time(r.seconds) : `not run${s.runtime !== 'local' ? ` (${esc(s.runtime)})` : ''}`}</td><td class="num">${r?.seconds_per_frame ? time(r.seconds_per_frame) : '–'}</td>
      <td class="num">${r ? memory(r.peak_mb) : '–'}</td><td>${device(r?.device)}</td></tr>`;
  });
  const key = c.result?.real_time.object_stages['live chroma key']?.seconds_per_frame;
  if (c.live) rows.push(`<tr><th scope="row">Cut-out</th><td><code>${esc(c.live.method)}</code></td><td><code>${esc(JSON.stringify(c.live.params))}</code></td>
    <td colspan="4">on every frame in the browser: ${key ? `${time(key)} per frame` : 'not measured'}</td></tr>`);
  return table(`Every stage for ${esc(caseName(c))}${c.cost ? ` on ${esc(c.cost.machines.join(' and '))}` : ''}`,
    ['Stage', 'Method', 'Settings', '<th scope="col" class="num">Seconds</th>', '<th scope="col" class="num">Per frame</th>', '<th scope="col" class="num">Memory</th>', 'Device'], `<tbody>${rows.join('')}</tbody>`, 'stages');
}

// One run's time per stage (the Library's item page): seconds, per frame, device, where it ran, and the total.
export function stageTimes(rows, what) {
  return `<section class="section"><h2>Time per stage</h2>${table(`Preparing ${esc(what)} with this config`,
    ['Stage', '<th scope="col" class="num">Seconds</th>', '<th scope="col" class="num">Per frame</th>', 'Device', 'Ran on'],
    `<tbody>${rows.map(r => `<tr><th scope="row">${esc(stageTitle(r.stage))}</th><td class="num">${time(r.seconds)}</td>
      <td class="num">${r.seconds_per_frame ? time(r.seconds_per_frame) : '–'}</td><td>${device(r.device)}</td><td>${esc(ranOn(r))}</td></tr>`).join('')}</tbody>
    <tfoot><tr><th scope="row">Total</th><td class="num">${time(rows.reduce((t, r) => t + r.seconds, 0))}</td><td colspan="3"></td></tr></tfoot>`, 'stages compact')}</section>`;
}

// A config in one short card: what differs from the default, the headline scores against it, and a fact row for real time and
// cost; the full sentences, every method and the per-stage table are behind the disclosure.
function card(c, base) {
  const r = c.result, isBase = c === base;
  const scores = r ? `<table class="scores compact"><tbody>${HEADLINE.map(([k, label, unit = '']) => `<tr><th scope="row"><span title="${scoreHelp(k)}">${label}</span></th>
      <td class="num">${num(r.summary[k])}${r.summary[k] === null ? '' : unit}</td>${isBase ? '' : `<td>${diff(k, r.summary[k], base?.result?.summary[k])}</td>`}</tr>`).join('')}</tbody></table>
    <p class="small muted">Bench ${esc(r.bench)}, ${esc(r.date)}. <a href="#compare">All scores</a></p>`
    : `<p class="small">${c.untested ? 'Untested: its methods have never run, so there are no scores yet.' : 'No scores yet.'} To score it, with a page server running:</p>
       ${commandBox(`.venv/bin/python tools/evaluate.py --config ${c.name} --port 8000`)}`;
  const bg = catalog.cost_case.background, obj = catalog.cost_case.object;
  const make = !c.runs[bg] || (c.kind === 'prepared' && !c.runs[obj])
    ? runCommand(c.name, catalog[c.kind === 'prepared' ? 'objects' : 'backgrounds'].find(i => i.video === (c.kind === 'prepared' ? obj : bg))) : null;
  const runtimes = [...new Set(c.cost?.stages.map(x => x.runtime === 'local' ? 'laptop' : x.runtime))];
  const cost = make ? `<p class="small">Not prepared for ${esc(caseName(c))} yet. To make it, run from the repository root:</p>${commandBox(make)}`
    : facts([['Preparation', time(c.cost.seconds)], ['Longest step', `${esc(stageName(c.cost.slowest.stage))}, ${time(c.cost.slowest.seconds)}`],
        ['Ran on', `<span title="${esc(c.cost.machines.join('; '))}">${esc(list(runtimes))}</span>`]]);
  return `<li class="config card-box" id="config-${esc(c.name)}">
  <div class="config-head"><h2>${esc(c.title)}</h2><span class="badge">${kindLabel(c)}</span>${c.untested ? '<span class="badge quiet">Untested</span>' : ''}
    <a class="button" href="#stage/${esc(runName(catalog.backgrounds.find(i => i.video === bg), c.name))}/${c.kind === 'live' ? 'live:test'
    : esc(runName(catalog.objects.find(i => i.video === obj), c.name))}/${esc(c.name)}">Try it on the Stage</a></div>
  <p>${esc(c.description)}</p>
  <div class="config-body">
    <div><h3>${isBase ? 'Methods' : 'Differs from the default'}</h3>${methods(c, !isBase)}</div>
    <div><h3>Scores${isBase ? '' : ' against the default'}</h3>${scores}</div>
    <div><h3>Real time and cost</h3>${facts([['Real time', esc(realTime(c).brief)]])}${cost}</div>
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
  main.innerHTML = `${intro('Configs', 'A config names the method of every step that turns a video into something the page can show; each card says how it differs from the default.',
  `<p class="small muted"><b>Prepared</b> configs do every step ahead of time; <b>Live</b> configs cut the object out on every frame in the browser,
  from a camera or a video. Times and the real-time verdict hold for the machine named under “The verdict in full”.</p>`)}
  <ul class="configs">${catalog.configs.map(c => card(c, catalog.configs.find(x => x.name === 'default'))).join('')}</ul>`;
  if (name) document.getElementById(`config-${name}`)?.scrollIntoView();
}

// ---- Compare ----

const GROUPS = [['Stages', ['camera', 'depth', 'rows', 'cutout', 'light', 'shadow']], ['End to end', ['end_to_end']], ['Cost', ['cost']]];

function stageLink(c, key) {  // the case a score comes from, on the Stage with this config
  const bg = catalog.backgrounds.find(i => i.id === (key.startsWith('light.') ? 'cloud' : 'park'));
  const obj = c.kind === 'live' ? 'live:test' : runName(catalog.objects.find(i => i.id === 'fox-towards'), c.name);
  return `#stage/${encodeURIComponent(runName(bg, c.name))}/${encodeURIComponent(obj)}/${encodeURIComponent(c.name)}`;
}

function cell(c, key, base) {
  const x = c.result.summary[key], d = c === base ? '' : diff(key, x, base.result.summary[key]);
  return `<td class="num${/better/.test(d) ? ' better' : /worse/.test(d) ? ' worse' : ''}"><a href="${stageLink(c, key)}" title="Open this case with ${esc(c.title)} on the Stage">${num(x)}</a>${d ? `<br><span class="small">${d}</span>` : ''}</td>`;
}

export function renderCompare(main) {
  catalog = getCatalog();
  const scored = catalog.configs.filter(c => c.result), base = scored.find(c => c.name === 'default') ?? scored[0];
  const missing = catalog.configs.filter(c => !c.result);
  if (!base) { main.innerHTML = `<div class="empty">${intro('Compare', 'No result files yet: run <code>tools/evaluate.py</code>.')}</div>`; return; }
  const keys = Object.keys(catalog.scores);
  const head = ['Score', ...scored.map(c => `<th scope="col" class="num"><a href="#configs/${esc(c.name)}">${esc(c.title)}</a><br><span class="muted">${kindLabel(c)}</span></th>`)];
  const body = GROUPS.map(([title, prefixes]) => `<tbody><tr class="group"><th scope="rowgroup" colspan="${scored.length + 1}">${title}</th></tr>${
    keys.filter(k => prefixes.includes(k.split('.')[0])).map(k => `<tr><th scope="row"><code>${esc(k)}</code>
      <span class="muted">${catalog.scores[k].better === 'lower' ? 'Lower' : 'Higher'} is better: ${esc(catalog.scores[k].text)}.</span></th>${scored.map(c => cell(c, k, base)).join('')}</tr>`).join('')}</tbody>`).join('')
    + `<tbody><tr class="group"><th scope="rowgroup" colspan="${scored.length + 1}">Real time</th></tr>
      <tr><th scope="row">Verdict <span class="muted">Only a live config whose key and page both fit in one video frame is real time; it holds for the machine named.</span></th>
      ${scored.map(c => `<td>${verdict(c, true)}</td>`).join('')}</tr></tbody>`;
  main.innerHTML = `${intro('Compare', `Every config with a result file on bench ${esc(catalog.bench)}, score by score, against ${esc(base.title)}.`,
  `<p class="small muted">▲ better and ▼ worse follow which way is better for each score; the better cell is also tinted blue, the worse one warm.
  Choose a number to open its case with that config on the Stage.</p>${missing.length ? `<p class="small muted">No results yet: ${missing.map(c => `<a href="#configs/${esc(c.name)}">${esc(c.title)}</a>`).join(', ')}.</p>` : ''}`)}
  ${table('', head, body, 'compare-table')}`;
}
