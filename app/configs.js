// The Configs and Compare views: every config's methods, cost, real-time verdict and scores (catalog.configs, made by
// tools/build_catalog.py from configs/, data/runs/ and results/). Score explanations come from docs/EVALUATION.md.
import { esc, commandBox, runName, getCatalog } from './app.js';

let catalog = null;
const STAGES = { plate: 'Clean plate', camera: 'Camera', light: 'Light over time', rows: 'Ground rows', shadow: 'Light direction',
  gbuffer: 'Surface data', depth: 'Depth for hiding', matte: 'Cut-out', normals: 'Object surface directions' };
const SLOW = { matte: 'the cut-out', normals: 'the object’s surface directions', 'live chroma key': 'the live key' };
const HEADLINE = [['end_to_end.box', 'Final picture error'], ['depth.order_pct', 'Depth order right', ' %'],
  ['cutout.alpha_edge', 'Cut-out edge error'], ['camera.horizon_px', 'Horizon off by', ' px']];

export const time = s => s >= 3600 ? `${Math.floor(s / 3600)} h ${Math.round(s % 3600 / 60)} min`
  : s >= 60 ? `${Math.floor(s / 60)} min ${Math.round(s % 60)} s` : s >= 1 ? `${s.toFixed(1)} s` : `${Math.round(s * 1000)} ms`;
const memory = mb => mb >= 1024 ? `${(mb / 1024).toFixed(1)} GB` : `${mb} MB`;
const num = x => x === null || x === undefined ? 'not measured' : String(Number(x.toPrecision(3)));
const caseName = c => c?.kind === 'live' ? getCatalog().cost_case.background  // a live config prepares no object
  : `${getCatalog().cost_case.background} with ${getCatalog().cost_case.object}`;
const scoreHelp = key => esc(`${key}: ${catalog.scores[key].text} (${catalog.scores[key].better} is better)`);

// "Real time on <machine>: yes, 31 ms per frame" or "...: no: the cut-out needs 17.8 s per frame; the budget is 33 ms".
export function verdict(c) {
  const rt = c.result?.real_time;
  if (!rt) return c.untested ? 'Real time: not known, this config has never run.' : 'Real time: not measured yet, no result file.';
  const on = `Real time on ${c.result.machine}`, budget = `the budget is ${Math.round(rt.budget_ms)} ms`;
  if (rt.real_time === 'yes') return `${on}: yes, ${rt.page.frame_ms_p95} ms per frame.`;
  const [slow, s] = Object.entries(rt.object_stages).filter(([, x]) => !x.fast_enough)
    .sort((a, b) => b[1].seconds_per_frame - a[1].seconds_per_frame)[0] ?? [];
  const ahead = c.kind === 'prepared' ? ', it is prepared ahead' : '';
  const what = SLOW[slow] ?? slow;
  if (slow) return `${on}: no${ahead}. ${what[0].toUpperCase() + what.slice(1)} needs ${time(s.seconds_per_frame)} per frame; ${budget}.`;
  if (!rt.page.fast_enough) return `${on}: no. The page needs ${rt.page.frame_ms_p95} ms per frame (95th percentile); ${budget}.`;
  return `${on}: ${rt.real_time}.`;
}

// One line for the Stage: what preparing the cost case took, and the verdict.
export function costLine(c) {
  const cost = c.cost ? `Preparing ${caseName(c)} took ${time(c.cost.seconds)}; the slowest stage is the ${(STAGES[c.cost.slowest.stage] ?? c.cost.slowest.stage).toLowerCase()}. `
    : c.untested ? 'Untested: never prepared. ' : '';
  return `${cost}${verdict(c)}`;
}

function methods(c) {
  const rows = c.stages.map(s => `<li><span class="muted">${STAGES[s.stage] ?? s.stage}</span> <code>${esc(s.method)}</code>${
    s.runtime !== 'local' ? ` <span class="small muted">on ${esc(s.runtime)}</span>` : ''}${s.differs ? ' <strong class="changed">changed</strong>' : ''}</li>`);
  if (c.live) rows.push(`<li><span class="muted">Cut-out</span> <code>${esc(c.live.method)}</code> <span class="small muted">live, in the browser</span> <strong class="changed">changed</strong></li>`);
  return `<ul class="methods">${rows.join('')}</ul>`;
}

function stageTable(c) {
  const records = Object.fromEntries((c.cost?.stages ?? []).map(r => [r.stage, r]));
  const cell = x => x === null || x === undefined ? '–' : x;
  const rows = c.stages.map(s => {
    const r = records[s.stage], params = Object.keys(s.params ?? {}).length ? JSON.stringify(s.params) : '–';
    return `<tr><th scope="row">${STAGES[s.stage] ?? s.stage}</th><td><code>${esc(s.method)}</code></td><td><code>${esc(params)}</code></td>
      <td>${r ? time(r.seconds) : `not run${s.runtime !== 'local' ? ` (${esc(s.runtime)})` : ''}`}</td><td>${r?.seconds_per_frame ? time(r.seconds_per_frame) : '–'}</td>
      <td>${r ? memory(r.peak_mb) : '–'}</td><td>${cell(r?.device)}</td></tr>`;
  });
  const key = c.result?.real_time.object_stages['live chroma key']?.seconds_per_frame;
  if (c.live) rows.push(`<tr><th scope="row">Cut-out</th><td><code>${esc(c.live.method)}</code></td><td><code>${esc(JSON.stringify(c.live.params))}</code></td>
    <td colspan="4">on every frame in the browser: ${key ? `${time(key)} per frame` : 'not measured'}</td></tr>`);
  return `<div class="table-wrap"><table class="stages"><caption>Every stage for ${esc(caseName(c))}${c.cost ? ` on ${esc(c.cost.machines.join(' and '))}` : ''}</caption>
    <thead><tr><th scope="col">Stage</th><th scope="col">Method</th><th scope="col">Settings</th><th scope="col">Seconds</th>
    <th scope="col">Per frame</th><th scope="col">Memory</th><th scope="col">Device</th></tr></thead><tbody>${rows.join('')}</tbody></table></div>`;
}

function card(c) {
  const result = c.result;
  const scores = result ? `<dl class="facts scores">${HEADLINE.map(([k, label, unit = '']) =>
    `<dt title="${scoreHelp(k)}">${label}</dt><dd>${num(result.summary[k])}${result.summary[k] === null ? '' : unit}</dd>`).join('')}</dl>
    <p class="small muted">Bench ${esc(result.bench)}, ${esc(result.date)}. <a href="#compare">All scores</a></p>`
    : `<p class="small">${c.untested ? 'Untested: its methods have never run, so there are no scores yet.' : 'No scores yet.'} To score it, with a page server running:</p>
       ${commandBox(`.venv/bin/python tools/evaluate.py --config ${c.name} --port 8000`)}`;
  const bg = catalog.cost_case.background, obj = catalog.cost_case.object;
  const make = !c.runs[bg] || (c.kind === 'prepared' && !c.runs[obj])
    ? `prep/.venv/bin/python prep/run.py --config ${c.name} --background ${bg}${c.kind === 'prepared' ? ` --object ${obj}` : ''}` : null;
  const cost = !make ? `<dl class="facts">
      <dt>Preparation</dt><dd>${time(c.cost.seconds)} for ${esc(caseName(c))}</dd>
      <dt>Slowest stage</dt><dd>${STAGES[c.cost.slowest.stage] ?? c.cost.slowest.stage}, ${time(c.cost.slowest.seconds)}</dd>
      <dt>Peak memory</dt><dd>${memory(c.cost.peak_mb)}</dd>
      <dt>Device</dt><dd>${esc(c.cost.devices.join(', '))} on ${esc(c.cost.machines.join(' and '))}</dd></dl>`
    : `<p class="small">Not prepared for ${esc(caseName(c))} yet. To make it, run from the repository root:</p>${commandBox(make)}`;
  return `<li class="config" id="config-${esc(c.name)}">
  <div class="config-head"><h2>${esc(c.title)}</h2><span class="badge">${c.kind === 'live' ? 'Live' : 'Prepared'}</span>${c.untested ? '<span class="badge quiet">Untested</span>' : ''}</div>
  <p class="muted">${esc(c.description)}</p>
  <h3>Methods</h3>${methods(c)}
  <h3>Scores</h3>${scores}
  <h3>Cost</h3>${cost}
  <p class="verdict">${esc(verdict(c))}</p>
  <details${c.name === opened ? ' open' : ''}><summary>Every stage: method, settings, time, memory</summary>${stageTable(c)}</details>
  <p class="small"><a href="#stage/${esc(runName(catalog.backgrounds.find(i => i.video === bg), c.name))}/${c.kind === 'live' ? 'live:test'
    : esc(runName(catalog.objects.find(i => i.video === obj), c.name))}/${esc(c.name)}">Try it on the Stage</a></p>
</li>`;
}

let opened = null;
export function renderConfigs(main, name) {
  catalog = getCatalog();
  opened = name;
  main.innerHTML = `<div class="intro"><h1>Configs</h1>
  <p class="muted">A config names the method of every step that turns a video into something the page can show. <b>Prepared</b> configs do
  every step ahead of time; <b>Live</b> configs cut the object out on every frame in the browser, from a camera or a video. Each card
  says what the steps cost on the machine that ran them and whether the config keeps up with the video.</p></div>
  <ul class="configs">${catalog.configs.map(card).join('')}</ul>`;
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
  const x = c.result.summary[key], way = catalog.scores[key].better;
  let diff = '';
  if (c.name !== base.name && x !== null && base.result.summary[key] !== null) {
    const d = x - base.result.summary[key];
    diff = Math.abs(d) < 1e-9 ? '<span class="mark">same</span>'
      : `<span class="mark ${(d < 0) === (way === 'lower') ? 'better">▲ better' : 'worse">▼ worse'}</span> <span class="muted">${d > 0 ? '+' : '−'}${num(Math.abs(d))}</span>`;
  }
  return `<td><a href="${stageLink(c, key)}" title="Open this case with ${esc(c.title)} on the Stage">${num(x)}</a>${diff ? `<br>${diff}` : ''}</td>`;
}

export function renderCompare(main) {
  catalog = getCatalog();
  const scored = catalog.configs.filter(c => c.result), base = scored.find(c => c.name === 'default') ?? scored[0];
  const missing = catalog.configs.filter(c => !c.result);
  if (!base) { main.innerHTML = '<div class="empty"><h1>Compare</h1><p>No result files yet: run <code>tools/evaluate.py</code>.</p></div>'; return; }
  const keys = Object.keys(catalog.scores);
  const head = `<tr><th scope="col">Score</th>${scored.map(c => `<th scope="col"><a href="#configs/${esc(c.name)}">${esc(c.title)}</a><br><span class="small muted">${c.kind === 'live' ? 'Live' : 'Prepared'}</span></th>`).join('')}</tr>`;
  const body = GROUPS.map(([title, prefixes]) => `<tbody><tr class="group"><th scope="rowgroup" colspan="${scored.length + 1}">${title}</th></tr>${
    keys.filter(k => prefixes.includes(k.split('.')[0])).map(k => `<tr><th scope="row"><code>${esc(k)}</code>
      <span class="small muted">${catalog.scores[k].better === 'lower' ? 'Lower' : 'Higher'} is better: ${esc(catalog.scores[k].text)}.</span></th>${scored.map(c => cell(c, k, base)).join('')}</tr>`).join('')}</tbody>`).join('')
    + `<tbody><tr class="group"><th scope="rowgroup" colspan="${scored.length + 1}">Real time</th></tr>
      <tr><th scope="row">Verdict <span class="small muted">Only a live config whose key and page both fit in one video frame is real time; it holds for the machine named.</span></th>
      ${scored.map(c => `<td>${esc(verdict(c))}</td>`).join('')}</tr></tbody>`;
  main.innerHTML = `<div class="intro"><h1>Compare</h1>
  <p class="muted">Every config with a result file on bench ${esc(catalog.bench)}, against ${esc(base.title)}. ▲ marks the better side and ▼ the worse,
  using which way is better for each score. Choose a number to open its case with that config on the Stage.</p>
  ${missing.length ? `<p class="small muted">No results yet: ${missing.map(c => `<a href="#configs/${esc(c.name)}">${esc(c.title)}</a>`).join(', ')}.</p>` : ''}</div>
  <div class="table-wrap"><table class="compare-table"><thead>${head}</thead>${body}</table></div>`;
}
