// The studio client: Library, Process, Configs, Stage and Compare views over data/catalog/catalog.json (tools/build_catalog.py).
// Every number shown comes from the catalogue or is quoted from docs/REPORT.md, prep/README.md or render/README.md.
import './live.js';
import { renderStage } from './stage.js';
import { renderConfigs, renderCompare, stageTimes } from './configs.js';

const main = document.getElementById('main');
const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;
export const esc = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
export const url = path => '../' + path;  // catalogue paths are relative to the repository root
const SHELF = { bg: 'backgrounds', obj: 'objects' };
const NOUN = { bg: 'background', obj: 'object' };

let catalog = null;
export const getCatalog = () => catalog;
// Page names of the chosen versions (a run is <config>.<video>, live sources live:<id>) and the chosen config.
export const selection = { bg: null, obj: null, config: 'default' };
const shown = {};  // the version a card shows, by shelf and item id, until it is chosen

// Every version by shelf and page name: { item, v }. A run a config has not made yet gives { item, v: null }.
export function find(shelf, name) {
  for (const item of catalog?.[SHELF[shelf]] ?? []) {
    for (const v of item.versions) if (v.name === name) return { item, v };
    if (item.video && name?.includes('.') && name.slice(name.indexOf('.') + 1) === item.video) return { item, v: null };
  }
  return null;
}
export const configOf = name => catalog.configs.find(c => c.name === name) ?? catalog.configs[0];
// The versions shown for a config: rendered and older prepared ones, and this config's run of the item's video.
export const visible = (item, config = selection.config) => item.versions.filter(v => !v.config || v.config === config);
export const runName = (item, config = selection.config) => `${config}.${item.video}`;
// The same item as another config processed it: a run follows the config, any other version stays.
export function follow(shelf, name, config) {
  const f = find(shelf, name);
  return f && (f.v?.config || !f.v) ? runName(f.item, config) : name;
}
export const versionLabel = v => v.kind === 'exact' ? 'rendered' : 'from video';
export const sentence = t => t[0].toUpperCase() + t.slice(1);
export const kindLabel = c => c.kind === 'live' ? 'Live' : 'Prepared';
export const gpuTitle = name => `${name.slice(4).replaceAll('_', ' ')} (online, GPU)`;
export const liveTitle = name => name === 'live:camera' ? 'Camera' : name?.startsWith('gpu:') ? gpuTitle(name)
  : catalog.live_sources.find(s => 'live:' + s.id === name)?.title;

// The parts every view is built from: a page intro (title, one sentence, more), a list of facts, a table.
export const intro = (title, text, more = '') => `<div class="intro"><h1>${title}</h1><p class="muted">${text}</p>${more}</div>`;
export const facts = rows => rows.some(Boolean) ? `<dl class="facts">${rows.filter(Boolean).map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('')}</dl>` : '';
export const table = (caption, head, body, cls = '') => `<div class="table-wrap"><table${cls ? ` class="${cls}"` : ''}>${
  caption ? `<caption>${caption}</caption>` : ''}<thead><tr>${head.map(h => h.startsWith('<th') ? h : `<th scope="col">${h}</th>`).join('')}</tr></thead>${body}</table></div>`;

// The command that makes a missing run, with a copy button.
export function runCommand(config, item, bgVideo) {
  const bg = item.video.endsWith('-obj') ? `${bgVideo ?? catalog.cost_case.background} --object ${item.video}` : item.video;
  return `prep/.venv/bin/python prep/run.py --config ${config} --background ${bg}`;
}
export const commandBox = cmd => `<div class="command"><code>${esc(cmd)}</code><button type="button" data-copy="${esc(cmd)}">Copy</button></div>`;
export function missingText(shelf, item, config = selection.config) {
  const c = configOf(config);
  if (shelf === 'obj' && c.kind === 'live') return `<p class="small muted">${esc(c.title)} cuts the object out live on the Stage, from a camera or a video: nothing is prepared ahead.</p>`;
  const bgVideo = find('bg', selection.bg)?.item.video;
  return `<p class="small muted">Not prepared with “${esc(c.title)}” yet. To make it, run from the repository root:</p>${commandBox(runCommand(config, item, bgVideo))}`;
}
addEventListener('click', e => {
  const b = e.target.closest?.('[data-copy]');
  if (!b) return;
  const done = text => { b.textContent = text; setTimeout(() => { b.textContent = 'Copy'; }, 1500); };
  // The clipboard needs a secure page; elsewhere the command is selected, to copy by hand.
  navigator.clipboard?.writeText(b.dataset.copy).then(() => done('Copied'), () => fallback()) ?? fallback();
  function fallback() { getSelection().selectAllChildren(b.previousElementSibling); done('Selected'); }
});

// Header: what is chosen, and the Compose button.
function showPick() {
  const isLive = /^(live|gpu):/.test(selection.obj ?? ''), b = find('bg', selection.bg), o = isLive ? null : find('obj', selection.obj);
  const name = x => `${x.item.title}${x.v && visible(x.item).length > 1 ? ` (${versionLabel(x.v)})` : ''}`;
  const objName = o ? name(o) : isLive ? liveTitle(selection.obj) : null;
  document.getElementById('pick').textContent = (b && objName ? `${name(b)} · ${objName}`
    : b ? `${name(b)} · now choose an object` : objName ? `${objName} · now choose a background` : 'Choose a background and an object')
    + (catalog ? ` · ${configOf(selection.config).title}` : '');
  const compose = document.getElementById('compose');
  const ready = b && objName;
  compose.setAttribute('aria-disabled', ready ? 'false' : 'true');
  compose.href = ready ? `#stage/${selection.bg}/${selection.obj}/${selection.config}` : '#stage';
  compose.title = ready ? '' : 'Choose a background and an object first';
}
export function choose(shelf, name) {
  selection[shelf] = name;
  showPick();
}
// A new config: the chosen background and object follow it (Library and Stage).
export function chooseConfig(name) {
  selection.config = name;
  if (selection.bg) selection.bg = follow('bg', selection.bg, name);
  if (selection.obj && !selection.obj.startsWith('live:')) selection.obj = follow('obj', selection.obj, name);
  showPick();
}
export const configOptions = chosen => catalog.configs.map(c =>
  `<option value="${esc(c.name)}"${c.name === chosen ? ' selected' : ''}>${esc(c.title)} (${kindLabel(c)}${c.untested ? ', untested' : ''})</option>`).join('');

// A picture or video that says which file is missing instead of showing a broken icon.
function missing(el) {
  const box = el.closest('.media, figure, .screen') ?? el.parentElement;
  const file = el.getAttribute('src') ?? el.getAttribute('poster');
  box.insertAdjacentHTML('beforeend', `<p class="overlay missing">Missing ${esc(file.replace('../', ''))}.<br>Run <code>tools/build_catalog.py</code>.</p>`);
  el.remove();
}
addEventListener('error', e => { if (['IMG', 'VIDEO'].includes(e.target.tagName)) missing(e.target); }, true);

// ---- Library ----

function tags(shelf, item, v) {
  const t = [];
  if (shelf === 'bg') {
    if (v.complexity) t.push(`difficulty ${v.complexity.level} of 4`);
    if (v.complexity?.occluders === 'static') t.push('things to walk behind');
    if (v.light.series || v.light.sun_turn_deg) t.push('light changes');
    if (v.kind === 'estimated') t.push(v.camera_copied ? 'camera copied from the render' : `camera: ${v.confidence} confidence`);
  } else {
    t.push(`${v.loop}-frame loop`, v.kind === 'exact' ? 'exact cut-out' : 'cut out by BiRefNet');
  }
  return [...t, ...item.tags].join(' · ');
}

function card(shelf, item) {
  const list = visible(item);
  const chosen = list.find(v => v.name === selection[shelf]);
  const v = chosen ?? list.find(x => x.name === shown[shelf + item.id]) ?? list[0];
  const missing = item.video && !list.some(x => x.config);
  const versions = list.length > 1 ? `<div class="versions" role="group" aria-label="Version of ${esc(item.title)}">${
    list.map(x => `<button type="button" data-version="${esc(x.name)}" aria-pressed="${x === v}">${
      sentence(versionLabel(x))}</button>`).join('')}</div>` : '';
  return `<li class="card${chosen ? ' selected' : ''}" data-shelf="${shelf}" data-item="${esc(item.id)}">
  <div class="media"><video muted loop playsinline preload="none" poster="${url(v.poster)}" src="${url(v.preview)}" aria-hidden="true"></video></div>
  <button type="button" class="title" aria-pressed="${!!chosen}" aria-describedby="d-${shelf}-${esc(item.id)}">${esc(item.title)}</button>
  <p id="d-${shelf}-${esc(item.id)}">${esc(item.description)}</p>
  <p class="small">${esc(tags(shelf, item, v))}</p>
  ${missing ? `<div class="run-missing">${missingText(shelf, item)}</div>` : ''}
  <div class="row"><a href="#process/${shelf}/${esc(v.name)}">How this was made</a>${chosen ? '<span class="badge">Selected</span>' : ''}${versions}</div>
</li>`;
}

const GROUPS = {
  exact: ['Rendered in Blender (exact data)', {
    bg: 'Camera, depth and light are known exactly. Scenes also run through the plain-video preparation have two versions on one card.',
    obj: 'Cut-out, transparency and size are known exactly. Objects also cut out from their video have two versions on one card.' }],
  estimated: ['From a plain video (estimated)', {
    bg: 'Prepared from nothing but a video file: camera, depth and light are estimated from the pictures.',
    obj: 'Cut out from nothing but a video file: the mask and the foot point are estimated, the height is given by hand.' }],
};

function shelfHtml(shelf, heading, lead) {
  const items = catalog[SHELF[shelf]];
  const groups = Object.entries(GROUPS).map(([kind, [title, text]]) => {
    const list = items.filter(i => i.versions[0].kind === kind);  // a card with a rendered version sits with the renders
    return list.length ? `<section class="group"><h3>${title}</h3><p class="small muted">${text[shelf]}</p>
      <ul class="grid">${list.map(i => card(shelf, i)).join('')}</ul></section>` : '';
  }).join('');
  return `<section class="shelf" aria-labelledby="h-${shelf}"><h2 id="h-${shelf}">${heading}</h2><p class="muted">${lead}</p>${groups}</section>`;
}

function renderLibrary() {
  const c = configOf(selection.config);
  main.innerHTML = `${intro('Library', 'Every background and object, and how each was made: choose one of each, then press Compose to walk the object around the scene.',
  `<label class="field">Processed by the config<select id="library-config">${configOptions(c.name)}</select></label>
  <p class="small"><a href="#configs/${esc(c.name)}">What “${esc(c.title)}” does</a></p>`)}
  ${shelfHtml('bg', 'Backgrounds', 'The scene the object walks in.')}
  ${shelfHtml('obj', 'Objects', 'The thing that is put into the scene. Any object works on any background.')}`;
}

main.addEventListener('change', e => {
  if (e.target.id === 'library-config') { chooseConfig(e.target.value); renderLibrary(); document.getElementById('library-config').focus(); }
});
main.addEventListener('click', e => {
  const c = e.target.closest('.card');
  if (!c) return;
  const shelf = c.dataset.shelf, item = catalog[SHELF[shelf]].find(i => i.id === c.dataset.item);
  const versionButton = e.target.closest('[data-version]');
  const isChosen = visible(item).some(v => v.name === selection[shelf]);
  if (versionButton) {  // show that version; a chosen card stays chosen, with the other version
    shown[shelf + item.id] = versionButton.dataset.version;
    if (isChosen) choose(shelf, versionButton.dataset.version);
  } else if (e.target.closest('.title')) {
    choose(shelf, isChosen ? null : visible(item).find(x => x.name === shown[shelf + item.id])?.name ?? visible(item)[0].name);
  } else return;
  const focus = document.activeElement?.dataset.version ?? (document.activeElement?.classList.contains('title') ? 'title' : null);
  c.outerHTML = card(shelf, item);
  const fresh = main.querySelector(`.card[data-shelf="${shelf}"][data-item="${CSS.escape(item.id)}"]`);
  fresh.querySelector(focus === 'title' ? '.title' : `[data-version="${CSS.escape(focus ?? '')}"]`)?.focus();
});

// Previews move on hover or keyboard focus, never by themselves when the system asks for less motion.
function preview(e, play) {
  const video = e.target.closest?.('.card')?.querySelector('video');
  if (!video || reduceMotion) return;
  if (play) video.play().catch(() => {});
  else { video.pause(); video.currentTime = 0; }
}
main.addEventListener('pointerover', e => preview(e, true));
main.addEventListener('pointerout', e => { if (!e.relatedTarget || !e.target.closest('.card')?.contains(e.relatedTarget)) preview(e, false); });
main.addEventListener('focusin', e => preview(e, true));
main.addEventListener('focusout', e => { if (!e.target.closest('.card')?.contains(e.relatedTarget)) preview(e, false); });

// ---- Process ----

const deg = x => `${x.toFixed(1)}°`;
const withTruth = (shown, truth) => truth ? `${shown} <span class="muted">(true ${truth})</span>` : shown;  // an estimate beside the render's value
const picture = (path, alt, cls = '') => `<figure class="${cls}"><img src="${url(path)}" alt="${esc(alt)}"></figure>`;
let stepNo = 0;
// A step as a tile in the grid: its picture, number and name, the measured values, and how it was made behind a disclosure.
// A warning (a failed or guessed step) goes in `note`, which stays visible.
const step = (title, media, text, rows = [], note = '') => `<section class="step">${media}<h3><span class="muted">${++stepNo}</span> ${title}</h3>${facts(rows)}${note}
  <details><summary>How it works</summary>${text}</details></section>`;
const p = text => `<p>${text}</p>`;

function compare(exact, estimated, what, cls = '') {
  return `<div class="compare-wrap ${cls}"><div class="compare" style="--cut: 50%">
    <img src="${url(exact)}" alt="${what}, exact, from the render"><img src="${url(estimated)}" alt="${what}, estimated from the video">
  </div><div class="compare-bar"><span>Exact</span>
    <input type="range" min="0" max="100" value="50" aria-label="${what}: drag towards Exact or Estimated"><span>Estimated</span></div></div>`;
}
main.addEventListener('input', e => {
  if (e.target.closest('.compare-bar')) e.target.closest('.compare-wrap').querySelector('.compare').style.setProperty('--cut', e.target.value + '%');
});

function chart(series, label) {
  const lo = Math.min(1, ...series) - 0.02, hi = Math.max(1, ...series) + 0.02, W = 600, H = 240, L = 44, B = 28;
  const x = i => L + (W - L - 8) * i / (series.length - 1), y = s => 8 + (H - 8 - B) * (hi - s) / (hi - lo);
  const pts = series.map((s, i) => `${x(i).toFixed(1)},${y(s).toFixed(1)}`).join(' ');
  return `<figure><svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(label)}: from ${Math.min(...series).toFixed(2)} to ${Math.max(...series).toFixed(2)} over ${series.length} frames">
    <line x1="${L}" x2="${W - 8}" y1="${y(1)}" y2="${y(1)}" stroke-dasharray="4 4"/>
    <line x1="${L}" x2="${L}" y1="8" y2="${H - B}"/>
    <text x="${L - 6}" y="${y(Math.max(...series)) + 4}" text-anchor="end">${Math.max(...series).toFixed(2)}</text>
    <text x="${L - 6}" y="${y(Math.min(...series)) + 4}" text-anchor="end">${Math.min(...series).toFixed(2)}</text>
    <text x="${L}" y="${H - 8}">frame 0</text><text x="${W - 8}" y="${H - 8}" text-anchor="end">frame ${series.length - 1}</text>
    <polyline points="${pts}"/></svg></figure>`;
}

const LEVEL = {
  1: 'Level 1: empty flat ground and a fixed camera, so nothing can be in front of the object.',
  2: 'Level 2: still things on flat ground and a fixed camera, so the object can pass behind something that does not move.',
};

const LIMITS = {
  'bg-estimated': [
    'The field of view comes from one model and can be far off while the confidence still says “high”, because the confidence judges only the horizon. On the meadow it is 80.7 % too long.',
    'A video does not show absolute size: the camera height is DepthPro’s guess or 1.6 m, so the object’s size has to be set by hand on the stage.',
    'The page assumes a fixed camera and one frozen depth picture; only a busy video gets its moving things frame by frame (Moving things, below).',
    'Hiding behind things compares image rows on flat ground. It fails where the ground is not flat or not visible, for things that do not touch the ground inside the picture (a branch from above gets the depth model’s guess), for things whose ground in front is hidden, and for a moving camera. Things that move hide the object only on the frame-by-frame path, and only where they touch the ground inside the picture.',
    'Depth from one picture makes sparse leaves one solid shape, so the object also disappears where the ground shows between them.',
  ],
  'bg-exact': [
    'This is the best case. Results measured on these clips use the exact camera, depth and light, so they show the compositing, not the estimation.',
    'The object is a flat picture standing on the ground: seen from the side, its outline and its shadow are wrong.',
    'Shadows fall only on flat ground, and nothing casts a shadow onto the object except a dimming at its feet.',
  ],
  'obj-estimated': [
    'Tested only on plain backdrops: a grey wall and a green screen.',
    'The foot point is the lowest row of the mask, 15 to 26 px from the true ground point on the foxes, so the object can float or sink a little.',
    'The whole loop is held as one picture, so an object video is cut to its first 300 frames.',
    'The light it was filmed in is unknown; the page assumes it matches the background’s first frame.',
  ],
  'obj-exact': [
    'The object is a flat picture: it cannot turn, so walking it sideways keeps the outline it was rendered with.',
    'Turning the light changes its shading by a ratio; highlights in the picture stay where they were rendered.',
    'It was lit by its own scene’s sun: on another background its bright side can face the wrong way.',
  ],
};

// The other side of the exact / estimated comparison: the render, or the chosen config's run (an older folder without one).
const twinOf = (item, v) => v.kind === 'estimated' ? item.versions.find(x => x.kind === 'exact')
  : visible(item).find(x => x.kind === 'estimated');

function processBackground(item, v) {
  const twin = twinOf(item, v);
  const est = v.kind === 'estimated', c = v.camera, t = v.camera_true;
  const out = [];
  if (est) out.push(step('Clean plate', picture(v.pictures.plate, 'The clean plate: the empty scene'),
    p('The median of 30 frames spread over the video, pixel by pixel. Anything that moves through the scene is averaged away, leaving it empty.') +
    p('Every estimate below is made on this one picture.')));

  const confidence = v.confidence === 'low'
    ? 'The confidence is low: the horizon estimates disagree, so check the horizon by hand. The camera below is still the method’s own estimate.'
    : 'The confidence is high: the horizon estimates agree. It says nothing about the field of view.';
  const vs = (a, b, f) => withTruth(f(a), t && !v.camera_copied && f(b));
  out.push(step('Camera', picture(v.pictures.horizon, 'The scene with its horizon drawn as a line'),
    (!est ? p('The camera is placed in the scene, so these values are exact. The blue line is the horizon: where flat ground would meet the sky.') + p(LEVEL[v.complexity.level] ?? '')
      : v.camera_copied ? p('For this test the camera was copied from the render, so it is exact and only the light below is estimated. The blue line is the horizon.')
      : p('Apple DepthPro estimates depth and the focal length from the plate. A plane fitted to the ground gives the tilt and the camera’s height; the horizon comes from where the sky meets the ground, or from the depth when that edge is unclear.') +
        p(`The blue line is the estimated horizon${t ? '; the dashed white line is the true one from the render' : ''}.`)) +
    (est && !v.camera_copied ? p(confidence) : ''), [['Field of view', vs(c.fov_deg, t?.fov_deg, deg)],
      ['Horizon', vs(c.horizon_row, t?.horizon_row, r => `row ${Math.round(r)} of ${v.height}`)],
      ['Camera height', vs(c.height_m, t?.height_m, h => `${h.toFixed(2)} m`)],
      est && !v.camera_copied && ['Height from', esc(v.scale_source)],
      est && !v.camera_copied && ['Confidence', v.confidence],
      est && ['Camera movement', v.camera_motion_px ? `up to ${v.camera_motion_px} px; the page assumes none` : 'none measured']],
    (est && !v.camera_copied && v.confidence === 'low' ? '<p class="small alert">Low confidence: check the horizon by hand.</p>' : '') +
    (est && v.warnings.length ? `<p class="small muted">Notes written by the preparation:</p><ul class="notes">${v.warnings.map(w => `<li>${esc(w)}</li>`).join('')}</ul>` : '')));

  const twinDepth = twin?.pictures.depth;
  if (v.pictures.depth) {
    const media = twinDepth ? compare(est ? twinDepth : v.pictures.depth, est ? v.pictures.depth : twinDepth, 'Depth')
      : picture(v.pictures.depth, 'Depth as a grey picture, near is bright');
    const how = !est ? 'Exact depth from the renderer.'
      : v.depth_method === 'agree' ? 'Apple DepthPro and Depth Anything V2 Large, each tied to the flat ground the camera predicts, then averaged.'
      : 'Depth Anything V2 (Metric Outdoor Base), scaled so its ground matches the flat ground the camera predicts. The newer two-model depth was not run on this background.';
    const use = !est ? 'The page uses it to hide the object behind things. To relight the background when you turn the light, the stage uses a depth estimated from the picture, as it would for a plain video.'
      : [v.rows?.rows_ok ? 'The object is hidden by the ground-row picture below, not by this one.'
           : v.occlusion_depth ? `It hides the object behind things${v.occlusion_off ? ', once you switch hiding on (it starts off for this camera)' : ''}.` : 'No depth for hiding was made, so the object is always drawn in front.',
         v.pictures.normals ? 'It also lets the background respond when you turn the light.' : 'No surface data was made from it, so the background does not change when you turn the light.'].join(' ');
    out.push(step('Depth', media, p(`One depth picture for the whole video; near is bright${v.depth_relative ? '' : ', the sky is black'}. ${how}`) + p(use) +
      (twinDepth ? p('Drag the slider to compare the exact depth with the estimate.') : '') +
      (v.depth_relative ? p('Shown on its own scale: no metric scale is stored with it.') : '')));
  } else {
    out.push(step('Depth', `<div class="steady">No depth picture</div>`, est
      ? p('No depth was made for this background, so the object cannot go behind things and the background does not change when you turn the light.')
      : p('Empty, flat ground: the depth is only the ground plane, so nothing can hide the object.')));
  }

  if (v.pictures.rows) out.push(step('Ground rows', picture(v.pictures.rows, 'Each pixel as the picture row where the ground is as far away'),
    p('On flat ground, farther means higher in the picture, so every pixel gets the row at which the ground is as far away as it is: the lawn its own row, a tree trunk the row where it meets the lawn. The object is hidden where such a row lies below its feet in the picture (nearer than they are), so no camera is needed, and correcting the horizon or the field of view changes nothing here.') +
    p(v.rows.rows_ok ? `From DepthPro and Depth Anything V2 Large, each tied to the rows of the ground it finds (${Math.round(100 * v.rows.ground_share)} % of the picture; half of its pixels within ${v.rows.leftover_rows.join(' and ')} rows of the curve). Black: beyond the ground, never in front.`
      : `Not used: ${esc(v.rows.reason)}. The ground is not flat or not found, so hiding falls back to the depth picture above.`),
    [['Used for hiding', v.rows.rows_ok ? 'yes' : 'no']], v.rows.rows_ok ? '' : `<p class="small alert">Not used: ${esc(v.rows.reason)}; hiding uses the depth picture.</p>`));

  if (v.movers) out.push(step('Moving things', v.pictures.movers ? picture(v.pictures.movers, 'The busiest frame, its moving things in red') : '<div class="steady">None</div>',
    v.movers.path === 'frame_diff'
      ? p(`Every frame is compared with the clean plate; what differs, and is not a shadow, is a moving thing. Each one hides the object where it touches the ground below the object’s feet, the same row test as above, frame by frame. Why this path: ${esc(v.movers.reason)}.`)
      : p(`Not looked for frame by frame, so things that move never hide the object and the page loads nothing extra. Why: ${esc(v.movers.reason)}.`)));

  const sh = v.shadow;
  if (sh && v.pictures.shadow) {
    const sun = a => `${Math.round(a[0])}° round, ${Math.round(a[1])}° above the horizon`;
    const rgb = r => r.map(x => x.toFixed(2)).join(' / ');
    const check = { high: 'A second check, the shadow at the foot of a standing thing, points the same way.',
                    low: 'A second check, the shadow at the foot of one standing thing, points another way, so treat the direction with care.' };
    out.push(step('Light direction', picture(v.pictures.shadow, 'The plate with the dark ground outlined and the shadow’s direction as an arrow'),
      p('Ground that is darker than the lit ground beside it, by a similar factor in all three colours, is outlined: the cast shadows, but also dark soil or plants.') +
      (sh.sun_source === 'estimated'
        ? p(`Suns from every direction are tried; for each, the standing things in the depth cast shadows on the ground, and the sun whose shadows best cover the outlined ground wins. The blue arrow is where the object’s shadow will point${sh.true_angles ? ', the dashed white one the true direction from the render' : ''}. ${check[sh.sun_confidence] ?? ''}`)
        : p(`No direction was found (${esc(sh.sun_reason)}), so the object’s shadow starts in a default direction: set it with ; and ' on the stage.`)),
      [['Sun', sh.angles ? withTruth(sun(sh.angles), sh.true_angles && sun(sh.true_angles)) : `not found (${esc(sh.sun_reason)}), a default`],
        sh.angles && ['Confidence', sh.sun_confidence],
        ['Shadow darkness', withTruth(`${rgb(sh.shadow)}${sh.shadow_source === 'estimated' ? '' : ' (default)'}`, sh.true_shadow && rgb(sh.true_shadow))]]));
  }

  if (v.pictures.normals) out.push(step('Surface direction', picture(v.pictures.normals, 'Surface directions as colours'),
    p(`The direction each surface faces, from the slope of the ${est ? 'estimated' : 'exact'} depth, shown as colour. Flat ground faces straight up and is set exactly (light green); black has nothing to light: sky, or farther than 12 m.`) +
    p(est ? 'Used only when you turn the light on the stage.' : 'Shown for comparison; the stage relights from directions estimated from the picture.')));

  const L = v.light;
  const lightText = est
    ? (L.series ? p('The ground’s brightness in each frame divided by the clean plate’s, per colour channel, taking the median over the ground so moving things do not count, then smoothed over 5 frames. The chart shows the mean of the three channels; the dashed line is the first frame.') +
        p('Brightness alone cannot tell sun from sky, so the page assumes the sky stays and the sun changes: a weaker sun gives a fainter shadow.')
      : L.estimated ? p('Every frame stays within 3 % of the first, so the light is treated as steady and nothing changes.') : p('No light estimate was made.'))
    : L.series ? p('Sun strength per frame relative to the first (the dashed line), set in the scene: it drops to a quarter and comes back. The sky stays the same, so shadows get weaker and bluer in the middle.')
    : L.sun_turn_deg ? p(`The sun keeps its strength while it turns ${L.sun_turn_deg}° round, so the shadow swings from pointing right and back to pointing right and towards the camera.`)
    : p('Steady sun for the whole clip.');
  out.push(step('Light over time', L.series ? chart(L.series, est ? 'Ground brightness relative to frame 0' : 'Sun strength relative to frame 0')
    : `<div class="steady">${L.sun_turn_deg ? `Sun turns ${L.sun_turn_deg}°` : 'Steady'}</div>`, lightText));

  out.push(step('Packed for the page', picture(v.pictures.atlas, 'The video as the page stores it, with the frame code'),
    p(`The page plays one video file: the picture on top, a black band below. The ${v.code_bits} squares at the right of the band are the frame number in binary; the page reads them back to check it is showing the frame it thinks it is.`) +
    (!est ? p('The band also holds the rendered object’s tiles, which the page ignores: the object comes from its own sheet of pictures.') : '')));
  return out.join('');
}

function processObject(item, v) {
  const twin = twinOf(item, v);
  const est = v.kind === 'estimated', out = [];
  out.push(step('Cut-out', picture(v.pictures.cutout, 'The object cut out, on a checkerboard'), est
    ? p('BiRefNet, an image segmentation model, separates the object from its backdrop in every frame. It takes about 17 s per frame on this laptop’s processor.')
    : p('Rendered on a transparent background, so there is nothing to cut out.'), [['Loop', `${v.loop} frames`], est && ['Source', esc(v.source)]]));
  out.push(step('Mask', twin ? compare(est ? twin.pictures.mask : v.pictures.mask, est ? v.pictures.mask : twin.pictures.mask, 'Mask')
    : picture(v.pictures.mask, 'The mask: white is object, black is backdrop'),
    p('The transparency alone: white is object, black is backdrop, grey is an edge pixel that is partly both.') +
    (twin ? p('Drag the slider to compare the exact mask with the estimated one.') : '')));
  if (est) out.push(step('Cleaned edge', picture(v.pictures.edge, 'A close-up of the edge, four times larger', 'pixelated'),
    p('A close-up of the top edge, four times larger. Edge pixels mix the object with the old backdrop; a foreground estimate (pymatting) removes the backdrop colour from them, so no fringe of it shows on a new background.')));
  out.push(step('Foot point and size', picture(v.pictures.foot, 'The object with its foot point and height marked'),
    (est ? p('The cross is the foot point: the middle of the lowest mask row, the median over all frames, so it cannot wobble.') +
        p(`The bar is the object’s height, ${v.height_m} m. It is given by hand, because a video does not show real size; it sets ${v.px_per_m} pixels per metre.`)
      : p('The cross is where the object’s ground position falls in the picture; the bar is its height in the scene.')),
    [['Height', `${v.height_m} m${est ? ' (given)' : ''}`], ['Scale', `${v.px_per_m} px per metre`]]));
  out.push(step('Surface direction', v.pictures.normals ? picture(v.pictures.normals, 'Surface directions as colours') : '<div class="steady">None</div>',
    v.normals === 'model' ? p('Depth Anything V2 Small on each cut-out gives a rough shape; its slope gives the direction each point faces. On the block figure these are 29.6° from the engine’s directions on average.') + p('Used when you turn the light on the stage.')
    : v.normals === 'exact' ? p('Exact surface directions from the renderer, used when you turn the light on the stage.')
    : p('No surface directions were made for this object, so turning the light changes its brightness as a whole, not side by side.')));
  return out.join('');
}

function renderProcess(shelf, name) {
  const found = find(shelf, name);
  if (!found?.v) { main.innerHTML = `<div class="empty">${intro('Not in the catalogue', `No ${NOUN[shelf]} named <code>${esc(name)}</code>. <a href="#library">Back to the library</a>`)}</div>`; return; }
  const { item, v } = found, est = v.kind === 'estimated';
  stepNo = 0;
  const list = visible(item).includes(v) ? visible(item) : [...visible(item), v];
  const toggle = list.length > 1 ? `<div class="versions" role="group" aria-label="Version">${list.map(x =>
    `<a class="button" href="#process/${shelf}/${esc(x.name)}"${x === v ? ' aria-current="page"' : ''}>${sentence(versionLabel(x))} (${x.kind === 'exact' ? 'exact' : 'estimated'})</a>`).join('')}</div>` : '';
  const lead = est
    ? (shelf === 'bg' ? 'Prepared from nothing but a video file. Everything the page needs is estimated from the pictures, step by step below.'
      : 'Cut out from a plain video with nothing else known: no mask, no size, no light.')
    : (shelf === 'bg' ? 'Rendered in Blender. The camera, depth and light come from the engine, not from estimation: they are the truth the plain-video version is measured against.'
      : 'Rendered in Blender on its own, so the cut-out, its transparency and its size are exact.');
  const by = v.config ? ` Processed by the config <a href="#configs/${esc(v.config)}">${esc(configOf(v.config).title)}</a>.` : '';
  const original = shelf === 'bg'
    ? (est ? `<code>${esc(v.source)}</code>: ${v.frames} frames at ${v.fps} fps.` : `${v.frames} frames at ${v.fps} fps, ${v.width} × ${v.height} pixels.`)
    : (est ? `<code>${esc(v.source)}</code>. The object is filmed on its own, in front of a plain backdrop.` : `The rendered object on grey, a ${v.loop}-frame loop.`);
  const selected = selection[shelf] === v.name;
  const made = shelf === 'obj' ? [v.pictures.cutout, `The cut-out${est ? ', by BiRefNet' : ', rendered on transparency'}`]
    : v.pictures.depth ? [v.pictures.depth, `The depth, near is bright, ${est ? 'estimated from the video' : 'exact from the renderer'}`]
    : [v.pictures.horizon, 'The camera’s horizon'];
  main.innerHTML = `<a class="back" href="#library">Back to the library</a>
  <div class="head"><div><p class="small muted">${sentence(NOUN[shelf])} · ${est ? 'from a plain video (estimated)' : 'rendered in Blender (exact)'}</p>
    <h1>${esc(item.title)}</h1><p class="lead muted">${lead}${by}</p></div>
    <div class="buttons">${toggle}<button type="button" id="use" aria-pressed="${selected}">${selected ? 'Selected' : `Use this ${NOUN[shelf]}`}</button></div></div>
  <div class="pair even">
    <figure><video src="${url(v.original)}" poster="${url(v.poster)}" controls muted loop playsinline ${reduceMotion ? '' : 'autoplay'}></video>
      <figcaption><b>${est ? 'The original video.' : 'The render.'}</b> ${original}</figcaption></figure>
    <figure><img src="${url(made[0])}" alt="${esc(made[1])}"><figcaption><b>What the steps make.</b> ${made[1]}.</figcaption></figure>
  </div>
  <h2 class="steps-head">Step by step</h2>
  <div class="steps">${shelf === 'bg' ? processBackground(item, v) : processObject(item, v)}</div>
  ${v.stage_times ? stageTimes(v.stage_times, `“${item.title}”`) : ''}
  <section class="section limits"><h2>What can go wrong here</h2><ul>${LIMITS[`${shelf}-${v.kind}`].map(l => `<li>${l}</li>`).join('')}</ul></section>`;
  document.getElementById('use').addEventListener('click', () => {
    if (v.config && v.config !== selection.config) chooseConfig(v.config);
    choose(shelf, v.name); renderProcess(shelf, name); document.getElementById('use').focus(); });
}

// ---- Routing ----

function route() {
  const [view, a, b, c] = (location.hash.slice(1) || 'library').split('/').map(decodeURIComponent);
  const current = ['stage', 'configs', 'compare'].includes(view) ? view : 'library';
  document.querySelectorAll('nav a').forEach(n => n.dataset.view === current ? n.setAttribute('aria-current', 'page') : n.removeAttribute('aria-current'));
  if (!catalog) return;
  if (view === 'process') renderProcess(a, b);
  else if (view === 'configs') renderConfigs(main, a);
  else if (view === 'compare') renderCompare(main);
  else if (view === 'stage') {  // #stage/<background>/<object>/<config>
    if (c && catalog.configs.some(x => x.name === c)) selection.config = c;
    if (a && b) { selection.bg = a; selection.obj = b; }
    showPick();
    renderStage(main, catalog);
  } else renderLibrary();
  if (view === 'configs' && a) return;  // renderConfigs scrolls to the opened card
  scrollTo(0, 0);
  main.focus({ preventScroll: true });
}
addEventListener('hashchange', route);

try {
  const r = await fetch('../data/catalog/catalog.json');
  if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
  catalog = await r.json();
  showPick();
  route();
} catch (e) {
  route();
  main.innerHTML = `<div class="empty">${intro('No catalogue yet', `The studio reads <code>data/catalog/catalog.json</code>, which could not
  be loaded (${esc(e.message)}). From the repository root, build it and reload this page:`, commandBox('.venv/bin/python tools/build_catalog.py'))}</div>`;
}
