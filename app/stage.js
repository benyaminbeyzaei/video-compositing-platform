// The three composing stages (the browser's shader composes, web/): Ground truth, Prepared and Live object. They are one
// view with different pickers: the existing live page (web/, ?embed=1) in a frame, with labelled controls. The controls
// send the page's own keys into the frame (same origin) and read back the `state` messages the page posts. An object
// streamed from a live method (live/README.md) loads the frame with ?live=gpu:<method>. Live frames is app/frames.js.
import { esc, url, find, selection, choose, configOf, getCatalog, intro, BASE } from './app.js';
import { live as liveStatus } from './live.js';
import { prepFacts, time, rate, stageTitle } from './configs.js';
import { showKey, releaseKeys, flashKey, watchFrame } from './keys.js';

// What each stage offers: which versions of a background and of an object, or (obj: null) a live method as the object.
export const MODES = {
  truth: {
    title: 'Ground truth',
    lead: 'Blender’s own data for a rendered scene: the exact camera, depth, light and cut-out. Nothing here is estimated, so this is what every method is compared with.',
    bg: v => v.kind === 'exact',
    obj: v => v.kind === 'exact',
  },
  prepared: {
    title: 'Prepared',
    lead: 'A config prepared each background and each object once, from a plain video. Pick a background and an object, each with the config that made it; the two configs may differ.',
    bg: v => v.kind === 'estimated',
    obj: v => v.kind === 'estimated',
  },
  object: {
    title: 'Live object',
    lead: 'A method running in the session makes the object picture by picture and streams it; the browser composes it on a background, so moving it stays instant.',
    bg: () => true,
    obj: null,
  },
};
let mode = 'prepared';

let frame = null,
  state = {},
  beforePlain = { shadow: null, mask: null, occlusion: null, light: null }; // beforePlain: the four switches as they were before Plain composite
let loadedKey = null,
  keepPlace = null; // what the frame was loaded with; the place to restore after a reload
// A switch: `want` is the pair last sent to the frame, `onScreen` the pair it shows, `phase` 'loading', 'shown' or 'failed'.
// While the frame reloads (awaitLoad), reports from the page being replaced are ignored until the new one has loaded.
let want = null,
  onScreen = null,
  phase = null,
  switchNo = 0,
  awaitLoad = false,
  loaded = false;
const KEYS = new Set([
  'KeyW',
  'KeyA',
  'KeyS',
  'KeyD',
  'Semicolon',
  'Quote',
  'Digit9',
  'Digit0',
  'KeyL',
  'BracketLeft',
  'BracketRight',
  'Minus',
  'Equal',
  'Comma',
  'Period',
  'Digit7',
  'Digit8',
  'KeyP',
  'KeyR',
]);

function key(type, code, shiftKey = false) {
  const w = frame?.contentWindow;
  if (w?.KeyboardEvent) w.dispatchEvent(new w.KeyboardEvent(type, { code, shiftKey }));
}
const press = code => {
  key('keydown', code);
  key('keyup', code);
};
const held = showKey; // the key's button looks pressed (keys.js)

const isGpu = name => !!name?.startsWith('gpu:'); // a live method (live/README.md), streamed through tools/serve.py
const frameObj = () => (isGpu(selection.obj) ? 'live' : selection.obj);
const frameKey = () => (isGpu(selection.obj) ? selection.obj : 'prepared');
const SHELF = { bg: 'backgrounds', obj: 'objects' };
const opt = (value, label, chosen, disabled = false) =>
  `<option value="${esc(value)}"${value === chosen ? ' selected' : ''}${disabled ? ' disabled' : ''}>${esc(label)}</option>`;
const madeBy = v =>
  v.kind === 'exact' ? 'Blender (ground truth)' : v.config ? configOf(v.config).title : 'An earlier preparation';

// The items of a shelf this stage offers, each with the versions it offers: only what is on the disk (/api/catalog).
// A config named in the catalogue's not_on_stage (app/catalog.config.json) is left out: its card on Configs stays.
const offered = shelf =>
  getCatalog()
    [SHELF[shelf]].map(item => ({
      item,
      versions: item.versions.filter(MODES[mode][shelf]).filter(v => !getCatalog().not_on_stage?.includes(v.config)),
    }))
    .filter(o => o.versions.length);
// The live methods that make an object, and why one cannot be picked now ('' when it can).
const methods = () => (liveStatus.methods ?? []).filter(m => m.kind === 'object_layer');
const blocked = m =>
  liveStatus.state !== 'connected' ? 'no session is connected' : m.state === 'ready' ? '' : m.detail || m.state;
// The same in a word or two, for the list of methods: the full reason (files with their paths) is under the picture and on Connections.
const brief = m =>
  !blocked(m) || liveStatus.state !== 'connected'
    ? blocked(m)
    : { missing: 'files missing', loading: 'loading', failed: 'failed' }[m.state] || m.state;

// A background and an object are always chosen: what was chosen if this stage offers it, else the same item's version
// by the base config, else the first.
function normalize() {
  for (const shelf of ['bg', 'obj']) {
    if (shelf === 'obj' && !MODES[mode].obj) {
      if (!methods().some(m => 'gpu:' + m.name === selection.obj))
        selection.obj = methods().length ? 'gpu:' + methods()[0].name : null;
      continue;
    }
    const list = offered(shelf);
    if (!list.length) {
      selection[shelf] = null;
      continue;
    }
    if (list.some(o => o.versions.some(v => v.name === selection[shelf]))) continue;
    const same = list.find(o => o.item === find(shelf, selection[shelf])?.item) ?? list[0];
    selection[shelf] = (same.versions.find(v => v.config === BASE) ?? same.versions[0]).name;
  }
  choose('bg', selection.bg);
}
// The two lists of a shelf: the item, and (when it has several versions here) the config that made it.
function pickers(shelf) {
  const list = offered(shelf),
    mine = list.find(o => o.versions.some(v => v.name === selection[shelf]));
  document.getElementById(`pick-${shelf}`).innerHTML = list
    .map(o => opt(o.item.id, o.item.title, mine?.item.id))
    .join('');
  const by = document.getElementById(`by-${shelf}`);
  by.innerHTML = (mine?.versions ?? []).map(v => opt(v.name, madeBy(v), selection[shelf])).join('');
  by.closest('label').hidden = mode === 'truth';
}
function methodPicker() {
  document.getElementById('pick-method').innerHTML =
    methods()
      .map(m => opt('gpu:' + m.name, m.title + (brief(m) ? ` (${brief(m)})` : ''), selection.obj))
      .join('') || '<option disabled selected>No live method</option>';
}
const writeHash = () => history.replaceState(null, '', `#${mode}/${selection.bg}/${selection.obj}`);
const SWITCHES = [
  // [id, label, hint, hint when the switch cannot act on this pair]; Light shows the first three, Show the rest
  ['shadow', 'Shadow', '', ''],
  [
    'light',
    'Light changes from the video',
    'Off: the first frame’s light throughout.',
    'The light in this clip is steady.',
  ],
  ['bgrelight', 'Background follows your light', 'Seen once you turn the light.', ''],
  ['occlusion', 'Hide behind things', 'From the depth picture.', 'This background has no depth for hiding.'],
  ['plain', 'Plain composite', 'The baseline: a hard-edged cut-out, nothing else.', ''],
];
const switches = list =>
  list
    .map(
      ([id, label, hint]) =>
        `<label class="switch"><input type="checkbox" data-switch="${id}"> ${label}<span>${hint}</span></label>`,
    )
    .join('');
const PLAIN = { shadow: '0', mask: 'hard', occlusion: '0', light: 'off' };
const SETUP = [
  // [label, key down, label down, key up, label up]
  ['Horizon', 'BracketLeft', 'Up', 'BracketRight', 'Down'],
  ['Object size', 'Minus', 'Smaller', 'Equal', 'Larger'],
  ['Field of view', 'Comma', 'Wider', 'Period', 'Narrower'],
  ['Shadow', 'Digit7', 'Darker', 'Digit8', 'Lighter'],
];

function referenceFor(bgName, objName) {
  const b = find('bg', bgName);
  return b?.v?.reference && b.item.reference_object === objName ? b.v.reference : null;
}

export function renderStage(main, stage) {
  mode = stage;
  const live = !MODES[mode].obj;
  normalize();
  writeHash();
  state = {};
  loadedKey = null;
  want = onScreen = phase = null;
  awaitLoad = loaded = false;
  main.innerHTML = `${intro(MODES[mode].title, MODES[mode].lead)}
  <div class="stage"><div>
  <div class="pickers">
    <label class="field">Background<select id="pick-bg"></select></label>
    <label class="field">Background made by<select id="by-bg"></select></label>
    ${
      live
        ? '<label class="field">Object made live by<select id="pick-method"></select></label>'
        : '<label class="field">Object<select id="pick-obj"></select></label><label class="field">Object made by<select id="by-obj"></select></label>'
    }
  </div>
  <p class="onscreen" id="onscreen" role="status"></p>
  <div class="screens" id="screens">
    <figure class="screen"><iframe id="frame" title="The object on the background, live"></iframe>
      <div class="overlay" id="notice" role="status" hidden></div></figure>
    <figure class="screen" id="ref" hidden><video muted loop playsinline aria-label="Reference render"></video>
      <figcaption>Reference: Blender’s render, on its own walk</figcaption></figure>
  </div>
  <div class="status" aria-live="polite"><p class="alert" id="error" hidden></p><p class="pos" id="pos">Loading the scene…</p><p class="small" id="gpu-stats" hidden></p><p class="small" id="gpu-steps" hidden></p><p class="muted" id="estimated"></p></div>
  <div class="small cost" id="cost"></div>
</div>
<div class="panel">
  <fieldset><legend>Move the object</legend>
    <div class="pad">
      <button type="button" class="up" data-hold="KeyW" aria-label="Away (W)" aria-keyshortcuts="W">W</button>
      <button type="button" class="left" data-hold="KeyA" aria-label="Left (A)" aria-keyshortcuts="A">A</button>
      <button type="button" class="down" data-hold="KeyS" aria-label="Closer (S)" aria-keyshortcuts="S">S</button>
      <button type="button" class="right" data-hold="KeyD" aria-label="Right (D)" aria-keyshortcuts="D">D</button>
    </div>
  </fieldset>
  <fieldset><legend>Light</legend>
    <div class="light">
      <button type="button" data-press="Semicolon">Turn left (;)</button><button type="button" data-press="Quote">Turn right (')</button>
      <button type="button" data-press="Digit9">Lower (9)</button><button type="button" data-press="Digit0">Higher (0)</button>
    </div>
    <p><span id="turn">The scene’s own light.</span> <button type="button" data-press="KeyL">Reset (L)</button></p>
    ${switches(SWITCHES.slice(0, 3))}
  </fieldset>
  <fieldset><legend>What is drawn</legend>
    ${switches(SWITCHES.slice(3))}
    <label class="switch"><input type="checkbox" id="reference"> Reference beside it<span id="ref-hint"></span></label>
  </fieldset>
  <details><summary>Set-up</summary>
    <p class="small muted">Correct what estimation gets wrong, mostly for backgrounds from a plain video: horizon first, then size and field of view. The shadow’s direction follows the Light buttons.</p>
    <div class="setup">${SETUP.map(
      ([label, down, dl, up, ul]) => `<span>${label}</span><output id="v-${down}">–</output>
      <button type="button" data-press="${down}">${dl}</button><button type="button" data-press="${up}">${ul}</button>`,
    ).join('')}</div>
    <div class="buttons"><button type="button" id="save" data-key="KeyP">Save (P)</button>
      <button type="button" data-press="KeyR">Back to the estimates (R)</button></div>
    <div class="saved" id="saved" hidden><p class="small muted">Saved in this browser. To keep it in the project, paste this into
      <code>.venv/bin/python tools/save_setup.py <span id="save-bg"></span></code>:</p><textarea readonly aria-label="Saved set-up"></textarea></div>
  </details>
</div></div>
<section class="prep-times" id="prep-times" hidden></section>`;
  frame = document.getElementById('frame');
  frame.addEventListener('load', () => {
    loaded = true;
    watchFrame(frame, code => KEYS.has(code));
  });
  apply();

  for (const shelf of live ? ['bg'] : ['bg', 'obj']) {
    // a new item: its version by the config chosen before, else its first
    main.querySelector(`#pick-${shelf}`).addEventListener('change', e => {
      const o = offered(shelf).find(x => x.item.id === e.target.value),
        before = find(shelf, selection[shelf])?.v?.config;
      choose(shelf, (o.versions.find(v => v.config === before) ?? o.versions[0]).name);
      apply();
    });
    main.querySelector(`#by-${shelf}`).addEventListener('change', e => {
      choose(shelf, e.target.value);
      apply();
    });
  }
  main.querySelector('#pick-method')?.addEventListener('change', e => {
    choose('obj', e.target.value);
    apply();
  });
  main.querySelectorAll('[data-press]').forEach(b =>
    b.addEventListener('click', e => {
      press(b.dataset.press);
      if (e.detail === 0) flashKey(b.dataset.press); // Enter or Space on the button: the pointer shows by itself (:active)
    }),
  );
  main.querySelectorAll('[data-hold]').forEach(b => {
    // held: keydown until the pointer lets go; a keyboard click moves a short step
    const up = () => {
      key('keyup', b.dataset.hold);
      held(b.dataset.hold, false);
    };
    b.addEventListener('pointerdown', e => {
      b.setPointerCapture(e.pointerId);
      key('keydown', b.dataset.hold);
      held(b.dataset.hold, true);
    });
    for (const ev of ['pointerup', 'pointercancel', 'lostpointercapture']) b.addEventListener(ev, up);
    b.addEventListener('click', e => {
      if (e.detail === 0) {
        key('keydown', b.dataset.hold);
        held(b.dataset.hold, true);
        setTimeout(up, 250);
      }
    });
  });
  main.querySelector('.panel').addEventListener('change', e => {
    const id = e.target.dataset.switch,
      on = e.target.checked;
    if (!id) return;
    if (id === 'plain' && on)
      beforePlain = Object.fromEntries(Object.keys(PLAIN).map(k => [k, state.switches?.[k] ?? null]));
    const values =
      id === 'plain'
        ? on
          ? PLAIN
          : beforePlain
        : {
            shadow: { shadow: on ? null : '0' },
            occlusion: { occlusion: on ? '1' : '0' },
            light: { light: on ? null : 'off' },
            bgrelight: { bgrelight: on ? null : '0' },
          }[id];
    frame.contentWindow.setSwitch?.(values);
  });
  main.querySelector('#reference').addEventListener('change', showReference);
  main.querySelector('#save').addEventListener('click', () => {
    press('KeyP');
    const box = document.getElementById('saved');
    box.querySelector('textarea').value = frame.contentDocument.querySelector('#save textarea')?.value ?? '';
    document.getElementById('save-bg').textContent = selection.bg;
    box.hidden = false;
  });
}

// Under the picture, for a chosen background or object that a config's run prepared: the three facts of its preparation
// (configs.js) and a link to the config. Nothing for a version without a run record (a render, an earlier preparation).
function costLine(shelf) {
  const v = find(shelf, selection[shelf])?.v,
    f = prepFacts(v);
  return f
    ? `<p><b>${shelf === 'bg' ? 'Background' : 'Object'}</b> · ${f.map(([k, t]) => `${k}: ${t}`).join(' · ')}. <a href="#configs/${esc(v.config)}">Details</a></p>`
    : '';
}

// At the bottom of the Prepared stage, for the chosen background and the chosen object separately: every step of the
// preparation with its method, the machine it ran on, its time, and for a step that works picture by picture its time
// per picture and how many pictures a second that is; then the whole preparation as pictures a second beside the rate
// a live stream would need (the background's frame rate). From the version's stage_times (tools/build_catalog.py); '' for
// a version without them (a render, an earlier preparation).
const PREP_NOTE = `<p class="small muted">Times are each step’s own compute as it was measured when the video was prepared, loading
  its models included and waiting in the cluster’s queue left out. “Pictures a second” is the video’s pictures over that time: the rate
  the step would reach on a live stream if it ran as it did here, on the machine named. Steps marked “once” look at the whole video
  or at one picture of it and are not repeated for every picture.</p>`;
function prepTable(shelf) {
  const v = find(shelf, selection[shelf])?.v,
    steps = v?.stage_times,
    n = v?.frames ?? v?.loop,
    need = find('bg', selection.bg)?.v?.fps;
  if (!steps?.length || !n) return '';
  const methods = Object.fromEntries((configOf(v.config)?.stages ?? []).map(s => [s.stage, s.method]));
  const where = r => {
    const parts = r.machine.split(', ');
    return r.device === 'cpu' ? `${parts[0]} (CPU)` : `${parts.at(-1)} (GPU)`;
  };
  const total = steps.reduce((a, r) => a + r.seconds, 0),
    speed = n / total;
  const rows = steps.map(
    r => `<tr><th scope="row">${esc(stageTitle(r.stage))}</th><td><code>${esc(methods[r.stage] ?? '–')}</code></td><td>${esc(where(r))}</td>
      <td class="num">${time(r.seconds)}</td><td class="num">${r.seconds_per_frame ? time(r.seconds_per_frame) : 'once'}</td>
      <td class="num">${r.seconds_per_frame ? rate(1 / r.seconds_per_frame) : '–'}</td></tr>`,
  );
  const item = find(shelf, selection[shelf]).item;
  return `<div class="table-wrap"><table>
    <caption><b>${shelf === 'bg' ? 'Background' : 'Object'}</b>: “${esc(item.title)}”, ${n} pictures, prepared by <a href="#configs/${esc(v.config)}">${esc(v.config)}</a></caption>
    <thead><tr><th scope="col">Step</th><th scope="col">Method</th><th scope="col">Ran on</th><th scope="col" class="num">Time</th>
      <th scope="col" class="num">Per picture</th><th scope="col" class="num">Pictures a second</th></tr></thead>
    <tbody>${rows.join('')}</tbody>
    <tfoot><tr><th scope="row">All steps</th><td></td><td></td><td class="num">${time(total)}</td><td class="num">${time(total / n)}</td>
      <td class="num">${rate(speed)}</td></tr></tfoot></table></div>
    <p class="small">${n} pictures in ${time(total)}: <b>${rate(speed)} pictures a second</b>${
      need
        ? `. A live stream needs ${rate(need)}, so this preparation is <b>${rate(need / speed)} times too slow</b> to run live as it is`
        : ''
    }.</p>`;
}

// After any pick: the lists and the cost line follow; the frame switches in place, or reloads (keeping the object's place)
// when a live source comes or goes; a stage that cannot show anything says why instead.
function apply() {
  normalize();
  writeHash();
  document.getElementById('saved').hidden = true;
  pickers('bg');
  if (MODES[mode].obj) pickers('obj');
  else methodPicker();
  document.getElementById('cost').innerHTML = ['bg', 'obj'].map(costLine).join('');
  const times = mode === 'prepared' ? ['bg', 'obj'].map(prepTable).join('') : '';
  document.getElementById('prep-times').hidden = !times;
  document.getElementById('prep-times').innerHTML =
    times && `<h2>What preparing these two videos took</h2>${times}${PREP_NOTE}`;
  showReference();
  const notice = document.getElementById('notice'),
    m = methods().find(x => 'gpu:' + x.name === selection.obj);
  const why = !selection.bg
    ? `Nothing to show here yet: no ${mode === 'truth' ? 'rendered scene' : 'prepared background'} is on this machine. <code>tools/setup.py</code> fetches the starter set.`
    : MODES[mode].obj && !selection.obj
      ? 'No object for this stage is on this machine yet.'
      : !MODES[mode].obj && (!m || blocked(m))
        ? `This stage needs a running session${m && liveStatus.state === 'connected' ? `, and “${esc(m.title)}” cannot run in it: ${esc(blocked(m))}` : ''}. <a href="#connections">Open Connections</a>`
        : '';
  notice.hidden = !why;
  notice.innerHTML = why ? `<p>${why}</p>` : '';
  const n = ++switchNo;
  want = phase = null;
  showOnScreen();
  if (why) {
    if (loadedKey) {
      frame.src = 'about:blank';
      loadedKey = null;
    } // a stream that cannot run is closed
    return;
  }
  want = { bg: selection.bg, obj: frameObj() };
  phase = 'loading';
  showOnScreen();
  if (frameKey() === loadedKey) {
    if (awaitLoad) return; // the new page takes `want` once it has loaded (update)
    const w = frame.contentWindow;
    return w.switchTo(want.obj, want.bg).then(() => {
      if (n === switchNo) settle({ bg: w.bg?.name, obj: w.obj?.name });
    });
  }
  if (state.x !== undefined) keepPlace = { x: state.x, z: state.z };
  state = {};
  loadedKey = frameKey();
  awaitLoad = true;
  loaded = false;
  const live = isGpu(selection.obj)
    ? `&live=${encodeURIComponent(selection.obj)}`
    : `&obj=${encodeURIComponent(selection.obj)}`;
  frame.src = `../web/?embed=1&normals=model&bg=${encodeURIComponent(selection.bg)}${live}`;
}

function settle(pair) {
  // the frame finished the switch: it shows `pair` (null: nothing)
  onScreen = pair;
  phase = pair?.bg === want.bg && pair?.obj === want.obj ? 'shown' : 'failed';
  showOnScreen();
}

function describe(shelf, name) {
  // a clip in plain words, with the config that made it
  if (name === 'live')
    return `the object made live by “${methods().find(m => 'gpu:' + m.name === selection.obj)?.title ?? selection.obj}”`;
  const f = find(shelf, name);
  return f?.v ? `${f.item.title} (${madeBy(f.v)})` : name;
}
const pairText = p => `${describe('obj', p.obj)} on ${describe('bg', p.bg)}`;

function showOnScreen() {
  // the line above the picture: what is loading, on screen, or could not be shown
  const line = document.getElementById('onscreen');
  line.hidden = !phase;
  line.classList.toggle('alert', phase === 'failed');
  line.textContent =
    phase === 'loading'
      ? `Loading ${pairText(want)}…`
      : phase === 'shown'
        ? `On screen: ${pairText(onScreen)}.`
        : phase === 'failed'
          ? `Could not show ${pairText(want)}. ${onScreen ? `Still on screen: ${pairText(onScreen)}.` : 'Nothing is on screen.'}`
          : '';
}

function showReference() {
  const box = document.getElementById('reference'),
    ref = referenceFor(selection.bg, selection.obj);
  box.disabled = !ref;
  if (!ref) box.checked = false;
  document.getElementById('ref-hint').textContent = ref
    ? 'Blender’s render, on its own walk.'
    : 'Only for a rendered scene with its own object.';
  const on = box.checked && ref,
    fig = document.getElementById('ref'),
    video = fig.querySelector('video');
  fig.hidden = !on;
  document.getElementById('screens').classList.toggle('two', !!on);
  if (!video) return; // the reference file is missing: its note says which
  if (on && video.getAttribute('src') !== url(ref)) video.src = url(ref);
  if (on) video.play().catch(() => {});
  else video.pause();
}

function estimatedText(s) {
  const b = find('bg', s.bg)?.v,
    o = s.obj === 'live' ? { kind: 'live' } : find('obj', s.obj)?.v;
  if (!b || !o) return '';
  const parts = [];
  if (b.kind === 'estimated') {
    if (!b.camera_copied) parts.push(`the camera (${b.confidence} confidence)`);
    if (s.occlusion) parts.push('the depth');
    if (s.light === 'estimated') parts.push('the light over time');
  }
  if (s.gbuffer === 'estimated' && (s.turn?.[0] || s.turn?.[1]))
    parts.push('the surface data that relights the background');
  if (s.setup?.sun_from === 'estimated')
    parts.push(`the shadow, from the scene’s own shadows (${s.setup.sun_confidence} confidence)`);
  else if (s.setup?.sun_from === 'not visible')
    parts.push('the sun’s direction: not visible in this scene, a default until you turn the light');
  else if (s.setup?.sun_default) parts.push('the sun’s direction (a default until you turn the light)');
  if (s.setup?.shadow_default) parts.push('the shadow’s darkness (a default)');
  if (o.kind === 'estimated') parts.push('the object’s cut-out and foot point');
  if (o.kind === 'live') parts.push('the object’s foot point, found live in the pictures from the GPU');
  return parts.length
    ? `Estimated in this pair: ${parts.join(', ')}.`
    : 'Nothing estimated: camera, depth, light and cut-out all come from the render.';
}

const ms = v => (v === null || v === undefined ? '–' : `${Math.round(v)} ms`);

// The GPU program's time per picture, part by part (the method's own parts, such as model_ms, then the rest of its step,
// then the JPEG), and whether it keeps up with the frame rate. Means over the last 60 pictures, so the parts add up.
function stepsText(st) {
  const ms = v => `${v.toFixed(1)} ms`; // tenths, so the parts visibly add up to the step
  const t = st.timings,
    own = Object.keys(t).filter(k => !['step_ms', 'encode_ms'].includes(k));
  const parts = own.map(k => `${k.replace(/_ms$/, '')} ${ms(t[k])}`),
    rest = t.step_ms - own.reduce((a, k) => a + t[k], 0);
  const frame = 1000 / st.fps_target,
    held = st.fps !== null && st.fps >= 0.95 * st.fps_target;
  return (
    `On the GPU node per picture: ${[...parts, `other ${ms(rest)}`].join(' + ')} = step ${ms(t.step_ms)}, then JPEG ${ms(t.encode_ms)} · ` +
    `${held ? `holds ${st.fps_target} pictures/s` : `does not hold ${st.fps_target} pictures/s: ${ms(t.step_ms + t.encode_ms)} per picture, a frame lasts ${ms(frame)}`}` +
    ` · ${st.dropped} of the last ${st.dropped + st.received} frames dropped${st.open_ms != null ? ` · opened in ${(st.open_ms / 1000).toFixed(1)} s` : ''}`
  );
}

function update(s) {
  if (awaitLoad && !loaded) return; // the page being replaced
  state = { ...state, ...s };
  if (awaitLoad && (s.x !== undefined || s.error)) {
    // the first word from the reloaded page
    awaitLoad = false;
    if (want && !s.error && (s.bg !== want.bg || s.obj !== want.obj))
      apply(); // picked again while it loaded
    else if (want) settle(s.x !== undefined ? { bg: s.bg, obj: s.obj } : null);
    if (s.x === undefined) loadedKey = null; // the page never started: the next pick reloads it
  }
  const pos = document.getElementById('pos'),
    error = document.getElementById('error');
  if (!pos) return;
  error.hidden = !state.error;
  error.textContent = state.error ? `The page reports: ${state.error}` : '';
  if (state.x === undefined || !find('bg', state.bg)?.v || !(state.obj === 'live' || find('obj', state.obj)?.v)) return;
  if (keepPlace && state.bg === selection.bg) {
    // after a reload: back to where the object stood
    Object.assign(frame.contentWindow.state, keepPlace);
    keepPlace = null;
  }
  pos.textContent =
    `Position: ${state.x.toFixed(2)} m ${state.x < 0 ? 'left' : 'right'}, ${state.z.toFixed(2)} m away · ` +
    `frame ${state.frame ?? '–'}${state.fps ? ` · ${Math.round(state.fps)} fps` : ''}`;
  document.getElementById('estimated').textContent = estimatedText(state);
  const st = isGpu(selection.obj) ? state.live?.stats : null,
    gs = document.getElementById('gpu-stats');
  gs.hidden = !st;
  if (st)
    gs.textContent =
      `From the GPU: ${st.fps === null ? '–' : st.fps.toFixed(1)} pictures/s received (of ${st.fps_target}) · ` +
      `GPU ${ms(st.gpu_ms)} per picture · round trip ${ms(st.rtt_ms)} · key to picture ${ms(st.delay_ms)} · ${st.bytes ? Math.round(st.bytes / 1000) + ' kB' : '–'} per picture`;
  const steps = document.getElementById('gpu-steps');
  steps.hidden = !st?.timings?.step_ms;
  if (!steps.hidden) steps.textContent = stepsText(st);
  const [compass, height] = state.turn ?? [0, 0];
  document.getElementById('turn').textContent =
    compass || height
      ? `Turned ${Math.abs(compass)}° ${compass < 0 ? 'left' : 'right'}, ${height >= 0 ? '+' : ''}${height}° in height.`
      : 'The scene’s own light.';
  const sw = state.switches ?? {},
    plain = Object.entries(PLAIN).every(([k, v]) => sw[k] === v);
  const set = (id, checked, disabled = false) => {
    const box = Object.assign(document.querySelector(`[data-switch="${id}"]`), { checked, disabled });
    const [, , hint, off] = SWITCHES.find(x => x[0] === id);
    box.parentElement.querySelector('span').textContent = disabled
      ? off
      : id === 'occlusion' && state.occlusion_test === 'rows'
        ? 'From the estimated depth, compared by ground row.'
        : hint;
  };
  set('shadow', sw.shadow !== '0');
  set('occlusion', state.occlusion, !state.depth_available);
  set('light', sw.light !== 'off', state.light === 'steady' && sw.light !== 'off');
  set('bgrelight', sw.bgrelight !== '0');
  set('plain', plain);
  const su = state.setup,
    width = find('bg', state.bg)?.v.width;
  if (su) {
    document.getElementById('v-BracketLeft').textContent = `row ${Math.round(su.horizon_row)}`;
    document.getElementById('v-Minus').textContent = `${su.object_height.toFixed(2)} m`;
    document.getElementById('v-Comma').textContent =
      `${((2 * Math.atan(width / 2 / su.f) * 180) / Math.PI).toFixed(1)}°`;
    document.getElementById('v-Digit7').textContent = (su.shadow.reduce((a, b) => a + b, 0) / 3).toFixed(2);
  }
}

// The session came or went, or a method finished loading: the Live object stage follows.
let lastGpu = null;
addEventListener('livestatus', () => {
  if (!document.getElementById('pick-method')) return;
  const key = `${liveStatus.state}|${methods().map(m => m.name + m.state)}`;
  if (key !== lastGpu) {
    lastGpu = key;
    apply();
  }
});

// A key held while the window loses focus never sends its keyup here; the page clears held keys on blur.
addEventListener('blur', () => {
  frame?.contentWindow?.dispatchEvent(new Event('blur'));
  releaseKeys();
});
addEventListener('message', e => {
  if (frame && e.source === frame.contentWindow && e.data?.type === 'state') update(e.data);
});

// The page's keys work anywhere on the Stage view, not only with the frame focused.
for (const type of ['keydown', 'keyup'])
  addEventListener(type, e => {
    if (!frame?.isConnected || !KEYS.has(e.code) || e.ctrlKey || e.metaKey || e.altKey) return;
    if (type === 'keydown' && e.target.closest?.('select, textarea')) return;
    e.preventDefault();
    held(e.code, type === 'keydown');
    if (e.code === 'KeyP') return type === 'keydown' && !e.repeat && document.getElementById('save').click();
    key(type, e.code, e.shiftKey);
  });
