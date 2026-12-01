// The Stage: the existing live page (web/, ?embed=1) in a frame, with labelled controls. The controls send the page's
// own keys into the frame (same origin) and read back the `state` messages the page posts. An object streamed from a GPU
// method (live/README.md) loads the frame with ?live=gpu:<method>. The ICF compositor sends finished frames to the same
// Stage screen and receives its movement controls through the private relay.
import { esc, url, find, selection, choose, chooseConfig, configOf, configOptions, visible, runName, versionLabel, missingText,
  getCatalog, gpuTitle, intro, commandBox, ICF_CONFIG } from './app.js';
import { live as liveStatus, START, setCompositorStatus } from './live.js';
import { verdict } from './configs.js';
import { createCompositorClient } from '../web/compositor/client.js';

let frame = null, state = {}, beforePlain = { shadow: null, mask: null, occlusion: null, light: null };  // beforePlain: the four switches as they were before Plain composite
let compositor = null;
let loadedKey = null, keepPlace = null;  // what the frame was loaded with; the place to restore after a reload
// A switch: `want` is the pair last sent to the frame, `onScreen` the pair it shows, `phase` 'loading', 'shown' or 'failed'.
// While the frame reloads (awaitLoad), reports from the page being replaced are ignored until the new one has loaded.
let want = null, onScreen = null, phase = null, switchNo = 0, awaitLoad = false, loaded = false;
const KEYS = new Set(['KeyW', 'KeyA', 'KeyS', 'KeyD', 'Semicolon', 'Quote', 'Digit9', 'Digit0', 'KeyL',
  'BracketLeft', 'BracketRight', 'Minus', 'Equal', 'Comma', 'Period', 'Digit7', 'Digit8', 'KeyP', 'KeyR']);
const MOVEMENT = new Set(['KeyW', 'KeyA', 'KeyS', 'KeyD', 'ArrowUp', 'ArrowLeft', 'ArrowDown', 'ArrowRight']);
const RESIZE = new Map([['-', -1], ['−', -1], ['Plus', 1], ['+', 1], ['=', 1],
  ['Minus', -1], ['Equal', 1], ['NumpadSubtract', -1], ['NumpadAdd', 1]]);

function key(type, code, shiftKey = false, source = code) {
  if (compositor) {
    compositor.setKey(source, code, type === 'keydown');
    return;
  }
  const w = frame?.contentWindow;
  if (w?.KeyboardEvent) w.dispatchEvent(new w.KeyboardEvent(type, { code, shiftKey }));
}
const press = code => { key('keydown', code); key('keyup', code); };
const held = (code, on) => document.querySelector(`.pad [data-hold="${code}"]`)?.classList.toggle('held', on);  // the key looks pressed

const isGpu = name => !!name?.startsWith('gpu:');  // a live method on a GPU (live/README.md), streamed through tools/serve.py
const frameObj = () => isGpu(selection.obj) ? 'live' : selection.obj;
const frameKey = () => isGpu(selection.obj) ? selection.obj : 'prepared';

// Options for a config: rendered and older versions, and the config's run of each video (or a note that it is missing).
function options(shelf, chosen) {
  const catalog = getCatalog();
  const opt = (value, label) => `<option value="${esc(value)}"${value === chosen ? ' selected' : ''}>${esc(label)}</option>`;
  const html = catalog[shelf === 'bg' ? 'backgrounds' : 'objects'].flatMap(item => {
    const list = visible(item), several = list.length > 1 || item.video;
    const rows = list.map(v => opt(v.name, `${item.title}${several ? ` (${versionLabel(v)})` : ''}`));
    if (item.video && !list.some(v => v.config)) rows.push(opt(runName(item), `${item.title} (from video, not prepared yet)`));
    return rows;
  }).join('');
  if (shelf === 'bg') return html;
  return html + gpuGroup(chosen);
}
// The GPU methods, enabled only while a session is connected (app/live.js).
function gpuGroup(chosen) {
  const on = liveStatus.state === 'connected', methods = liveStatus.methods ?? [];
  const rows = methods.map(m => `<option value="gpu:${esc(m.name)}"${on ? '' : ' disabled'}${'gpu:' + m.name === chosen ? ' selected' : ''}>${
    esc(gpuTitle('gpu:' + m.name))}${m.kind === 'frame' ? ', whole frames' : ''}</option>`).join('');
  return `<optgroup label="Online (GPU)${on ? '' : ': no session connected'}">${rows || '<option disabled>No GPU session</option>'}</optgroup>`;
}

// A background and an object are always chosen: the first of each until something else is picked.
function normalize() {
  const catalog = getCatalog();
  selection.bg ??= catalog.backgrounds[0].versions[0].name;
  if (!isGpu(selection.obj) && !find('obj', selection.obj)) selection.obj = catalog.objects[0].versions[0].name;
  choose('obj', selection.obj);
}
const writeHash = () => history.replaceState(null, '', `#stage/${selection.bg}/${selection.obj}/${selection.config}`);
const SWITCHES = [  // [id, label, hint, hint when the switch cannot act on this pair]; Light shows the first three, Show the rest
  ['shadow', 'Shadow', '', ''],
  ['light', 'Light changes from the video', 'Off: the first frame’s light throughout.', 'The light in this clip is steady.'],
  ['bgrelight', 'Background follows your light', 'Seen once you turn the light.', ''],
  ['occlusion', 'Hide behind things', 'From the depth picture.', 'This background has no depth for hiding.'],
  ['plain', 'Plain composite', 'The baseline: a hard-edged cut-out, nothing else.', ''],
];
const switches = list => list.map(([id, label, hint]) => `<label class="switch"><input type="checkbox" data-switch="${id}"> ${label}<span>${hint}</span></label>`).join('');
const PLAIN = { shadow: '0', mask: 'hard', occlusion: '0', light: 'off' };
const SETUP = [  // [label, key down, label down, key up, label up]
  ['Horizon', 'BracketLeft', 'Up', 'BracketRight', 'Down'],
  ['Object size', 'Minus', 'Smaller', 'Equal', 'Larger'],
  ['Field of view', 'Comma', 'Wider', 'Period', 'Narrower'],
  ['Shadow', 'Digit7', 'Darker', 'Digit8', 'Lighter'],
];

function referenceFor(bgName, objName) {
  const b = find('bg', bgName);
  return b?.v?.reference && b.item.reference_object === objName ? b.v.reference : null;
}

export function hasPreparedScenes() {
  const catalog = getCatalog();
  return Boolean(catalog?.configs?.length && catalog.backgrounds?.[0]?.versions?.length
    && catalog.objects?.[0]?.versions?.length);
}

export function leaveStage() {
  switchNo++;  // A prepared iframe can still be resolving a switch as the Stage is replaced.
  if (compositor) {
    compositor.destroy();
    compositor = null;
    setCompositorStatus(null);
  }
  frame = null;
}

function compositorStage(main, preferredPreset, autoConnect) {
  const canvas = main.querySelector('#icf-frame'), connect = main.querySelector('#icf-connect');
  const start = main.querySelector('#icf-start');
  const scenes = main.querySelector('#pick-preset'), actors = main.querySelector('#pick-actor');
  const notice = main.querySelector('#notice');
  const onScreen = main.querySelector('#onscreen'), fps = main.querySelector('#pos');
  const delayLine = main.querySelector('#icf-delay'), throughputLine = main.querySelector('#icf-throughput');
  const movement = main.querySelector('#movement'), error = main.querySelector('#error');
  const actorSize = main.querySelector('#icf-actor-size');
  let label = '', connected = false;
  let lastMetricsUpdate = -Infinity;
  const line = (element, parts) => {
    const text = parts.filter(Boolean).join(' · ');
    if (element.textContent !== text) element.textContent = text;
    element.hidden = !text;
  };
  const updateHash = id => history.replaceState(null, '', `#stage/${ICF_CONFIG.name}${id ? `/${encodeURIComponent(id)}` : ''}`);
  compositor = createCompositorClient({
    canvas,
    onStatus: ({ state, message, actorResize }) => {
      const live = state === 'live';
      connected = live || ['connecting', 'loading', 'ready'].includes(state);
      connect.textContent = connected ? 'Disconnect' : 'Connect';
      start.hidden = state !== 'ready';
      movement.disabled = !live;
      actorSize.hidden = !actorResize;
      actorSize.disabled = !live;
      canvas.tabIndex = live ? 0 : -1;
      scenes.disabled = state === 'connecting' || scenes.options.length < 2;
      actors.disabled = state === 'connecting' || actors.options.length < 2;
      notice.hidden = live;
      notice.textContent = live ? '' : message;
      onScreen.hidden = !live;
      onScreen.textContent = live ? `On screen: ${label}.` : '';
      line(fps, []);
      line(delayLine, []);
      line(throughputLine, []);
      lastMetricsUpdate = -Infinity;
      error.hidden = true;
      setCompositorStatus(state);
    },
    onPresets: (presets, selected) => {
      scenes.replaceChildren(...presets.map(({ id, label }) => new Option(label, id)));
      scenes.value = selected;
      if (preferredPreset && !presets.some(({ id }) => id === preferredPreset)) {
        preferredPreset = null;
        updateHash(null);
      }
    },
    onActors: (choices, selected) => {
      actors.replaceChildren(...choices.map(({ id, label }) => new Option(label, id)));
      actors.value = selected;
    },
    onPreset: (id, name, actor, actorName) => {
      scenes.value = id;
      actors.value = actor;
      label = actorName ? `${actorName} on ${name}` : name;
    },
    onFrame: sample => {
      const now = performance.now();
      const { metrics } = sample;
      if (now - lastMetricsUpdate < 1000 || (!metrics && sample.fps === null)) return;
      lastMetricsUpdate = now;
      if (!metrics) {
        line(fps, [`From ICF: ${sample.fps.toFixed(1)} fps`]);
        return;
      }
      const { delay, throughput } = metrics;
      line(fps, [Number.isFinite(sample.fps) && `Display ${sample.fps.toFixed(1)} fps`,
        Number.isFinite(delay.total) && `≈${Math.round(delay.total)} ms worker ingress to canvas`]);
      const detailed = [delay.decode, delay.queue, delay.render].some(Number.isFinite);
      line(delayLine, [
        ['Worker', detailed ? null : delay.worker], ['Decode', delay.decode], ['Queue', delay.queue],
        ['Render', delay.render], ['Encode', delay.encode], ['Relay', delay.relay, '≈'], ['Browser', delay.browser],
      ].map(([name, ms, approx = '']) => Number.isFinite(ms) && `${name} ${approx}${Math.round(ms)} ms`));
      line(throughputLine, [Number.isFinite(throughput.renderedFps) && `Render ${throughput.renderedFps.toFixed(1)} fps`,
        Number.isFinite(throughput.receivedFps) && `Receive ${throughput.receivedFps.toFixed(1)} fps`,
        Number.isFinite(throughput.mbps) && `${throughput.mbps.toFixed(1)} Mb/s received`]);
    },
    onHeld: keys => main.querySelectorAll('[data-hold]').forEach(button => button.classList.toggle('held', keys.has(button.dataset.hold))),
    onInputError: message => { error.textContent = message; error.hidden = false; },
  });
  setCompositorStatus('disconnected');
  connect.addEventListener('click', () => connected ? compositor.disconnect() : compositor.connect(preferredPreset));
  const chooseScene = () => {
    preferredPreset = scenes.value;
    updateHash(preferredPreset);
    if (connected) compositor.selectPreset(preferredPreset);
  };
  scenes.addEventListener('change', chooseScene);
  actors.addEventListener('change', () => compositor.selectActor(actors.value));
  start.addEventListener('click', () => compositor.startLiveInput());
  main.querySelector('#icf-smaller').addEventListener('click', () => compositor.resizeActor(-1));
  main.querySelector('#icf-larger').addEventListener('click', () => compositor.resizeActor(1));
  canvas.addEventListener('click', event => {
    error.hidden = true;
    compositor.click(event.clientX, event.clientY);
  });
  if (autoConnect) compositor.connect(preferredPreset);
}

export function renderStage(main, { icf = false, preset = null, autoConnect = false } = {}) {
  leaveStage();
  if (!icf) {
    normalize();
    choose('bg', selection.bg);
    writeHash();
  }
  state = {};
  loadedKey = null;
  want = onScreen = phase = null;
  awaitLoad = loaded = false;
  const prepared = hasPreparedScenes() ? getCatalog().configs : [];
  const config = icf ? ICF_CONFIG.name : selection.config;
  const configs = configOptions(config, [...prepared, ICF_CONFIG]);
  main.innerHTML = `${intro('Stage', icf ? 'Choose an ICF scene and foreground actor, then use WASD or click the picture to place the actor.' :
    'One config’s background and object together, live: walk the object, turn the light and switch what is shown.')}
  <div class="stage"><div>
  <div class="pickers">
    <label class="field">Config<select id="pick-config">${configs}</select></label>
    ${icf ? `<label class="field">Scene<select id="pick-preset" disabled><option>Connect to list scenes</option></select></label>
    <label class="field">Foreground actor<select id="pick-actor" disabled><option value="">Default actor</option></select></label>
    <button id="icf-start" type="button" hidden>Start live input</button>
    <button class="primary" id="icf-connect" type="button">Connect</button>` :
    `<label class="field">Background<select id="pick-bg">${options('bg', selection.bg)}</select></label>
    <label class="field">Object<select id="pick-obj">${options('obj', selection.obj)}</select></label>`}
  </div>
  <p class="onscreen" id="onscreen" role="status" hidden></p>
  <div class="screens" id="screens">
    <figure class="screen">${icf ? '<canvas id="icf-frame" width="1280" height="720" tabindex="-1" aria-label="Live composite"></canvas>' :
      '<iframe id="frame" title="The object on the background, live"></iframe>'}
      <div class="overlay" id="notice" role="status"${icf ? '>Connect to view the ICF compositor.' : ' hidden>'}</div></figure>
    ${icf ? '' : `<figure class="screen" id="ref" hidden><video muted loop playsinline aria-label="Reference render"></video>
      <figcaption>Reference: Blender’s render, on its own walk</figcaption></figure>`}
  </div>
  <div class="status"${icf ? '' : ' aria-live="polite"'}><p class="alert" id="error" role="status" hidden></p>${icf ? `
    <p class="pos" id="pos" title="Estimated from worker video ingress to canvas draw. Presenter capture and upload occur before ingress." hidden></p>
    <p class="pos muted" id="icf-delay" title="Worker processing, estimated relay transfer, and browser decoding and paint." hidden></p>
    <p class="pos muted" id="icf-throughput" hidden></p>` : `
    <p class="pos" id="pos">Loading the scene…</p><p class="small" id="gpu-stats" hidden></p><p class="small" id="gpu-steps" hidden></p><p class="muted" id="estimated"></p>`}</div>
  ${icf ? '' : `
  <div class="small muted" id="gpu-start" hidden><p>Objects streamed from a GPU need a session. Start one from the repository root:</p>${commandBox(START)}</div>
  <p class="small cost" id="cost"></p>`}
</div>
<div class="panel">
  <fieldset id="movement"${icf ? ' disabled' : ''}><legend>Move the object</legend>
    <div class="pad">
      <button type="button" class="up" data-hold="KeyW" aria-label="Away (W)" aria-keyshortcuts="W">W</button>
      <button type="button" class="left" data-hold="KeyA" aria-label="Left (A)" aria-keyshortcuts="A">A</button>
      <button type="button" class="down" data-hold="KeyS" aria-label="Closer (S)" aria-keyshortcuts="S">S</button>
      <button type="button" class="right" data-hold="KeyD" aria-label="Right (D)" aria-keyshortcuts="D">D</button>
    </div>
  </fieldset>
  ${icf ? `<fieldset id="icf-actor-size" hidden disabled><legend>Foreground size</legend>
    <div class="buttons">
      <button id="icf-smaller" type="button" aria-label="Smaller foreground">− Smaller</button>
      <button id="icf-larger" type="button" aria-label="Larger foreground">+ Larger</button>
    </div>
  </fieldset>` : `<fieldset><legend>Light</legend>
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
    <div class="setup">${SETUP.map(([label, down, dl, up, ul]) => `<span>${label}</span><output id="v-${down}">–</output>
      <button type="button" data-press="${down}">${dl}</button><button type="button" data-press="${up}">${ul}</button>`).join('')}</div>
    <div class="buttons"><button type="button" id="save">Save (P)</button>
      <button type="button" data-press="KeyR">Back to the estimates (R)</button></div>
    <div class="saved" id="saved" hidden><p class="small muted">Saved in this browser. To keep it in the project, paste this into
      <code>.venv/bin/python tools/save_setup.py <span id="save-bg"></span></code>:</p><textarea readonly aria-label="Saved set-up"></textarea></div>
  </details>`}
</div></div>`;
  main.querySelector('#pick-config').addEventListener('change', event => {
    const name = event.target.value;
    if (name === ICF_CONFIG.name) {
      location.hash = `#stage/${ICF_CONFIG.name}`;
      return;
    }
    chooseConfig(name);
    if (icf) location.hash = '#stage';
    else apply();
  });
  main.querySelectorAll('[data-hold]').forEach(b => {  // a keyboard click moves a short step
    const code = b.dataset.hold;
    const set = (down, source = b) => {
      if (!b.isConnected) return;
      key(down ? 'keydown' : 'keyup', code, false, source);
      if (!compositor) held(code, down);
    };
    b.addEventListener('pointerdown', e => { if (e.button === 0) { b.setPointerCapture(e.pointerId); set(true, e.pointerId); } });
    for (const ev of ['pointerup', 'pointercancel', 'lostpointercapture']) b.addEventListener(ev, e => set(false, e.pointerId));
    b.addEventListener('click', e => { if (e.detail === 0) { set(true); setTimeout(() => set(false), 250); } });
  });
  if (icf) {
    compositorStage(main, preset, autoConnect);
    return;
  }
  frame = document.getElementById('frame');
  frame.addEventListener('load', () => { loaded = true; });
  apply();

  main.querySelector('#pick-bg').addEventListener('change', e => { choose('bg', e.target.value); apply(); });
  main.querySelector('#pick-obj').addEventListener('change', e => { choose('obj', e.target.value); apply(); });
  main.querySelectorAll('[data-press]').forEach(b => b.addEventListener('click', () => press(b.dataset.press)));
  main.querySelector('.panel').addEventListener('change', e => {
    const id = e.target.dataset.switch, on = e.target.checked;
    if (!id) return;
    if (id === 'plain' && on) beforePlain = Object.fromEntries(Object.keys(PLAIN).map(k => [k, state.switches?.[k] ?? null]));
    const values = id === 'plain' ? (on ? PLAIN : beforePlain)
      : { shadow: { shadow: on ? null : '0' }, occlusion: { occlusion: on ? '1' : '0' }, light: { light: on ? null : 'off' },
          bgrelight: { bgrelight: on ? null : '0' } }[id];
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

// After any pick: the lists and the cost line follow; the frame switches in place, or reloads (keeping the object's place)
// when a GPU source comes or goes; a missing run shows a notice instead.
function apply() {
  normalize();
  writeHash();
  document.getElementById('saved').hidden = true;
  for (const shelf of ['bg', 'obj']) document.getElementById(`pick-${shelf}`).innerHTML = options(shelf, selection[shelf]);
  document.getElementById('pick-config').value = selection.config;
  const c = configOf(selection.config);
  document.getElementById('cost').innerHTML = `<b>${esc(c.title)}</b>: ${verdict(c, true)} <a href="#configs/${esc(c.name)}">Details</a>`;
  showReference();
  const b = find('bg', selection.bg), o = isGpu(selection.obj) ? null : find('obj', selection.obj);
  const notice = document.getElementById('notice');
  notice.hidden = false;
  const n = ++switchNo;
  want = phase = null;
  showOnScreen();
  if (b && !b.v) return void (notice.innerHTML = missingText('bg', b.item));
  if (o && !o.v) return void (notice.innerHTML = missingText('obj', o.item));
  notice.hidden = true;
  want = { bg: selection.bg, obj: frameObj() };
  phase = 'loading';
  showOnScreen();
  if (frameKey() === loadedKey) {
    if (awaitLoad) return;  // the new page takes `want` once it has loaded (update)
    const w = frame.contentWindow;
    return w.switchTo(want.obj, want.bg).then(() => { if (n === switchNo) settle({ bg: w.bg?.name, obj: w.obj?.name }); });
  }
  if (state.x !== undefined) keepPlace = { x: state.x, z: state.z };
  state = {};
  loadedKey = frameKey();
  awaitLoad = true;
  loaded = false;
  const live = isGpu(selection.obj) ? `&live=${encodeURIComponent(selection.obj)}` : `&obj=${encodeURIComponent(selection.obj)}`;
  frame.src = `../web/?embed=1&normals=model&bg=${encodeURIComponent(selection.bg)}${live}`;
}

function settle(pair) {  // the frame finished the switch: it shows `pair` (null: nothing)
  onScreen = pair;
  phase = pair?.bg === want.bg && pair?.obj === want.obj ? 'shown' : 'failed';
  showOnScreen();
}

function describe(shelf, name) {  // a clip in plain words, with the config that made it
  if (name === 'live') return `${gpuTitle(selection.obj)}, streamed from the GPU`;
  const f = find(shelf, name);
  return f?.v ? `${f.item.title} (${f.v.config ? `made by “${configOf(f.v.config).title}”` : versionLabel(f.v)})` : name;
}
const pairText = p => `${describe('obj', p.obj)} on ${describe('bg', p.bg)}`;

function showOnScreen() {  // the line above the picture: what is loading, on screen, or could not be shown
  const line = document.getElementById('onscreen');
  line.hidden = !phase;
  line.classList.toggle('alert', phase === 'failed');
  line.textContent = phase === 'loading' ? `Loading ${pairText(want)}…`
    : phase === 'shown' ? `On screen: ${pairText(onScreen)}.`
    : phase === 'failed' ? `Could not show ${pairText(want)}. ${onScreen ? `Still on screen: ${pairText(onScreen)}.` : 'Nothing is on screen.'}` : '';
}

function showReference() {
  const box = document.getElementById('reference'), ref = referenceFor(selection.bg, selection.obj);
  box.disabled = !ref;
  if (!ref) box.checked = false;
  document.getElementById('ref-hint').textContent = ref ? 'Blender’s render, on its own walk.'
    : 'Only for a rendered scene with its own object.';
  const on = box.checked && ref, fig = document.getElementById('ref'), video = fig.querySelector('video');
  fig.hidden = !on;
  document.getElementById('screens').classList.toggle('two', !!on);
  if (!video) return;  // the reference file is missing: its note says which
  if (on && video.getAttribute('src') !== url(ref)) video.src = url(ref);
  if (on) video.play().catch(() => {}); else video.pause();
}

function estimatedText(s) {
  const b = find('bg', s.bg)?.v, o = s.obj === 'live' ? { kind: 'live' } : find('obj', s.obj)?.v;
  if (!b || !o) return '';
  const parts = [];
  if (b.kind === 'estimated') {
    if (!b.camera_copied) parts.push(`the camera (${b.confidence} confidence${b.confidence === 'low' ? '; set the horizon first, under Set-up' : ''})`);
    if (s.occlusion) parts.push('the depth');
    if (s.light === 'estimated') parts.push('the light over time');
  }
  if (s.gbuffer === 'estimated' && (s.turn?.[0] || s.turn?.[1])) parts.push('the surface data that relights the background');
  if (s.setup?.sun_from === 'estimated') parts.push(`the shadow, from the scene’s own shadows (${s.setup.sun_confidence} confidence)`);
  else if (s.setup?.sun_from === 'not visible') parts.push('the sun’s direction: not visible in this scene, a default until you turn the light');
  else if (s.setup?.sun_default) parts.push('the sun’s direction (a default until you turn the light)');
  if (s.setup?.shadow_default) parts.push('the shadow’s darkness (a default)');
  if (o.kind === 'estimated') parts.push('the object’s cut-out and foot point');
  if (o.kind === 'live') parts.push('the object’s foot point, found live in the pictures from the GPU');
  return parts.length ? `Estimated in this pair: ${parts.join(', ')}.` : 'Nothing estimated: camera, depth, light and cut-out all come from the render.';
}

const ms = v => v === null || v === undefined ? '–' : `${Math.round(v)} ms`;

// The GPU program's time per picture, part by part (the method's own parts, such as model_ms, then the rest of its step,
// then the JPEG), and whether it keeps up with the frame rate. Means over the last 60 pictures, so the parts add up.
function stepsText(st) {
  const ms = v => `${v.toFixed(1)} ms`;  // tenths, so the parts visibly add up to the step
  const t = st.timings, own = Object.keys(t).filter(k => !['step_ms', 'encode_ms'].includes(k));
  const parts = own.map(k => `${k.replace(/_ms$/, '')} ${ms(t[k])}`), rest = t.step_ms - own.reduce((a, k) => a + t[k], 0);
  const frame = 1000 / st.fps_target, held = st.fps !== null && st.fps >= 0.95 * st.fps_target;
  return `On the GPU node per picture: ${[...parts, `other ${ms(rest)}`].join(' + ')} = step ${ms(t.step_ms)}, then JPEG ${ms(t.encode_ms)} · ` +
    `${held ? `holds ${st.fps_target} pictures/s` : `does not hold ${st.fps_target} pictures/s: ${ms(t.step_ms + t.encode_ms)} per picture, a frame lasts ${ms(frame)}`}` +
    ` · ${st.dropped} of the last ${st.dropped + st.received} frames dropped${st.open_ms != null ? ` · opened in ${(st.open_ms / 1000).toFixed(1)} s` : ''}`;
}

function update(s) {
  if (awaitLoad && !loaded) return;  // the page being replaced
  state = { ...state, ...s };
  if (awaitLoad && (s.x !== undefined || s.error)) {  // the first word from the reloaded page
    awaitLoad = false;
    if (want && !s.error && (s.bg !== want.bg || s.obj !== want.obj)) apply();  // picked again while it loaded
    else if (want) settle(s.x !== undefined ? { bg: s.bg, obj: s.obj } : null);
    if (s.x === undefined) loadedKey = null;  // the page never started: the next pick reloads it
  }
  const pos = document.getElementById('pos'), error = document.getElementById('error');
  if (!pos) return;
  error.hidden = !state.error;
  error.textContent = state.error ? `The page reports: ${state.error}` : '';
  if (state.x === undefined || !find('bg', state.bg)?.v || !(state.obj === 'live' || find('obj', state.obj)?.v)) return;
  if (keepPlace && state.bg === selection.bg) {  // after a reload: back to where the object stood
    Object.assign(frame.contentWindow.state, keepPlace);
    keepPlace = null;
  }
  pos.textContent = `Position: ${state.x.toFixed(2)} m ${state.x < 0 ? 'left' : 'right'}, ${state.z.toFixed(2)} m away · ` +
    `frame ${state.frame ?? '–'}${state.fps ? ` · ${Math.round(state.fps)} fps` : ''}`;
  document.getElementById('estimated').textContent = estimatedText(state);
  const st = isGpu(selection.obj) ? state.live?.stats : null, gs = document.getElementById('gpu-stats');
  gs.hidden = !st;
  if (st) gs.textContent = `From the GPU: ${st.fps === null ? '–' : st.fps.toFixed(1)} pictures/s received (of ${st.fps_target}) · ` +
    `GPU ${ms(st.gpu_ms)} per picture · round trip ${ms(st.rtt_ms)} · key to picture ${ms(st.delay_ms)} · ${st.bytes ? Math.round(st.bytes / 1000) + ' kB' : '–'} per picture`;
  const steps = document.getElementById('gpu-steps');
  steps.hidden = !st?.timings?.step_ms;
  if (!steps.hidden) steps.textContent = stepsText(st);
  const [compass, height] = state.turn ?? [0, 0];
  document.getElementById('turn').textContent = compass || height
    ? `Turned ${Math.abs(compass)}° ${compass < 0 ? 'left' : 'right'}, ${height >= 0 ? '+' : ''}${height}° in height.` : 'The scene’s own light.';
  const sw = state.switches ?? {}, plain = Object.entries(PLAIN).every(([k, v]) => sw[k] === v);
  const set = (id, checked, disabled = false) => {
    const box = Object.assign(document.querySelector(`[data-switch="${id}"]`), { checked, disabled });
    const [, , hint, off] = SWITCHES.find(x => x[0] === id);
    box.parentElement.querySelector('span').textContent = disabled ? off
      : id === 'occlusion' && state.occlusion_test === 'rows' ? 'From the estimated depth, compared by ground row.' : hint;
  };
  set('shadow', sw.shadow !== '0');
  set('occlusion', state.occlusion, !state.depth_available);
  set('light', sw.light !== 'off', state.light === 'steady' && sw.light !== 'off');
  set('bgrelight', sw.bgrelight !== '0');
  set('plain', plain);
  const su = state.setup, width = find('bg', state.bg)?.v.width;
  if (su) {
    document.getElementById('v-BracketLeft').textContent = `row ${Math.round(su.horizon_row)}`;
    document.getElementById('v-Minus').textContent = `${su.object_height.toFixed(2)} m`;
    document.getElementById('v-Comma').textContent = `${(2 * Math.atan(width / 2 / su.f) * 180 / Math.PI).toFixed(1)}°`;
    document.getElementById('v-Digit7').textContent = (su.shadow.reduce((a, b) => a + b, 0) / 3).toFixed(2);
  }
}

// The session came or went: the Online entries follow; a GPU source without a session shows the start command.
let lastGpu = null;
addEventListener('livestatus', () => {
  const pick = document.getElementById('pick-obj');
  if (!pick) return;
  const key = `${liveStatus.state === 'connected'}|${(liveStatus.methods ?? []).map(m => m.name)}`;
  if (key !== lastGpu) { lastGpu = key; pick.innerHTML = options('obj', selection.obj); }
  document.getElementById('gpu-start').hidden = !['none', 'ended'].includes(liveStatus.state);
});

// A key held while the window loses focus never sends its keyup here; the page clears held keys on blur.
addEventListener('blur', () => {
  compositor?.releaseKeys();
  frame?.contentWindow?.dispatchEvent(new Event('blur'));
  document.querySelectorAll('.pad .held').forEach(b => b.classList.remove('held'));
});
addEventListener('pagehide', () => compositor?.disconnect());
document.addEventListener('visibilitychange', () => { if (document.hidden) compositor?.releaseKeys(); });
addEventListener('message', e => { if (frame && e.source === frame.contentWindow && e.data?.type === 'state') update(e.data); });

// The page's keys work anywhere on the Stage view, not only with the frame focused.
for (const type of ['keydown', 'keyup']) addEventListener(type, e => {
  const step = compositor && type === 'keydown' ? RESIZE.get(e.key) ?? RESIZE.get(e.code) : undefined;
  const keys = compositor ? MOVEMENT : KEYS;
  if ((!compositor && !frame?.isConnected) || (!step && !keys.has(e.code))) return;
  if (compositor && type === 'keyup') return key(type, e.code);
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (type === 'keydown' && e.target.closest?.('select, input, textarea, [contenteditable]')) return;
  if (step) {
    if (!e.repeat && compositor.resizeActor(step)) e.preventDefault();
    return;
  }
  e.preventDefault();
  if (type === 'keydown' && e.code === 'KeyP') return document.getElementById('save').click();
  if (!compositor) held(e.code, type === 'keydown');
  key(type, e.code, e.shiftKey);
});
