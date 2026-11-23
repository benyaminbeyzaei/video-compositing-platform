// The Stage: the existing live page (web/, ?embed=1) in a frame, with labelled controls. The controls send the page's
// own keys into the frame (same origin) and read back the `state` messages the page posts. A live config takes the object
// from a camera or a test video (web/README.md, Live object): the frame is loaded with ?live= and the key's settings are
// sent as `live` messages.
import { esc, url, find, selection, choose, chooseConfig, configOf, configOptions, visible, runName, versionLabel, missingText,
  getCatalog, kindLabel, liveTitle, gpuTitle, intro, commandBox } from './app.js';
import { live as liveStatus, START } from './live.js';
import { verdict } from './configs.js';

let frame = null, state = {}, beforePlain = { shadow: null, mask: null, occlusion: null, light: null };  // beforePlain: the four switches as they were before Plain composite
let loadedKey = null, keepPlace = null, liveSynced = false;  // what the frame was loaded with; the place to restore after a reload
// A switch: `want` is the pair last sent to the frame, `onScreen` the pair it shows, `phase` 'loading', 'shown' or 'failed'.
// While the frame reloads (awaitLoad), reports from the page being replaced are ignored until the new one has loaded.
let want = null, onScreen = null, phase = null, switchNo = 0, awaitLoad = false, loaded = false;
const KEYS = new Set(['KeyW', 'KeyA', 'KeyS', 'KeyD', 'Semicolon', 'Quote', 'Digit9', 'Digit0', 'KeyL',
  'BracketLeft', 'BracketRight', 'Minus', 'Equal', 'Comma', 'Period', 'Digit7', 'Digit8', 'KeyP', 'KeyR']);

function key(type, code, shiftKey = false) {
  const w = frame?.contentWindow;
  if (w?.KeyboardEvent) w.dispatchEvent(new w.KeyboardEvent(type, { code, shiftKey }));
}
const press = code => { key('keydown', code); key('keyup', code); };

const isLive = name => !!name?.startsWith('live:');
const isGpu = name => !!name?.startsWith('gpu:');  // a live method on a GPU (live/README.md), streamed through tools/serve.py
const SECURE = 'The camera needs a secure page: open the studio on localhost or 127.0.0.1 (through an SSH tunnel from another machine), not on a network address over plain http.';
function liveAddress(name) {
  const id = name.slice(5);
  return id === 'camera' ? 'camera' : url(getCatalog().live_sources.find(s => s.id === id).path);
}
const frameObj = () => isLive(selection.obj) || isGpu(selection.obj) ? 'live' : selection.obj;
const frameKey = () => isGpu(selection.obj) ? selection.obj : isLive(selection.obj) ? `${liveAddress(selection.obj)}|${configOf(selection.config).live?.method ?? 'chroma'}` : 'prepared';

// Options for a config: rendered and older versions, the config's run of each video (or a note that it is missing),
// and for a live config the live sources instead of prepared objects.
function options(shelf, chosen) {
  const catalog = getCatalog(), live = configOf(selection.config).kind === 'live';
  const opt = (value, label) => `<option value="${esc(value)}"${value === chosen ? ' selected' : ''}>${esc(label)}</option>`;
  const html = catalog[shelf === 'bg' ? 'backgrounds' : 'objects'].flatMap(item => {
    const list = visible(item), several = list.length > 1 || item.video;
    const rows = list.map(v => opt(v.name, `${item.title}${several ? ` (${versionLabel(v)})` : ''}`));
    if (item.video && !list.some(v => v.config) && !(shelf === 'obj' && live)) rows.push(opt(runName(item), `${item.title} (from video, not prepared yet)`));
    return rows;
  }).join('');
  if (shelf === 'bg') return html;
  return (live ? `<optgroup label="Live: cut out on every frame">${opt('live:camera', 'Camera')}${
    catalog.live_sources.map(s => opt('live:' + s.id, s.title)).join('')}</optgroup><optgroup label="Prepared objects">${html}</optgroup>` : html) + gpuGroup(chosen);
}
// The GPU methods, enabled only while a session is connected (app/live.js).
function gpuGroup(chosen) {
  const on = liveStatus.state === 'connected', methods = liveStatus.methods ?? [];
  const rows = methods.map(m => `<option value="gpu:${esc(m.name)}"${on ? '' : ' disabled'}${'gpu:' + m.name === chosen ? ' selected' : ''}>${
    esc(gpuTitle('gpu:' + m.name))}${m.kind === 'frame' ? ', whole frames' : ''}</option>`).join('');
  return `<optgroup label="Online (GPU)${on ? '' : ': no session connected'}">${rows || '<option disabled>No GPU session</option>'}</optgroup>`;
}

// The object must suit the config: a live config gets a live source in place of a prepared run, a prepared one a prepared object.
function normalize() {
  const catalog = getCatalog(), live = configOf(selection.config).kind === 'live';
  selection.bg ??= catalog.backgrounds[0].versions[0].name;
  const o = isLive(selection.obj) ? null : find('obj', selection.obj);
  if (isGpu(selection.obj)) return void choose('obj', selection.obj);
  if (live && !isLive(selection.obj) && (!o?.v || o.v.config)) selection.obj = 'live:' + catalog.live_sources[0].id;
  if (!live && (isLive(selection.obj) || !o)) selection.obj = catalog.objects[0].versions[0].name;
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

export function renderStage(main) {
  normalize();
  choose('bg', selection.bg);
  writeHash();
  state = {};
  loadedKey = null;
  want = onScreen = phase = null;
  awaitLoad = loaded = false;
  main.innerHTML = `${intro('Stage', 'One config’s background and object together, live: walk the object, turn the light and switch what is shown.')}
  <div class="stage"><div>
  <div class="pickers">
    <label class="field">Config<select id="pick-config">${configOptions(selection.config)}</select></label>
    <label class="field">Background<select id="pick-bg">${options('bg', selection.bg)}</select></label>
    <label class="field">Object<select id="pick-obj">${options('obj', selection.obj)}</select></label>
  </div>
  <p class="onscreen" id="onscreen" role="status"></p>
  <div class="screens" id="screens">
    <figure class="screen"><iframe id="frame" title="The object on the background, live"></iframe>
      <div class="overlay" id="notice" role="status" hidden></div></figure>
    <figure class="screen" id="ref" hidden><video muted loop playsinline aria-label="Reference render"></video>
      <figcaption>Reference: Blender’s render, on its own walk</figcaption></figure>
  </div>
  <div class="status" aria-live="polite"><p class="alert" id="error" hidden></p><p class="pos" id="pos">Loading the scene…</p><p class="small" id="gpu-stats" hidden></p><p class="small" id="gpu-steps" hidden></p><p class="muted" id="estimated"></p></div>
  <div class="small muted" id="gpu-start" hidden><p>Objects streamed from a GPU need a session. Start one from the repository root:</p>${commandBox(START)}</div>
  <p class="small cost" id="cost"></p>
</div>
<div class="panel">
  <fieldset><legend>Move the object</legend>
    <div class="pad">
      <button type="button" class="up" data-hold="KeyW">Away (W)</button>
      <button type="button" class="left" data-hold="KeyA">Left (A)</button>
      <button type="button" class="down" data-hold="KeyS">Closer (S)</button>
      <button type="button" class="right" data-hold="KeyD">Right (D)</button>
    </div>
    <p>Hold the buttons, or W A S D anywhere on this view. Walking speed is 2 m/s.</p>
  </fieldset>
  <fieldset><legend>Light</legend>
    <div class="light">
      <button type="button" data-press="Semicolon">Turn left (;)</button><button type="button" data-press="Quote">Turn right (')</button>
      <button type="button" data-press="Digit9">Lower (9)</button><button type="button" data-press="Digit0">Higher (0)</button>
    </div>
    <p><span id="turn">The scene’s own light.</span> <button type="button" data-press="KeyL">Reset (L)</button></p>
    ${switches(SWITCHES.slice(0, 3))}
  </fieldset>
  <fieldset id="live-panel" hidden><legend>Live key</legend>
    <label class="slider">Backdrop colour<input type="color" data-live="key" value="#00b140"><output></output></label>
    <label class="slider">See-through below<input type="range" data-live="t1" min="0" max="0.5" step="0.01"><output></output></label>
    <label class="slider">Fully object above<input type="range" data-live="t2" min="0" max="1" step="0.01"><output></output></label>
    <label class="slider">Green spill removed<input type="range" data-live="spill" min="0" max="1" step="0.05"><output></output></label>
    <p>Each pixel’s colour distance to the backdrop decides how see-through it is: raise the first for an uneven backdrop, lower the second if the object turns see-through.</p>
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
  </details>
</div></div>`;
  frame = document.getElementById('frame');
  frame.addEventListener('load', () => { loaded = true; });
  apply();

  main.querySelector('#pick-config').addEventListener('change', e => { chooseConfig(e.target.value); apply(); });
  main.querySelector('#pick-bg').addEventListener('change', e => { choose('bg', e.target.value); apply(); });
  main.querySelector('#pick-obj').addEventListener('change', e => { choose('obj', e.target.value); apply(); });
  main.querySelector('#live-panel').addEventListener('input', e => {
    const name = e.target.dataset.live, value = name === 'key' ? e.target.value.slice(1) : +e.target.value;
    e.target.nextElementSibling.textContent = name === 'key' ? e.target.value : value;
    frame.contentWindow.postMessage({ type: 'live', settings: { [name]: value } }, location.origin);
  });
  main.querySelectorAll('[data-press]').forEach(b => b.addEventListener('click', () => press(b.dataset.press)));
  main.querySelectorAll('[data-hold]').forEach(b => {  // held: keydown until the pointer lets go; a keyboard click moves a short step
    const up = () => key('keyup', b.dataset.hold);
    b.addEventListener('pointerdown', e => { b.setPointerCapture(e.pointerId); key('keydown', b.dataset.hold); });
    for (const ev of ['pointerup', 'pointercancel', 'lostpointercapture']) b.addEventListener(ev, up);
    b.addEventListener('click', e => { if (e.detail === 0) { key('keydown', b.dataset.hold); setTimeout(up, 250); } });
  });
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

// After any pick: the lists, the cost line and the live panel follow; the frame switches in place, or reloads (keeping the
// object's place) when the live source changes; a missing run or an insecure page for the camera shows a notice instead.
function apply() {
  normalize();
  writeHash();
  document.getElementById('saved').hidden = true;
  for (const shelf of ['bg', 'obj']) document.getElementById(`pick-${shelf}`).innerHTML = options(shelf, selection[shelf]);
  document.getElementById('pick-config').value = selection.config;
  const c = configOf(selection.config);
  document.getElementById('cost').innerHTML = `<b>${esc(c.title)}</b> (${kindLabel(c)}): ${verdict(c, true)} <a href="#configs/${esc(c.name)}">Details</a>`;
  document.getElementById('live-panel').hidden = !isLive(selection.obj);
  showReference();
  const b = find('bg', selection.bg), o = isLive(selection.obj) ? null : find('obj', selection.obj);
  const notice = document.getElementById('notice');
  notice.hidden = false;
  const n = ++switchNo;
  want = phase = null;
  showOnScreen();
  if (b && !b.v) return void (notice.innerHTML = missingText('bg', b.item));
  if (o && !o.v) return void (notice.innerHTML = missingText('obj', o.item));
  if (selection.obj === 'live:camera' && !isSecureContext) return void (notice.innerHTML = `<p>${SECURE}</p>`);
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
  liveSynced = false;
  loadedKey = frameKey();
  awaitLoad = true;
  loaded = false;
  const live = isGpu(selection.obj) ? `&live=${encodeURIComponent(selection.obj)}` : isLive(selection.obj) ? `&live=${encodeURIComponent(liveAddress(selection.obj))}&method=${encodeURIComponent(c.live?.method ?? 'chroma')}`
    : `&obj=${encodeURIComponent(selection.obj)}`;
  frame.src = `../web/?embed=1&normals=model&bg=${encodeURIComponent(selection.bg)}${live}`;
}

function settle(pair) {  // the frame finished the switch: it shows `pair` (null: nothing)
  onScreen = pair;
  phase = pair?.bg === want.bg && pair?.obj === want.obj ? 'shown' : 'failed';
  showOnScreen();
}

function describe(shelf, name) {  // a clip in plain words, with the config that made it
  if (name === 'live' && isGpu(selection.obj)) return `${liveTitle(selection.obj)}, streamed from the GPU`;
  if (name === 'live') return selection.obj === 'live:camera' ? 'the camera, cut out live' : `${liveTitle(selection.obj) ?? 'a video'}, cut out live`;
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

function liveProblem(error) {  // the camera's refusals in plain words
  if (/NotAllowed|Permission|denied/i.test(error)) return 'The camera was refused. Allow it for this site in the browser (the icon in the address bar), then choose Camera again, or choose the test video.';
  if (/NotFound|NotReadable|Could not start/i.test(error)) return 'No camera was found, or another program is using it. Choose the test video instead.';
  if (/secure page/.test(error)) return SECURE;
  return `The live object could not start: ${error}`;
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
  if (o.kind === 'live') parts.push(isGpu(selection.obj) ? 'the object’s foot point, found live in the pictures from the GPU'
    : 'the object’s cut-out and foot point, keyed live on every frame');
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
  const notice = document.getElementById('notice');
  if (isLive(selection.obj) && state.error && state.obj !== 'live') {  // the live source never started: say why over the picture
    notice.innerHTML = `<p>${esc(liveProblem(state.error))}</p>`;
    notice.hidden = false;
  }
  if (state.x === undefined || !find('bg', state.bg)?.v || !(state.obj === 'live' || find('obj', state.obj)?.v)) return;
  if (keepPlace && state.bg === selection.bg) {  // after a reload: back to where the object stood
    Object.assign(frame.contentWindow.state, keepPlace);
    keepPlace = null;
  }
  if (state.live && !liveSynced) {  // the key's settings as the page has them
    liveSynced = true;
    for (const input of document.querySelectorAll('[data-live]')) {
      const v = state.live.settings[input.dataset.live];
      input.value = input.type === 'color' ? '#' + v : v;
      input.nextElementSibling.textContent = input.value;
    }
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
addEventListener('blur', () => frame?.contentWindow?.dispatchEvent(new Event('blur')));
addEventListener('message', e => { if (frame && e.source === frame.contentWindow && e.data?.type === 'state') update(e.data); });

// The page's keys work anywhere on the Stage view, not only with the frame focused.
for (const type of ['keydown', 'keyup']) addEventListener(type, e => {
  if (!frame?.isConnected || !KEYS.has(e.code) || e.ctrlKey || e.metaKey || e.altKey) return;
  if (type === 'keydown' && e.target.closest?.('select, textarea, input[type="range"], input[type="color"]')) return;
  e.preventDefault();
  if (type === 'keydown' && e.code === 'KeyP') return document.getElementById('save').click();
  key(type, e.code, e.shiftKey);
});
