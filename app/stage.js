// The Stage: the existing live page (web/, ?embed=1) in a frame, with labelled controls. The controls send the page's
// own keys into the frame (same origin) and read back the `state` messages the page posts.
import { esc, url, find, allVersions, versionLabel, selection, choose } from './app.js';

let frame = null, state = {}, beforePlain = { shadow: null, mask: null, occlusion: null, light: null };  // beforePlain: the four switches as they were before Plain composite
const KEYS = new Set(['KeyW', 'KeyA', 'KeyS', 'KeyD', 'Semicolon', 'Quote', 'Digit9', 'Digit0', 'KeyL',
  'BracketLeft', 'BracketRight', 'Minus', 'Equal', 'Comma', 'Period', 'Digit7', 'Digit8', 'KeyP', 'KeyR']);

function key(type, code, shiftKey = false) {
  const w = frame?.contentWindow;
  if (w?.KeyboardEvent) w.dispatchEvent(new w.KeyboardEvent(type, { code, shiftKey }));
}
const press = code => { key('keydown', code); key('keyup', code); };

const options = (shelf, chosen) => allVersions(shelf).map(({ item, v }) =>
  `<option value="${esc(v.name)}"${v.name === chosen ? ' selected' : ''}>${esc(item.title)}${item.versions.length > 1 ? ` (${versionLabel(v)})` : ''}</option>`).join('');

const SWITCHES = [  // [id, label, hint, hint when the switch cannot act on this pair]
  ['shadow', 'Shadow', '', ''],
  ['occlusion', 'Hide behind things', 'From the depth picture.', 'This background has no depth for hiding.'],
  ['light', 'Light changes from the video', 'Off: the first frame’s light throughout.', 'The light in this clip is steady.'],
  ['bgrelight', 'Background follows your light', 'Seen once you turn the light.', ''],
  ['plain', 'Plain composite', 'The baseline: a hard-edged cut-out, nothing else.', ''],
];
const PLAIN = { shadow: '0', mask: 'hard', occlusion: '0', light: 'off' };
const SETUP = [  // [label, key down, label down, key up, label up]
  ['Horizon', 'BracketLeft', 'Up', 'BracketRight', 'Down'],
  ['Object size', 'Minus', 'Smaller', 'Equal', 'Larger'],
  ['Field of view', 'Comma', 'Wider', 'Period', 'Narrower'],
  ['Shadow', 'Digit7', 'Darker', 'Digit8', 'Lighter'],
];

function referenceFor(bgName, objName) {
  const b = find('bg', bgName);
  return b?.v.reference && b.item.reference_object === objName ? b.v.reference : null;
}

export function renderStage(main, catalog) {
  selection.bg ??= catalog.backgrounds[0].versions[0].name;
  selection.obj ??= catalog.objects[0].versions[0].name;
  choose('bg', selection.bg);
  history.replaceState(null, '', `#stage/${selection.bg}/${selection.obj}`);
  state = {};
  main.innerHTML = `<h1 class="sr-only">Stage</h1><div class="stage"><div>
  <div class="pickers">
    <label>Background<select id="pick-bg">${options('bg', selection.bg)}</select></label>
    <label>Object<select id="pick-obj">${options('obj', selection.obj)}</select></label>
  </div>
  <div class="screens" id="screens">
    <figure class="screen"><iframe id="frame" title="The object on the background, live"
      src="../web/?embed=1&normals=model&bg=${encodeURIComponent(selection.bg)}&obj=${encodeURIComponent(selection.obj)}"></iframe></figure>
    <figure class="screen" id="ref" hidden><video muted loop playsinline aria-label="Reference render"></video>
      <figcaption>Reference: Blender’s render, on its own walk</figcaption></figure>
  </div>
  <div class="status" aria-live="polite"><p class="error" id="error" hidden></p><p class="pos" id="pos">Loading the scene…</p><p class="muted" id="estimated"></p></div>
</div>
<div class="panel">
  <fieldset><legend>Move</legend>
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
  </fieldset>
  <fieldset id="show"><legend>Show</legend>
    ${SWITCHES.map(([id, label, hint]) => `<label class="switch"><input type="checkbox" data-switch="${id}"> ${label}<span>${hint}</span></label>`).join('')}
    <label class="switch"><input type="checkbox" id="reference"> Reference beside it<span id="ref-hint"></span></label>
  </fieldset>
  <details><summary>Set-up</summary>
    <p class="small muted">Correct what estimation gets wrong, mostly for backgrounds from a plain video: horizon first, then size and field of view. The shadow’s direction follows the Light buttons.</p>
    <div class="setup">${SETUP.map(([label, down, dl, up, ul]) => `<span>${label}</span><output id="v-${down}">–</output>
      <button type="button" data-press="${down}">${dl}</button><button type="button" data-press="${up}">${ul}</button>`).join('')}</div>
    <div class="buttons" style="margin-top: 12px"><button type="button" id="save">Save (P)</button>
      <button type="button" data-press="KeyR">Back to the estimates (R)</button></div>
    <div class="saved" id="saved" hidden><p class="small muted">Saved in this browser. To keep it in the project, paste this into
      <code>.venv/bin/python tools/save_setup.py <span id="save-bg"></span></code>:</p><textarea readonly aria-label="Saved set-up"></textarea></div>
  </details>
</div></div>`;
  frame = document.getElementById('frame');
  showReference();

  main.querySelector('#pick-bg').addEventListener('change', e => pick('bg', e.target.value));
  main.querySelector('#pick-obj').addEventListener('change', e => pick('obj', e.target.value));
  main.querySelectorAll('[data-press]').forEach(b => b.addEventListener('click', () => press(b.dataset.press)));
  main.querySelectorAll('[data-hold]').forEach(b => {  // held: keydown until the pointer lets go; a keyboard click moves a short step
    const up = () => key('keyup', b.dataset.hold);
    b.addEventListener('pointerdown', e => { b.setPointerCapture(e.pointerId); key('keydown', b.dataset.hold); });
    for (const ev of ['pointerup', 'pointercancel', 'lostpointercapture']) b.addEventListener(ev, up);
    b.addEventListener('click', e => { if (e.detail === 0) { key('keydown', b.dataset.hold); setTimeout(up, 250); } });
  });
  main.querySelector('#show').addEventListener('change', e => {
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

function pick(shelf, name) {
  choose(shelf, name);
  history.replaceState(null, '', `#stage/${selection.bg}/${selection.obj}`);
  document.getElementById('saved').hidden = true;
  frame.contentWindow.switchTo?.(selection.obj, selection.bg);
  showReference();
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
  const b = find('bg', s.bg)?.v, o = find('obj', s.obj)?.v;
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
  return parts.length ? `Estimated in this pair: ${parts.join(', ')}.` : 'Nothing estimated: camera, depth, light and cut-out all come from the render.';
}

function update(s) {
  state = { ...state, ...s };
  const pos = document.getElementById('pos'), error = document.getElementById('error');
  if (!pos) return;
  error.hidden = !state.error;
  error.textContent = state.error ? `The page reports: ${state.error}` : '';
  if (state.x === undefined || !find('bg', state.bg) || !find('obj', state.obj)) return;
  if (state.bg !== selection.bg || state.obj !== selection.obj) {  // a failed switch fell back to the pair on screen
    selection.bg = state.bg; selection.obj = state.obj;
    choose('obj', state.obj);
    document.getElementById('pick-bg').value = state.bg;
    document.getElementById('pick-obj').value = state.obj;
    history.replaceState(null, '', `#stage/${selection.bg}/${selection.obj}`);
    showReference();
  }
  pos.textContent = `Position: ${state.x.toFixed(2)} m ${state.x < 0 ? 'left' : 'right'}, ${state.z.toFixed(2)} m away · ` +
    `frame ${state.frame ?? '–'}${state.fps ? ` · ${Math.round(state.fps)} fps` : ''}`;
  document.getElementById('estimated').textContent = estimatedText(state);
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

// A key held while the window loses focus never sends its keyup here; the page clears held keys on blur.
addEventListener('blur', () => frame?.contentWindow?.dispatchEvent(new Event('blur')));
addEventListener('message', e => { if (frame && e.source === frame.contentWindow && e.data?.type === 'state') update(e.data); });

// The page's keys work anywhere on the Stage view, not only with the frame focused.
for (const type of ['keydown', 'keyup']) addEventListener(type, e => {
  if (!frame?.isConnected || !KEYS.has(e.code) || e.ctrlKey || e.metaKey || e.altKey) return;
  if (type === 'keydown' && e.target.closest?.('select, textarea, input[type="range"]')) return;
  e.preventDefault();
  if (type === 'keydown' && e.code === 'KeyP') return document.getElementById('save').click();
  key(type, e.code, e.shiftKey);
});
