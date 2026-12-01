// The Live frames stage: a method in the session makes whole frames (the client's frame mode, web/frame/). The browser
// only shows them and sends keys, clicks and size steps. What can be picked is what the method's `choices` say.
import { esc, intro } from './app.js';
import { live } from './live.js';
import { showKey, releaseKeys, flashKey, watchFrame } from './keys.js';

let frame = null,
  picked = { method: null },
  shownKey = null;
const methods = () =>
  (live.methods ?? [])
    .filter(m => m.kind === 'frame')
    .sort((a, b) => a.name.startsWith('test') - b.name.startsWith('test')); // the test last
const blocked = m =>
  live.state !== 'connected' ? 'no session is connected' : m.state === 'ready' ? '' : m.detail || m.state;
// The same in a word or two, for the list of methods: the full reason (files with their paths) is under the picture and on Connections.
const brief = m =>
  !blocked(m) || live.state !== 'connected'
    ? blocked(m)
    : { missing: 'files missing', loading: 'loading', failed: 'failed' }[m.state] || m.state;
const opt = (value, label, chosen) =>
  `<option value="${esc(value)}"${value === chosen ? ' selected' : ''}>${esc(label)}</option>`;
const ms = v => (v === null || v === undefined ? '–' : `${Math.round(v)} ms`);

function apply() {
  const main = document.getElementById('main'),
    list = methods();
  if (!main.querySelector('#frame-view')) return;
  if (live.state === 'unknown') return; // the first status has not come yet
  const m = list.find(x => x.name === picked.method) ?? list[0];
  picked.method = m?.name ?? null;
  for (const [k, c] of Object.entries(m?.choices ?? {}))
    if (!c.options.some(o => o.id === picked[k])) picked[k] = c.default;
  main.querySelector('#pickers').innerHTML =
    `<label class="field">Method<select data-pick="method">${list
      .map(x => opt(x.name, x.title + (brief(x) ? ` (${brief(x)})` : ''), picked.method))
      .join('')}</select></label>` +
    Object.entries(m?.choices ?? {})
      .map(
        ([k, c]) =>
          `<label class="field">${esc(c.label)}<select data-pick="${esc(k)}">${c.options
            .map(o => opt(o.id, o.label, picked[k]))
            .join('')}</select></label>`,
      )
      .join('');
  main.querySelectorAll('[data-pick]').forEach(sel =>
    sel.addEventListener('change', () => {
      picked[sel.dataset.pick] = sel.value;
      apply();
    }),
  );
  const why = !m ? 'No live method makes whole frames.' : blocked(m);
  const notice = main.querySelector('#notice');
  notice.hidden = !why;
  notice.innerHTML = why
    ? `<p>This stage needs a running session${live.state === 'connected' ? `, and “${esc(m.title)}” cannot run in it: ${esc(why)}` : ''}. <a href="#connections">Open Connections</a></p>`
    : '';
  const query = why
    ? null
    : new URLSearchParams({
        method: m.name,
        ...Object.fromEntries(Object.keys(m.choices).map(k => [k, picked[k]])),
      }).toString();
  if (query === shownKey) return;
  shownKey = query;
  main.querySelector('#stats').textContent = '';
  main.querySelectorAll('[data-needs]').forEach(el => {
    el.hidden = true;
  });
  frame.src = query ? `../web/frame/?${query}` : 'about:blank';
  history.replaceState(null, '', `#frames/${picked.method ?? ''}`);
}

const KEYS = ['KeyW', 'KeyA', 'KeyS', 'KeyD', 'Minus', 'Equal']; // what the frame's page takes (web/frame/frame.js)

export function renderFrames(main, method) {
  if (method) picked.method = method;
  shownKey = null;
  main.innerHTML = `${intro('Live frames', 'A method in the session makes every finished frame itself, from the background video and the object. The browser only shows the frames and sends what you do.')}
  <div class="stage"><div id="frame-view">
  <div class="pickers" id="pickers"></div>
  <figure class="screen"><iframe id="frame" title="Frames made live by the method"></iframe><div class="overlay" id="notice" role="status" hidden></div></figure>
  <div class="status" aria-live="polite"><p class="alert" id="error" hidden></p><p class="pos" id="stats"></p></div>
</div>
<div class="panel">
  <fieldset><legend>Move the object</legend>
    <div class="pad">
      <button type="button" class="up" data-hold="KeyW" aria-label="Away (W)">W</button>
      <button type="button" class="left" data-hold="KeyA" aria-label="Left (A)">A</button>
      <button type="button" class="down" data-hold="KeyS" aria-label="Closer (S)">S</button>
      <button type="button" class="right" data-hold="KeyD" aria-label="Right (D)">D</button>
    </div>
    <p class="small muted" data-needs="click" hidden>Or click the picture to put the object there.</p>
  </fieldset>
  <fieldset data-needs="resize" hidden><legend>Object size</legend>
    <div class="buttons"><button type="button" data-size="-1" data-key="Minus">Smaller (−)</button><button type="button" data-size="1" data-key="Equal">Larger (+)</button></div>
  </fieldset>
</div></div>`;
  frame = main.querySelector('#frame');
  frame.addEventListener('load', () => watchFrame(frame, code => KEYS.includes(code)));
  const key = (type, code) => {
    const w = frame.contentWindow;
    if (w?.KeyboardEvent) w.dispatchEvent(new w.KeyboardEvent(type, { code }));
  };
  main.querySelectorAll('[data-hold]').forEach(b => {
    const up = () => {
      key('keyup', b.dataset.hold);
      showKey(b.dataset.hold, false);
    };
    b.addEventListener('pointerdown', e => {
      b.setPointerCapture(e.pointerId);
      key('keydown', b.dataset.hold);
      showKey(b.dataset.hold, true);
    });
    for (const ev of ['pointerup', 'pointercancel', 'lostpointercapture']) b.addEventListener(ev, up);
    b.addEventListener('click', e => {
      if (e.detail === 0) {
        key('keydown', b.dataset.hold);
        showKey(b.dataset.hold, true);
        setTimeout(up, 250);
      }
    }); // Enter or Space on the button: a short step
  });
  main.querySelectorAll('[data-size]').forEach(b =>
    b.addEventListener('click', e => {
      frame.contentWindow.resize?.(+b.dataset.size);
      if (e.detail === 0) flashKey(b.dataset.key);
    }),
  );
  apply();
}

addEventListener('livestatus', apply);
addEventListener('message', e => {
  if (!frame || e.source !== frame.contentWindow || e.data?.type !== 'frames') return;
  const error = document.getElementById('error'),
    stats = document.getElementById('stats'),
    s = e.data.stats;
  if (!stats) return;
  if (e.data.error) {
    error.hidden = false;
    error.textContent = e.data.error;
  }
  if (e.data.hello) {
    // the method says what it takes besides the keys
    error.hidden = true;
    document.querySelectorAll('[data-needs]').forEach(el => {
      el.hidden = !e.data.hello[el.dataset.needs];
    });
  }
  if (s)
    stats.textContent =
      `${s.fps === null ? '–' : s.fps.toFixed(1)} frames/s received · ${s.size.join(' × ')} · made in ${ms(s.render_ms)} · ` +
      `key to picture ${ms(s.delay_ms)} · round trip ${ms(s.rtt_ms)} · ${s.bytes ? Math.round(s.bytes / 1000) + ' kB' : '–'} per frame` +
      (s.placed === false ? ' · models loading' : `${s.relit ? ' · relit' : ''}${s.shadowed ? ' · shadow' : ''}`);
});
addEventListener('blur', () => {
  if (frame?.isConnected) releaseKeys();
}); // a key held while the window loses focus sends no keyup
// The movement and size keys work anywhere on the view, not only with the frame focused.
for (const type of ['keydown', 'keyup'])
  addEventListener(type, e => {
    if (!frame?.isConnected || e.ctrlKey || e.metaKey || e.altKey || e.target.closest?.('select')) return;
    if (!KEYS.includes(e.code)) return;
    e.preventDefault();
    showKey(e.code, type === 'keydown');
    const w = frame.contentWindow;
    if (w?.KeyboardEvent) w.dispatchEvent(new w.KeyboardEvent(type, { code: e.code, repeat: e.repeat }));
  });
