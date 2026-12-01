// The client's frame mode: shows whole frames made by a live method (live/README.md, KIND = 'frame') and sends the
// user's input up. Nothing is composed here. Address: ?method=<name>&<option>=<value>... (the method's OPTIONS).
// Up: the keys held (on every change), a click on the picture as {"type": "event", "kind": "click", "x", "y" (0..1),
// "source_frame"}, a size step as {"type": "event", "kind": "resize", "step"} (the - and = keys, or window.resize(step)).
// Each second the page posts {"type": "frames", ...stats} to its parent (the Live frames view); an error as {"error"}.
const params = new URLSearchParams(location.search);
const method = params.get('method');
const request = Object.fromEntries([...params].filter(([k]) => k !== 'method'));
const canvas = document.getElementById('view'),
  note = document.getElementById('note');
const say = text => {
  note.textContent = text;
  note.hidden = !text;
};
const tell = message => parent !== window && parent.postMessage({ type: 'frames', ...message }, location.origin);
const fail = text => {
  say(text);
  tell({ error: text });
};

const median = a => (a.length ? [...a].sort((x, y) => x - y)[a.length >> 1] : null);
const recent = (list, value, n = 60) => {
  list.push(value);
  if (list.length > n) list.shift();
};
const arrivals = [],
  bytes = [],
  renders = [],
  delays = [],
  rtts = [];
let hello = null,
  last = null,
  lastKeyT = null,
  closing = false;

const ws = new WebSocket(new URL('../../api/live/stream', location.href).href.replace(/^http/, 'ws'));
ws.binaryType = 'arraybuffer';
const send = m => ws.readyState === 1 && ws.send(JSON.stringify(m));
ws.onopen = () => send({ type: 'open', method, request });
ws.onclose = () => {
  if (!closing) fail('The stream closed. Check the session on the Connections page.');
};
ws.onmessage = async e => {
  if (typeof e.data === 'string') {
    const m = JSON.parse(e.data);
    if (m.type === 'error') fail(m.message);
    if (m.type === 'loading') say(`${m.message}…`);
    if (m.type === 'hello') {
      hello = m;
      say(m.loading ? `Connected: ${m.loading}…` : 'Connected: waiting for the first frame…');
      tell({ hello: m });
    }
    if (m.type === 'pong') recent(rtts, performance.now() - m.t);
    return;
  }
  const data = new Uint8Array(e.data),
    cut = data.indexOf(10);
  const head = JSON.parse(new TextDecoder().decode(data.subarray(0, cut)));
  const bitmap = await createImageBitmap(new Blob([data.subarray(cut + 1)], { type: 'image/jpeg' }));
  if (canvas.width !== bitmap.width || canvas.height !== bitmap.height)
    Object.assign(canvas, { width: bitmap.width, height: bitmap.height });
  canvas.getContext('2d').drawImage(bitmap, 0, 0);
  bitmap.close();
  const now = performance.now();
  recent(arrivals, now);
  recent(bytes, data.length - cut - 1);
  if (head.timings.render_ms !== undefined) recent(renders, head.timings.render_ms);
  if (head.key_t !== null && head.key_t !== lastKeyT) {
    lastKeyT = head.key_t;
    recent(delays, now - head.key_t, 20);
  }
  last = head;
  if (!note.hidden && (head.placed ?? true)) say('');
  else if (head.placed === false) say('The models are still loading: the object appears when they are ready…');
};

const held = new Set();
const MOVE = ['KeyW', 'KeyA', 'KeyS', 'KeyD', 'ArrowUp', 'ArrowLeft', 'ArrowDown', 'ArrowRight'];
window.resize = step => send({ type: 'event', kind: 'resize', step });
for (const type of ['keydown', 'keyup'])
  addEventListener(type, e => {
    if (type === 'keydown' && !e.repeat && (e.code === 'Minus' || e.code === 'Equal'))
      return window.resize(e.code === 'Equal' ? 1 : -1);
    if (!MOVE.includes(e.code) || (type === 'keydown') === held.has(e.code)) return;
    if (e.preventDefault) e.preventDefault();
    if (type === 'keydown') held.add(e.code);
    else held.delete(e.code);
    send({ type: 'keys', keys: [...held], t: performance.now() });
  });
addEventListener('blur', () => {
  held.clear();
  send({ type: 'keys', keys: [], t: performance.now() });
});
canvas.addEventListener('click', e => {
  // the picture is letterboxed inside the canvas box
  const box = canvas.getBoundingClientRect(),
    scale = Math.min(box.width / canvas.width, box.height / canvas.height);
  const x = (e.clientX - box.left - (box.width - canvas.width * scale) / 2) / (canvas.width * scale);
  const y = (e.clientY - box.top - (box.height - canvas.height * scale) / 2) / (canvas.height * scale);
  if (hello && last && x >= 0 && x <= 1 && y >= 0 && y <= 1)
    send({ type: 'event', kind: 'click', x, y, source_frame: last.source_frame ?? 0 });
});

setInterval(() => {
  send({ type: 'ping', t: performance.now() });
  if (!last) return;
  const span = arrivals.length > 1 ? arrivals.at(-1) - arrivals[0] : 0,
    stalled = performance.now() - arrivals.at(-1) > 2000;
  tell({
    stats: {
      fps: stalled ? 0 : span ? ((arrivals.length - 1) * 1000) / span : null,
      fps_target: hello?.fps,
      bytes: median(bytes),
      render_ms: median(renders),
      delay_ms: median(delays),
      rtt_ms: median(rtts),
      frame: last.source_frame ?? last.frame,
      relit: last.relit,
      shadowed: last.shadowed,
      placed: last.placed,
      size: [canvas.width, canvas.height],
    },
  });
}, 1000);
addEventListener('pagehide', () => {
  closing = true;
  ws.close();
});
