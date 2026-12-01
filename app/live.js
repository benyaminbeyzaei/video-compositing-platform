// The session's status in the header of every view and of the article, from the back end's /api/session
// (tools/serve.py). Asked every 10 s (3 s while a session is starting, 5 s while connected). Served by a plain file
// server, the address is missing and the status says the back end is not running. Each answer is also sent as a
// `livestatus` event, for the views; a `liverefresh` event asks at once. The box links to the Connections view.
export let live = { state: 'unknown', methods: [] };

const box = document.createElement('a');
box.className = 'live-status';
box.href = new URL('./index.html#connections', import.meta.url).href;
box.setAttribute('role', 'status');
document.querySelector('.bar').append(box);

const TEXT = {
  connected: s => `Session: ${s.gpu}, ${s.minutes_left} min left`,
  starting: () => 'Session starting…',
  queued: () => 'Session waiting in the queue',
  running: () => 'Session starting…',
  none: () => 'No session',
  ended: () => 'No session',
  nobackend: () => 'Back end not running',
};

function show() {
  box.dataset.state = live.state;
  box.innerHTML = '<span class="dot" aria-hidden="true"></span><span></span>';
  box.children[1].textContent = TEXT[live.state]?.(live) ?? '';
  box.title = live.state === 'nobackend' ? 'Serve the site with .venv/bin/python tools/serve.py' : 'Open Connections';
}

let timer = null;
async function poll() {
  clearTimeout(timer);
  try {
    const r = await fetch(new URL('../api/session', import.meta.url));
    live = r.ok ? await r.json() : { state: 'nobackend', methods: [] };
  } catch {
    live = { state: 'nobackend', methods: [] };
  }
  show();
  dispatchEvent(new CustomEvent('livestatus', { detail: live }));
  timer = setTimeout(
    poll,
    ['starting', 'queued', 'running'].includes(live.state) ? 3000 : live.state === 'connected' ? 5000 : 10000,
  );
}
addEventListener('liverefresh', poll);
poll();
