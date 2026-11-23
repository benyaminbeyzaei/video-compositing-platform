// The live GPU session's status in the header of every view and of the article, from tools/serve.py's /api/live/status
// (live/README.md). Asked every 10 s (5 s while connected). Served by a plain file server, the address is missing and the
// status says the back end is not running. Each answer is also sent as a `livestatus` event, for the Stage's sources.
export const START = '.venv/bin/python tools/live_session.py start';
export let live = { state: 'unknown', methods: [] };

const box = document.createElement('p');
box.className = 'live-status';
box.setAttribute('role', 'status');
document.querySelector('.bar').append(box);

const TEXT = {
  connected: s => `GPU connected: ${s.gpu}, ${s.minutes_left} min left`,
  queued: () => 'GPU session waiting in the queue',
  running: () => 'GPU session starting…',
  none: () => 'No GPU session',
  ended: () => 'No GPU session',
  nobackend: () => 'Live back end not running',
};

function show() {
  const idle = live.state === 'none' || live.state === 'ended';
  box.dataset.state = live.state;
  box.innerHTML = '<span class="dot" aria-hidden="true"></span><span></span>' +
    (idle ? `<button type="button" class="copy-start" title="${START}">Copy start command</button>` : '');
  box.children[1].textContent = TEXT[live.state]?.(live) ?? '';
  box.title = live.state === 'nobackend' ? 'Serve the site with .venv/bin/python tools/serve.py to see GPU sessions'
    : idle ? `Start one with: ${START}` : live.job ? `job ${live.job} on ${live.node ?? 'the cluster'}` : '';
}

box.addEventListener('click', e => {
  const b = e.target.closest('.copy-start');
  if (!b) return;
  navigator.clipboard?.writeText(START).then(() => { b.textContent = 'Copied'; setTimeout(() => { b.textContent = 'Copy start command'; }, 1500); });
});

async function poll() {
  try {
    const r = await fetch(new URL('../api/live/status', import.meta.url));
    live = r.ok ? await r.json() : { state: 'nobackend', methods: [] };
  } catch {
    live = { state: 'nobackend', methods: [] };
  }
  show();
  dispatchEvent(new CustomEvent('livestatus', { detail: live }));
  setTimeout(poll, live.state === 'connected' ? 5000 : 10000);
}
poll();
