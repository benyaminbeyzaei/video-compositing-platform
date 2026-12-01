// The Connections view: where a session can run (the cluster, this machine), the one session there is, and what each
// live method needs. Everything shown comes from the back end (tools/serve.py: /api/environments, /api/session); the
// buttons only call it. The stages that need a session link here.
import { esc, intro, table } from './app.js';
import { live } from './live.js';

let envs = null,
  busy = '',
  timer = null,
  gpuType = ''; // the kind of GPU to ask the cluster for; '' takes any (the view is redrawn often, so it is kept here)
const MINUTES = [15, 30, 60, 120];
const STATE = {
  none: 'No session.',
  ended: 'No session.',
  starting: 'Starting: copying the files and asking for a machine…',
  queued: 'Waiting in the cluster’s queue for a GPU…',
  running: 'The program is starting on the machine…',
  connected: 'Connected.',
  nobackend: 'The back end is not running: serve the site with .venv/bin/python tools/serve.py',
};
const METHOD = {
  ready: 'Ready',
  loading: 'Loading',
  missing: 'Something is missing',
  failed: 'Failed',
  offline: 'Can run',
};

async function call(method, body) {
  const r = await fetch('../api/session', {
    method,
    headers: { 'Content-Type': 'application/json' },
    body: body && JSON.stringify(body),
  });
  if (!r.ok) throw new Error(await r.text());
}
async function act(label, work) {
  busy = label;
  draw();
  try {
    await work();
  } catch (e) {
    busy = '';
    return draw(e.message);
  }
  busy = '';
  dispatchEvent(new Event('liverefresh'));
}

function sessionHtml() {
  const on = !['none', 'ended', 'nobackend', 'unknown'].includes(live.state);
  const facts =
    live.state === 'connected'
      ? `${esc(live.gpu)}${live.node ? ` on ${esc(live.node)}` : ''}, ${live.minutes_left} min left${live.mode === 'cluster' ? `, job ${esc(live.job)}, ${esc(live.tier)} tier` : ''}`
      : live.job
        ? `job ${esc(live.job)}${live.gpu_type ? `, asked for ${esc(live.gpu_type)}` : ''}`
        : '';
  return `<section class="section"><h2>Session</h2>
  <p class="session" data-state="${esc(live.state)}"><span class="dot" aria-hidden="true"></span><b>${esc(busy || STATE[live.state] || '')}</b> ${facts}</p>
  ${live.state === 'ended' && live.reason ? `<p class="small muted">The last one ended: ${esc(live.reason)}.</p>` : ''}
  ${live.log?.length && on && live.state !== 'connected' ? `<p class="small muted"><code>${esc(live.log.at(-1))}</code></p>` : ''}
  ${
    on
      ? `<div class="buttons"><button type="button" id="stop">Stop</button>${live.mode ? '<button type="button" id="restart">Restart</button>' : ''}</div>
    <p class="small muted">It also ends by itself after 10 minutes with no page using it, and at its time limit.</p>`
      : ''
  }</section>`;
}

function envHtml() {
  if (!envs) return '<p class="muted">Checking…</p>';
  const off = !['none', 'ended'].includes(live.state) || busy;
  return `<div class="envs">${envs
    .map(
      e => `<div class="card-box env">
    <h3>${esc(e.title)}</h3>
    <p class="small"><span class="badge${e.ready ? '' : ' warn'}">${e.ready ? 'Ready' : 'Not ready'}</span> ${esc(e.detail)}</p>
    ${e.fix ? `<p class="small muted">In a terminal: <code>${esc(e.fix)}</code>, then <button type="button" class="link" id="recheck">check again</button>.</p>` : ''}
    <div class="buttons"><label class="field">Minutes<select data-minutes="${e.id}">${MINUTES.map(m => `<option${m === 30 ? ' selected' : ''}>${m}</option>`).join('')}</select></label>
    ${e.gpu_types?.length ? `<label class="field">GPU type<select id="gpu-type"><option value="">Any</option>${e.gpu_types.map(t => `<option${t === gpuType ? ' selected' : ''}>${esc(t)}</option>`).join('')}</select></label>` : ''}
    <button type="button" class="primary" data-start="${e.id}"${e.ready && !off ? '' : ' disabled'}>Start a session</button></div>
    ${e.id === 'cluster' ? `<p class="small muted">Uses one GPU of your allowance for that many minutes at most.${e.gpu_types?.length ? ' A named GPU type can mean a longer wait in the queue.' : ''}</p>` : ''}</div>`,
    )
    .join('')}</div>`;
}

function methodsHtml() {
  const rows = (live.methods ?? [])
    .map(
      m => `<tr><th scope="row">${esc(m.title)}</th><td>${m.kind === 'frame' ? 'Live frames' : 'Live object'}</td>
    <td><span class="badge${['ready', 'offline'].includes(m.state) ? '' : ' warn'}">${METHOD[m.state] ?? esc(m.state)}</span></td>
    <td>${m.state === 'missing' ? 'Missing: ' : ''}${esc(m.detail)}</td></tr>`,
    )
    .join('');
  return `<section class="section"><h2>Live methods</h2>
  <p class="small muted">${live.state === 'connected' ? 'As the running session reports them.' : 'No session: checked against the files on this machine only.'}</p>
  ${table('', ['Method', 'Stage', 'State', 'Details'], `<tbody>${rows}</tbody>`)}</section>`;
}

function draw(error = '') {
  const main = document.getElementById('main');
  if (!main.querySelector('.connections')) return;
  main.querySelector('.connections').innerHTML = `${error ? `<p class="alert">${esc(error)}</p>` : ''}${sessionHtml()}
  <section class="section"><h2>Where to run</h2>${envHtml()}</section>${methodsHtml()}`;
  const minutes = id => +main.querySelector(`[data-minutes="${id}"]`).value;
  const asked = env => (env === 'cluster' && gpuType ? { gpu: gpuType } : {});
  main.querySelector('#gpu-type')?.addEventListener('change', e => (gpuType = e.target.value));
  main
    .querySelectorAll('[data-start]')
    .forEach(b =>
      b.addEventListener('click', () =>
        act('Starting…', () =>
          call('POST', { env: b.dataset.start, minutes: minutes(b.dataset.start), ...asked(b.dataset.start) }),
        ),
      ),
    );
  main.querySelector('#stop')?.addEventListener('click', () => act('Stopping…', () => call('DELETE')));
  main.querySelector('#restart')?.addEventListener('click', () =>
    act('Restarting…', async () => {
      const env = live.mode,
        m = live.minutes ?? 30;
      const gpu = live.gpu_type ? { gpu: live.gpu_type } : {}; // the same kind of GPU as the session being restarted
      await call('DELETE');
      await call('POST', { env, minutes: m, ...gpu });
    }),
  );
  main.querySelector('#recheck')?.addEventListener('click', () => loadEnvs(true));
}

async function loadEnvs(fresh) {
  try {
    envs = await (await fetch(`../api/environments${fresh === true ? '?fresh' : ''}`)).json();
  } catch {
    envs = [];
  }
  draw();
}

export function renderConnections(main) {
  main.innerHTML = `${intro('Connections', 'Live object and Live frames need a session: one program that runs the live methods, on a cluster GPU with your own login or on this machine. Start, stop and check it here.')}
  <div class="connections"></div>`;
  draw();
  loadEnvs();
  clearInterval(timer);
  timer = setInterval(() => {
    if (main.querySelector('.connections')) loadEnvs();
    else clearInterval(timer);
  }, 30000);
}
addEventListener('livestatus', () => draw());
