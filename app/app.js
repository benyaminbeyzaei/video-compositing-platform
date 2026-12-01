// The studio client: the stages, Connections and Configs over data/catalog/catalog.json (tools/build_catalog.py).
// Every number shown comes from the catalogue or is quoted from prep/README.md, web/README.md or render/README.md; the
// foot point's 15 to 26 px is from plans 010 and 013 (the report that held it was removed in plan 047).
import './live.js';
import { renderStage, MODES } from './stage.js';
import { renderFrames } from './frames.js';
import { renderConnections } from './connections.js';
import { renderConfigs } from './configs.js';

const main = document.getElementById('main');
export const esc = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
export const url = path => '../' + path; // catalogue paths are relative to the repository root
const SHELF = { bg: 'backgrounds', obj: 'objects' };

let catalog = null;
export const getCatalog = () => catalog;
// Page names of the chosen versions (a run is <config>.<video>, a GPU method gpu:<method>) and the chosen config.
export const BASE = 'depthpro-dav2'; // the config the others build on (configs/depthpro-dav2.json)
export const selection = { bg: null, obj: null, config: BASE };

// Every version by shelf and page name: { item, v }. A run a config has not made yet gives { item, v: null }.
export function find(shelf, name) {
  for (const item of catalog?.[SHELF[shelf]] ?? []) {
    for (const v of item.versions) if (v.name === name) return { item, v };
    if (item.video && name?.includes('.') && name.slice(name.indexOf('.') + 1) === item.video) return { item, v: null };
  }
  return null;
}
export const configOf = name => catalog.configs.find(c => c.name === name) ?? catalog.configs[0];
export const runName = (item, config = selection.config) => `${config}.${item.video}`;
export const sentence = t => t[0].toUpperCase() + t.slice(1);

// The parts every view is built from: a page intro (title, one sentence, more), a list of facts, a table.
export const intro = (title, text, more = '') =>
  `<div class="intro"><h1>${title}</h1><p class="muted">${text}</p>${more}</div>`;
export const facts = rows =>
  rows.some(Boolean)
    ? `<dl class="facts">${rows
        .filter(Boolean)
        .map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`)
        .join('')}</dl>`
    : '';
export const table = (caption, head, body, cls = '') =>
  `<div class="table-wrap"><table${cls ? ` class="${cls}"` : ''}>${
    caption ? `<caption>${caption}</caption>` : ''
  }<thead><tr>${head.map(h => (h.startsWith('<th') ? h : `<th scope="col">${h}</th>`)).join('')}</tr></thead>${body}</table></div>`;

// The command that makes a missing run, with a copy button.
export function runCommand(config, item, bgVideo) {
  const bg = item.video.endsWith('-obj')
    ? `${bgVideo ?? catalog.cost_case.background} --object ${item.video}`
    : item.video;
  return `prep/.venv/bin/python prep/run.py --config ${config} --background ${bg}`;
}
export const commandBox = cmd =>
  `<div class="command"><code>${esc(cmd)}</code><button type="button" data-copy="${esc(cmd)}">Copy</button></div>`;
addEventListener('click', e => {
  const b = e.target.closest?.('[data-copy]');
  if (!b) return;
  const done = text => {
    b.textContent = text;
    setTimeout(() => {
      b.textContent = 'Copy';
    }, 1500);
  };
  // The clipboard needs a secure page; elsewhere the command is selected, to copy by hand.
  navigator.clipboard?.writeText(b.dataset.copy).then(
    () => done('Copied'),
    () => fallback(),
  ) ?? fallback();
  function fallback() {
    getSelection().selectAllChildren(b.previousElementSibling);
    done('Selected');
  }
});

export function choose(shelf, name) {
  selection[shelf] = name;
}

// A picture or video that says which file is missing instead of showing a broken icon.
function missing(el) {
  const box = el.closest('.media, figure, .screen') ?? el.parentElement;
  const file = el.getAttribute('src') ?? el.getAttribute('poster');
  box.insertAdjacentHTML(
    'beforeend',
    `<p class="overlay missing">Missing ${esc(file.replace('../', ''))}.<br>Run <code>tools/build_catalog.py</code>.</p>`,
  );
  el.remove();
}
addEventListener(
  'error',
  e => {
    if (['IMG', 'VIDEO'].includes(e.target.tagName)) missing(e.target);
  },
  true,
);

// ---- Routing ----

function route() {
  let [view, a, b] = (location.hash.slice(1) || 'truth').split('/').map(decodeURIComponent);
  if (view === 'stage')
    view = b?.startsWith('gpu:') ? 'object' : find('bg', a)?.v?.kind === 'exact' ? 'truth' : 'prepared'; // older links
  document
    .querySelectorAll('nav a')
    .forEach(n =>
      n.dataset.view === view ? n.setAttribute('aria-current', 'page') : n.removeAttribute('aria-current'),
    );
  if (view === 'connections')
    renderConnections(main); // works without a catalogue: a new machine starts here
  else if (view === 'frames') renderFrames(main, a);
  else if (!catalog) return;
  else if (view === 'configs') renderConfigs(main, a);
  else if (view in MODES) {
    // #<stage>/<background>/<object>
    if (a && b) {
      selection.bg = a;
      selection.obj = b;
    }
    renderStage(main, view);
  } else return location.replace('#truth'); // an unknown view, or an older link to the Library, which is gone
  if (view === 'configs' && a) return; // renderConfigs scrolls to the opened card
  scrollTo(0, 0);
  main.focus({ preventScroll: true });
}
addEventListener('hashchange', route);

try {
  let r = await fetch('../api/catalog'); // the back end lists only what is on the disk
  if (!r.ok) r = await fetch('../data/catalog/catalog.json'); // a plain file server
  if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
  catalog = await r.json();
  route();
} catch (e) {
  route();
  if (!['connections', 'frames'].includes(location.hash.slice(1).split('/')[0]))
    main.innerHTML = `<div class="empty">${intro(
      'No catalogue yet',
      `The studio reads <code>data/catalog/catalog.json</code>, which could not
  be loaded (${esc(e.message)}). From the repository root, build it and reload this page:`,
      commandBox('.venv/bin/python tools/build_catalog.py'),
    )}</div>`;
}
