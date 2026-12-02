// The talk's deck: one slide per screen. Scroll, or J / K, the arrows, Space and Page keys move between slides;
// H / L and the left and right arrows step a slide's layers; T switches the theme; #<n> opens slide n.
const deck = document.getElementById('deck');
const slides = [...deck.querySelectorAll('.slide')];
const dots = document.getElementById('dots');
const count = document.getElementById('count');
const bar = document.getElementById('bar');
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
let current = -1;

// Each slide's parts come in one after another, in the order they are written.
for (const s of slides) [...s.querySelectorAll('[data-r]')].forEach((el, i) => el.style.setProperty('--i', i));

slides.forEach((s, i) => {
  const a = document.createElement('a');
  a.href = `#${i + 1}`;
  a.title = `${i + 1}. ${s.dataset.title}`;
  a.setAttribute('aria-label', a.title);
  a.addEventListener('click', e => (e.preventDefault(), go(i)));
  dots.append(a);
});

// A stack of pictures of the same view: each one wipes in over the last. It steps by itself until a hand takes over.
const morphs = new Map();
for (const s of slides) {
  const root = s.querySelector('[data-morph]');
  if (!root) continue;
  const layers = [...root.querySelectorAll('.stage > :not(.scan)')];
  const scan = root.querySelector('.scan');
  const note = root.querySelector('figcaption');
  const tabs = s.querySelector('.tabs');
  let at = -1;
  let top = 1;
  let timer = 0;
  const show = i => {
    at = (i + layers.length) % layers.length;
    const el = layers[at];
    el.style.zIndex = ++top;
    for (const x of [el, scan]) {
      x.classList.remove('wipe');
      void x.offsetWidth; // start the animation again
      x.classList.add('wipe');
    }
    scan.style.zIndex = top + 1;
    note.replaceChildren();
    if (el.dataset.method) note.append(Object.assign(document.createElement('b'), { textContent: el.dataset.method }));
    note.append(Object.assign(document.createElement('span'), { textContent: el.dataset.note }));
    [...tabs.children].forEach((t, k) => t.classList.toggle('on', k === at));
  };
  const stop = () => (clearInterval(timer), (timer = 0));
  layers.forEach((el, i) => {
    const li = document.createElement('li');
    li.textContent = el.dataset.label;
    li.addEventListener('click', () => (stop(), show(i)));
    tabs.append(li);
  });
  show(0);
  morphs.set(s, {
    start: () => (stop(), show(0), calm || (timer = setInterval(() => show(at + 1), 3200))),
    stop,
    step: d => (stop(), show(at + d)),
  });
}

// Numbers count up when their slide opens.
function countUp(s) {
  for (const el of s.querySelectorAll('[data-count]')) {
    const to = Number(el.dataset.count);
    const digits = Number(el.dataset.digits ?? 0);
    if (calm) continue;
    const t0 = performance.now();
    const tick = t => {
      const p = Math.min(1, (t - t0 - 500) / 900);
      el.textContent = (to * (p < 0 ? 0 : 1 - (1 - p) ** 3)).toFixed(digits);
      if (p < 1 && s.classList.contains('on')) requestAnimationFrame(tick);
      else el.textContent = to.toFixed(digits);
    };
    requestAnimationFrame(tick);
  }
}

function enter(i) {
  if (i === current) return;
  const old = slides[current];
  if (old) {
    old.classList.remove('on');
    old.querySelectorAll('video').forEach(v => v.pause());
    morphs.get(old)?.stop();
  }
  current = i;
  const s = slides[i];
  s.classList.add('on');
  s.querySelectorAll('video').forEach(v => v.play().catch(() => {}));
  morphs.get(s)?.start();
  countUp(s);
  [...dots.children].forEach((d, k) => d.toggleAttribute('aria-current', k === i));
  count.textContent = `${i + 1} / ${slides.length}`;
  bar.style.width = `${((i + 1) / slides.length) * 100}%`;
  document.body.classList.toggle('has-layers', morphs.has(s));
  history.replaceState(null, '', `#${i + 1}`);
}

let target = 0;
function go(i, smooth = !calm) {
  target = Math.max(0, Math.min(slides.length - 1, i));
  slides[target].scrollIntoView({ behavior: smooth ? 'smooth' : 'auto', block: 'start' });
}

const seen = new IntersectionObserver(
  entries => {
    for (const e of entries) if (e.isIntersecting) enter(slides.indexOf(e.target));
  },
  { root: deck, threshold: 0.6 },
);
slides.forEach(s => seen.observe(s));
// After a scroll by hand, the keys go on from the slide on screen.
deck.addEventListener('scrollend', () => {
  const mid = deck.scrollTop + deck.clientHeight / 2;
  target = slides.findLastIndex(s => s.offsetTop <= mid);
});

addEventListener('keydown', e => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const k = e.key.length === 1 ? e.key.toLowerCase() : e.key;
  const next = ['j', 'ArrowDown', 'PageDown', 'Enter'].includes(k) || (k === ' ' && !e.shiftKey);
  const prev = ['k', 'ArrowUp', 'PageUp', 'Backspace'].includes(k) || (k === ' ' && e.shiftKey);
  if (next) go(target + 1);
  else if (prev) go(target - 1);
  else if (k === 'Home') go(0);
  else if (k === 'End') go(slides.length - 1);
  else if (k === 'l' || k === 'ArrowRight') morphs.get(slides[current])?.step(1);
  else if (k === 'h' || k === 'ArrowLeft') morphs.get(slides[current])?.step(-1);
  else if (k === 't') {
    const dark = getComputedStyle(document.documentElement).colorScheme !== 'light';
    document.documentElement.dataset.theme = dark ? 'light' : 'dark';
  } else if (k === 'f')
    document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();
  else return;
  e.preventDefault();
});

const first = Number(location.hash.slice(1)) - 1;
if (first > 0 && first < slides.length) go(first, false);
else enter(0);
deck.focus({ preventScroll: true });
