/* Soundstage deck, second version: pass 2 runs the RGB + features dense head in every clip, and two
   pages set that head against an RGB-only head. Until the RGB-only head is trained its places are
   reserved: the pages read DECK.pass2 (media/data.js) and draw a placeholder where a value is null.
   Left and right arrows change the page, F toggles full screen. Nothing else.
   Every page draws tiles of one playing video (an atlas) into its canvases, so the passes of a
   shot stay on the same frame, and draws its overlays from the per-frame data in media/data.js. */
(() => {
  'use strict';
  const D = window.DECK, FPS = 30;
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
  const ease = t => 1 - Math.pow(1 - clamp(t), 3);
  const smooth = t => { t = clamp(t); return t * t * (3 - 2 * t); };
  const C = { ivory: '#f1ecdd', key: '#17d64a', tape: '#ff6a1a', ice: '#9fd8ff', ink: '#10110d' };
  const DISPLAY = '"Big Shoulders Display", sans-serif', MONO = '"DM Mono", monospace';

  // ------------------------------------------------------------ stage
  const stage = $('#stage');
  const fit = () => { stage.style.transform = `scale(${Math.min(innerWidth / 1920, innerHeight / 1080)}) translate(-50%, -50%)`; };
  addEventListener('resize', fit);
  fit();

  // ------------------------------------------------------------ one playing video, many canvases
  const pool = document.createElement('div');
  pool.style.cssText = 'position:absolute;left:0;top:0;width:2px;height:2px;overflow:hidden;opacity:.01;pointer-events:none';
  stage.appendChild(pool);

  class Atlas {
    constructor(src, loop = true) {
      const v = this.video = document.createElement('video');
      v.muted = true; v.loop = loop; v.playsInline = true; v.preload = 'auto';
      v.setAttribute('muted', ''); v.setAttribute('playsinline', '');
      v.src = src;
      pool.appendChild(v);
      this.draw = []; this.run = 0; this.frame = 0; this.playing = false;
    }
    on(fn) { this.draw.push(fn); return this; }
    end(fn) { this.video.addEventListener('ended', () => { if (this.playing) fn(); }); return this; }
    play() {
      const v = this.video, run = ++this.run;
      this.playing = true;
      try { v.currentTime = 0; } catch (e) { /* not ready yet: it starts at 0 anyway */ }
      const start = v.play();
      if (start) start.catch(() => {
        // sound without a key press first is refused: play it silent instead
        if (!v.muted && run === this.run) { v.muted = true; const again = v.play(); if (again) again.catch(() => {}); }
      });
      let seen = false;
      const tick = (now, meta) => {
        if (run !== this.run) return;
        seen = true;
        const t = meta ? meta.mediaTime : v.currentTime;
        this.frame = Math.max(0, Math.round(t * FPS));
        if (v.readyState >= 2) for (const fn of this.draw) fn(this.frame, v, performance.now() / 1000);
        next();
      };
      const next = () => (v.requestVideoFrameCallback && !this.poll ? v.requestVideoFrameCallback(tick) : requestAnimationFrame(() => tick()));
      next();
      // A browser that never presents frames of a video it does not show: fall back to polling.
      setTimeout(() => { if (run === this.run && !seen) { this.poll = true; next(); } }, 900);
    }
    stop() { this.run++; this.playing = false; this.video.pause(); }
  }

  // ------------------------------------------------------------ ground plane helpers
  const project = (H, X, Y) => {
    const w = H[2][0] * X + H[2][1] * Y + H[2][2];
    if (w < 1e-4) return null;
    return [(H[0][0] * X + H[0][1] * Y + H[0][2]) / w, (H[1][0] * X + H[1][1] * Y + H[1][2]) / w];
  };
  /* Stroke a polyline given in ground metres; k scales frame pixels to canvas pixels. */
  const groundLine = (g, H, pts, k, close) => {
    g.beginPath();
    let pen = false, any = false;
    for (const [X, Y] of pts) {
      const p = project(H, X, Y);
      if (!p || Math.abs(p[0]) > 6000 || Math.abs(p[1]) > 6000) { pen = false; continue; }
      if (pen) g.lineTo(p[0] * k, p[1] * k); else g.moveTo(p[0] * k, p[1] * k);
      pen = any = true;
    }
    if (close && any) g.closePath();
    return any;
  };
  const arc = (r, a0 = -84, a1 = 84, step = 4) => {
    const pts = [];
    for (let a = a0; a <= a1; a += step) pts.push([r * Math.sin(a * Math.PI / 180), r * Math.cos(a * Math.PI / 180)]);
    return pts;
  };
  const tapeLabel = (g, text, x, y, bg, size = 24) => {
    g.font = `800 ${size}px ${DISPLAY}`;
    const w = g.measureText(text.toUpperCase()).width + size * 1.1;
    g.fillStyle = bg; g.fillRect(x, y, w, size * 1.36);
    g.fillStyle = C.ink; g.textBaseline = 'middle'; g.fillText(text.toUpperCase(), x + size * .55, y + size * .74);
    return w;
  };

  // ------------------------------------------------------------ pages
  const ctl = {};
  const timers = new Set();
  const later = (ms, fn) => { const id = setTimeout(() => { timers.delete(id); fn(); }, ms); timers.add(id); };
  const clearTimers = () => { for (const id of timers) clearTimeout(id); timers.clear(); };

  /* 01 cover: green screen, iris from the feet, light sweep; the shots come in the order of the atlas */
  ctl['s-cover'] = (() => {
    const el = $('#s-cover'), g = $('canvas', el).getContext('2d');
    const A = new Atlas('media/cover.mp4');
    const shots = D.cover.shots, starts = [];
    shots.reduce((acc, s) => (starts.push(acc), acc + s.n), 0);
    const META = {
      studio_sphere: { scene: 'Softbox studio, Blender', actor: 'Sphere, flat lit', train: 'not in it', stamp: 'Never seen' },
      park_walk: { scene: 'Autumn park path, filmed', actor: 'Walker (a CARLA render)', train: 'not in it', stamp: 'Never seen' },
      town_sedan: { scene: 'Town02, CARLA', actor: 'Sedan', train: 'town held out whole', stamp: 'Held-out town' },
    };
    const GREEN = 34, IRIS = 30, SWEEP = 76, SWEEPN = 24;
    const phases = $$('.phases span', el), stamp = $('.stamp', el);
    let shown = -1, phase = -1;
    const tile = (v, sx, sy) => g.drawImage(v, sx, sy, 1280, 720, 0, 0, 1920, 1080);
    A.on((f, v) => {
      let si = shots.length - 1;
      while (si > 0 && f < starts[si]) si--;
      const k = f - starts[si], s = shots[si];
      const iris = reduced ? 1 : ease((k - GREEN) / IRIS), sweep = reduced ? 1 : smooth((k - SWEEP) / SWEEPN);
      tile(v, 0, 0);
      if (iris > 0) {
        const foot = s.foot[Math.min(k, s.foot.length - 1)] || [640, 520];
        const cx = foot[0] * 1.5, cy = (foot[1] - 70) * 1.5, r = 40 + iris * 2300;
        g.save(); g.beginPath(); g.arc(cx, cy, r, 0, 7); g.clip(); tile(v, 1280, 0); g.restore();
        if (iris < 1) {
          g.strokeStyle = `rgba(241,236,221,${.9 * (1 - iris)})`; g.lineWidth = 5;
          g.beginPath(); g.arc(cx, cy, r, 0, 7); g.stroke();
        }
      }
      if (sweep > 0) {
        const x = -360 + sweep * 2700;
        g.save(); g.beginPath(); g.moveTo(-10, 0); g.lineTo(x, 0); g.lineTo(x - 340, 1080); g.lineTo(-10, 1080); g.closePath(); g.clip();
        tile(v, 0, 720); g.restore();
        if (sweep < 1) {
          const grad = g.createLinearGradient(x - 200, 0, x + 30, 0);
          grad.addColorStop(0, 'rgba(255,214,170,0)'); grad.addColorStop(.85, 'rgba(255,214,170,.42)'); grad.addColorStop(1, 'rgba(255,214,170,0)');
          g.fillStyle = grad;
          g.beginPath(); g.moveTo(x - 200, 0); g.lineTo(x + 30, 0); g.lineTo(x - 310, 1080); g.lineTo(x - 540, 1080); g.closePath(); g.fill();
        }
      }
      const p = k < GREEN ? 0 : k < SWEEP ? 1 : 2;
      if (p !== phase) {
        phase = p;
        el.classList.toggle('green', p === 0);
        phases.forEach((n, i) => { n.classList.toggle('now', i === p); n.classList.toggle('lit', i < p); });
      }
      if (si !== shown) {
        shown = si;
        const m = META[s.name] || { scene: s.name, actor: '', train: '', stamp: '' };
        for (const key of ['scene', 'actor', 'train']) $(`[data-f=${key}]`, el).textContent = m[key];
        stamp.textContent = m.stamp;
        stamp.style.animation = 'none'; void stamp.offsetWidth; stamp.style.animation = '';
      }
    });
    return { enter() { shown = phase = -1; A.play(); }, leave() { A.stop(); } };
  })();

  /* the clip: media/opener.mp4 on a page of its own, full screen, with its own sound. It plays once and stops on
     its last frame. tools/set_opener.py swaps the file; length, size and shape are read from the video (a portrait
     clip is shown whole over a blurred copy). With no clip set the page is taken out of the deck. */
  (() => {
    const el = $('#s-clip'), CLIP = window.OPENER && window.OPENER.src ? window.OPENER : null;
    if (!CLIP) { el.remove(); return; }
    const g = $('canvas', el).getContext('2d');
    const V = new Atlas(CLIP.src, false);
    const black = () => { g.fillStyle = '#000'; g.fillRect(0, 0, 1920, 1080); };
    V.on((f, v) => {
      const vw = v.videoWidth, vh = v.videoHeight;
      if (!vw) return;
      const cover = Math.max(1920 / vw, 1080 / vh), whole = Math.min(1920 / vw, 1080 / vh);
      black();
      if (vw / vh >= 1.55) g.drawImage(v, (1920 - vw * cover) / 2, (1080 - vh * cover) / 2, vw * cover, vh * cover);
      else {
        const over = cover * 1.2;                                  // past the edges, so the blur never shows what is behind
        g.filter = 'blur(40px) brightness(.5)';
        g.drawImage(v, (1920 - vw * over) / 2, (1080 - vh * over) / 2, vw * over, vh * over);
        g.filter = 'none';
        g.drawImage(v, (1920 - vw * whole) / 2, (1080 - vh * whole) / 2, vw * whole, vh * whole);
      }
    });
    V.video.addEventListener('error', () => {
      black(); g.fillStyle = C.ivory; g.font = `500 28px ${MONO}`; g.textBaseline = 'middle';
      g.fillText(CLIP.src + ' could not be played', 64, 540);
    });
    ctl['s-clip'] = {
      enter() {
        black();
        V.video.muted = CLIP.sound === false;                      // sound needs a key press first; arriving by arrow is one
        later(reduced ? 0 : 380, () => V.play());                  // once the page wipe has passed
      },
      leave() { V.stop(); },
    };
  })();

  /* pipeline: a floor plan that stands up */
  ctl['s-pipe'] = (() => {
    const el = $('#s-pipe'), floor = $('.floor', el);
    const A = new Atlas('media/pipeline.mp4');
    $('.budget b', el).textContent = D.pass2.worker_ms.toFixed(1) + ' ms';
    // id, x, y of the base on the floor, width, tile (col, row[, w, h]; none: a sign without a monitor), class, title, line under it, order
    const NODES = [
      ['plate', 200, 290, 260, [2, 0], 'in', 'Background frame', '720p, clean', 0],
      ['jepa', 610, 290, 290, [0, 2], 'case', 'V-JEPA 2.1 ViT-B', 'pass 1: 24 x 42 tokens of the clean frame', 1],
      ['cam', 1010, 290, 260, [3, 3], '', 'Camera head', 'horizon, focal, height: the ground', 2],
      ['vis', 1310, 290, 260, [2, 1], '', 'Visibility head', 'what the scene hides', 3],
      ['sun', 1610, 290, 260, [2, 3], '', 'Sun + HDR head', '32 x 64 environment', 4],
      ['cut', 200, 690, 260, [3, 0], 'in', 'Cut-out + alpha', 'any actor', 2],
      ['rough', 1160, 690, 260, [3, 1], '', 'Place: rough composite', 'on the ground, through the matte', 5],
      ['dino', 1570, 690, 290, [1, 2], 'case', 'DINOv3 ViT-B/16', 'pass 2: tokens of the composite', 6],
      ['dec', 1410, 836, 330, null, 'box', 'Dense decoder', 'reads the frame + the features', 6.9],
      ['depth', 1130, 1100, 240, [2, 2], '', 'Depth', 'metres, at 720p', 7.3],
      ['norm', 1410, 1100, 240, [3, 2], '', 'Normals', 'same decoder', 7.6],
      ['base', 1690, 1100, 240, [0, 3], '', 'Base colour', '+ metallic, specular, roughness', 8],
      ['shadow', 2060, 1100, 250, [1, 3], '', 'Ground shadow', 'sun + depth + normals', 9],
      ['out', 2060, 700, 410, [0, 0, 960, 540], 'out', 'Relight + blend: 720p out', '', 10],
    ];
    // points on the floor, what runs in the cable (px pixels, ft features and readouts, ct cut-out, lt light,
    // both: pixels and features side by side, into and out of the dense decoder), order
    const CABLES = [
      [[[200, 290], [610, 290]], 'px', 0.5],
      [[[610, 290], [1610, 290]], 'ft', 1.6],
      [[[200, 690], [1160, 690]], 'ct', 3],
      [[[1010, 290], [1010, 480], [1110, 480], [1110, 690]], 'ft', 3.4],
      [[[1310, 290], [1310, 480], [1210, 480], [1210, 690]], 'ft', 3.8],
      [[[1160, 690], [1570, 690]], 'px', 5.5],
      [[[1570, 690], [1570, 836], [1410, 836]], 'ft', 6.4],          // the features of the composite
      [[[1160, 690], [1160, 836], [1410, 836]], 'px', 6.4],          // and the composite itself, past the encoder
      [[[1410, 836], [1410, 892], [1130, 892], [1130, 1100]], 'both', 7],
      [[[1410, 892], [1410, 1100]], 'both', 7.3],
      [[[1410, 892], [1690, 892], [1690, 1100]], 'both', 7.6],
      [[[1130, 1100], [2060, 1100]], 'ft', 8.4],
      [[[2060, 1100], [2060, 700]], 'px', 9.4],
      [[[1610, 290], [2060, 290], [2060, 700]], 'lt', 5],
    ];
    const ns = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(ns, 'svg');
    svg.setAttribute('class', 'cables'); svg.setAttribute('viewBox', '0 0 2300 1180');
    for (const [pts, kind, order] of CABLES) {
      const d = pts.map((p, i) => (i ? 'L' : 'M') + p.join(' ')).join(' ');
      const base = document.createElementNS(ns, 'path');
      base.setAttribute('d', d); base.setAttribute('class', 'cable'); base.setAttribute('pathLength', '1'); base.style.setProperty('--i', order);
      svg.append(base);
      (kind === 'both' ? ['px', 'ft alt'] : [kind]).forEach(k => {
        const flow = document.createElementNS(ns, 'path');
        flow.setAttribute('d', d); flow.setAttribute('class', 'flow ' + k);
        svg.append(flow);
      });
    }
    floor.appendChild(svg);
    for (const [text, x, y] of [['Pass 1: the clean frame', 360, 400], ['Pass 2: the rough composite', 240, 800]]) {
      const z = document.createElement('div');
      z.className = 'zone'; z.textContent = text; z.style.left = x + 'px'; z.style.top = y + 'px';
      floor.appendChild(z);
    }
    const screens = [];
    for (const [id, x, y, w, tile, cls, title, small, order] of NODES) {
      const n = document.createElement('div');
      n.className = 'node ' + cls; n.style.cssText = `left:${x}px;top:${y}px;width:${w}px;--i:${order}`;
      const inner = w - (cls === 'case' || cls === 'out' ? 10 : 0);
      const cv = tile ? document.createElement('canvas') : null;
      if (cv) { cv.width = inner; cv.height = Math.round(inner * 9 / 16); }
      const plate = document.createElement('div');
      plate.className = 'plate'; plate.textContent = title;
      if (small) { const s = document.createElement('small'); s.textContent = small; plate.appendChild(s); }
      if (cls === 'case') { const fz = document.createElement('span'); fz.className = 'frozen'; fz.textContent = 'Frozen'; n.appendChild(fz); }
      if (cv) n.append(cv);
      n.append(plate);
      floor.appendChild(n);
      if (cv) screens.push([cv.getContext('2d'), tile[0] * 480, tile[1] * 270, tile[2] || 480, tile[3] || 270, cv.width, cv.height]);
    }
    A.on((f, v) => { for (const [g, sx, sy, sw, sh, w, h] of screens) g.drawImage(v, sx, sy, sw, sh, 0, 0, w, h); });
    return {
      enter() { A.play(); later(reduced ? 50 : 4300, () => el.classList.add('up')); },
      leave() { A.stop(); el.classList.remove('up'); },
    };
  })();

  /* place: rings on the estimated ground, a compass under the actor, the trail */
  ctl['s-place'] = (() => {
    const el = $('#s-place');
    const A = new Atlas('media/place.mp4');
    const ctx = $$('canvas[data-c]', el).map(c => c.getContext('2d'));
    const SRC = [[0, 0, 1280, 720], [1280, 0, 640, 360], [1280, 360, 640, 360]];
    const caps = { w: $('.keys .w', el), a: $('.keys .a', el), s: $('.keys .s', el), d: $('.keys .d', el) };
    const DIR = { w: [0, 1], s: [0, -1], a: [-1, 0], d: [1, 0] };
    D.place.forEach((c, i) => {
      const cam = c.camera;
      $(`.read[data-r="${i}"]`, el).textContent =
        `Camera head: ${cam.height.toFixed(2)} m up, ${Math.round(cam.hfov)} deg wide, tilt ${cam.tilt > 0 ? 'down ' : 'up '}${Math.abs(cam.tilt).toFixed(0)} deg`;
    });
    const grid = [];
    for (let X = -10; X <= 10; X += 2) grid.push([[X, 0.7], [X, 3], [X, 8], [X, 16]]);
    function overlay(g, c, f, k, t, big) {
      const H = c.H, n = Math.min(f, c.frames - 1);
      g.lineCap = g.lineJoin = 'round';
      g.lineWidth = big ? 1.5 : 1; g.strokeStyle = 'rgba(159,216,255,.22)';
      for (const line of grid) if (groundLine(g, H, line, k)) g.stroke();
      for (let r = 2; r <= 16; r += 2) {
        g.lineWidth = big ? 2 : 1.3; g.strokeStyle = `rgba(159,216,255,${(.55 - r * .022).toFixed(3)})`;
        if (groundLine(g, H, arc(r), k)) g.stroke();
        if (big && r % 4 === 0 && r <= 12) {
          const p = project(H, 0.15, r);
          if (p) { g.font = `500 17px ${MONO}`; g.fillStyle = 'rgba(159,216,255,.95)'; g.textBaseline = 'bottom'; g.fillText(r + ' m', p[0] * k + 6, p[1] * k - 3); }
        }
      }
      if (!reduced) {                                           // a ping travelling out over the plane
        const r = ((t % 3.4) / 3.4) * 18 + .4;
        g.lineWidth = big ? 5 : 3; g.strokeStyle = `rgba(159,216,255,${.9 * (1 - r / 18.4)})`;
        if (groundLine(g, H, arc(r), k)) g.stroke();
      }
      const trail = [];
      for (let i = 0; i <= n; i += 2) trail.push(c.ground[i]);
      g.setLineDash(big ? [12, 9] : [7, 6]); g.lineWidth = big ? 4 : 2.5; g.strokeStyle = C.tape;
      if (trail.length > 1 && groundLine(g, H, trail, k)) g.stroke();
      g.setLineDash([]);
      const [X, Y] = c.ground[n], held = c.keys[n] || '';
      const ringPts = [];
      for (let a = 0; a < 360; a += 12) ringPts.push([X + .62 * Math.sin(a * Math.PI / 180), Y + .62 * Math.cos(a * Math.PI / 180)]);
      g.lineWidth = big ? 3 : 2; g.strokeStyle = 'rgba(241,236,221,.9)';
      if (groundLine(g, H, ringPts, k, true)) g.stroke();
      for (const key of 'wasd') {
        const [dx, dy] = DIR[key], on = held.includes(key);
        const a = on ? 1.75 : 1.3, b = .82, wd = on ? .34 : .24;
        const tri = [[X + dx * a, Y + dy * a], [X + dx * b - dy * wd, Y + dy * b + dx * wd], [X + dx * b + dy * wd, Y + dy * b - dx * wd]];
        if (groundLine(g, H, tri, k, true)) {
          g.fillStyle = on ? C.tape : 'rgba(241,236,221,.28)'; g.fill();
          g.lineWidth = 1.5; g.strokeStyle = on ? C.tape : 'rgba(241,236,221,.75)'; g.stroke();
        }
      }
      if (big) {
        const p = c.foot[n], dist = Math.hypot(X, Y);
        g.font = `500 17px ${MONO}`;
        const text = `${dist.toFixed(1)} m away   size x${c.scale[n].toFixed(2)}`;
        const w = g.measureText(text).width + 18, x = clamp(p[0] * k + 46, 8, 1280 - w - 8), y = clamp(p[1] * k + 16, 8, 720 - 36);
        g.fillStyle = 'rgba(11,12,10,.78)'; g.fillRect(x, y, w, 28);
        g.fillStyle = C.ivory; g.textBaseline = 'middle'; g.fillText(text, x + 9, y + 15);
      }
    }
    A.on((f, v, t) => {
      ctx.forEach((g, i) => {
        const [sx, sy, sw, sh] = SRC[i];
        g.drawImage(v, sx, sy, sw, sh, 0, 0, sw, sh);
        overlay(g, D.place[i], f, sw / 1280, t, i === 0);
      });
      const held = D.place[0].keys[Math.min(f, D.place[0].frames - 1)] || '';
      for (const key of 'wasd') caps[key].classList.toggle('held', held.includes(key));
    });
    return { enter() { A.play(); }, leave() { A.stop(); } };
  })();

  /* hide: three takes of the same frames */
  ctl['s-hide'] = (() => {
    const el = $('#s-hide');
    const TAKES = [['Take 1: pasted on top', 'bad', 0, 0], ['Take 2: visibility head on', '', 960, 0], ['Take 3: what it hid', 'xr', 0, 540]];
    const make = (name, src, matte) => {
      const A = new Atlas(src), cv = $(`canvas[data-c=${name}]`, el), g = cv.getContext('2d');
      const tag = $(`.take[data-t=${name}]`, el), rew = $('.rew', cv.parentNode);
      const mg = matte ? $('canvas[data-c=matte]', el).getContext('2d') : null;
      let take = 0, last = 0;
      const label = () => { tag.textContent = TAKES[take][0]; tag.className = 'take ' + TAKES[take][1] + (name === 'film' ? ' sm' : ''); };
      A.on((f, v) => {
        if (f < last - 5) {                                       // the clip wrapped: next take, after a short rewind
          take = (take + 1) % 3; label();
          if (!reduced) { rew.classList.remove('go'); void rew.offsetWidth; rew.classList.add('go'); }
        }
        last = f;
        g.drawImage(v, TAKES[take][2], TAKES[take][3], 960, 540, 0, 0, cv.width, cv.height);
        if (mg) mg.drawImage(v, 960, 540, 960, 540, 0, 0, 292, 164);
      });
      return { enter() { take = 0; last = 0; label(); A.play(); }, leave() { A.stop(); } };
    };
    const bench = make('bench', 'media/hide_bench.mp4', true), film = make('film', 'media/hide_film.mp4', false);
    return { enter() { bench.enter(); film.enter(); }, leave() { bench.leave(); film.leave(); } };
  })();

  /* light: paste and lit on one beat, with the probes the prediction implies */
  ctl['s-light'] = (() => {
    const el = $('#s-light');
    const A = new Atlas('media/light.mp4');
    const ctx = $$('canvas[data-c]', el).map(c => c.getContext('2d'));
    const off = $('.switch .off', el), lit = $('.switch .lit', el);
    const ON = 54;
    D.light.forEach((s, i) => {
      const box = $(`.probe[data-p="${i}"]`, el);
      const u = (s.azimuth_deg / 360 + .5) * 100, w = (90 - s.elevation_deg) / 180 * 100;
      box.innerHTML = `<img class="ball" src="media/probe_${s.name}_chrome.png" alt=""><img class="ball" src="media/probe_${s.name}_grey.png" alt="">` +
        `<div class="pano" style="background-image:url(media/pano_${s.name}.jpg)"><i style="left:${u.toFixed(1)}%;top:${w.toFixed(1)}%"></i></div>`;
      const side = s.azimuth_deg < 0 ? 'left' : 'right';
      $(`.cap[data-cap="${i}"]`, el).innerHTML =
        `Predicted key light <b>${Math.round(s.elevation_deg)} deg up, ${Math.abs(Math.round(s.azimuth_deg))} deg ${side}</b> / shadow <b>${s.shadow_strength.toFixed(2)}</b>`;
    });
    let state = null;
    A.on((f, v) => {
      const a = reduced ? 1 : smooth((f - ON) / 7), on = f >= ON;
      ctx.forEach((g, i) => {
        g.globalAlpha = 1; g.drawImage(v, 0, i * 540, 960, 540, 0, 0, 584, 328);
        if (a > 0) { g.globalAlpha = a; g.drawImage(v, 960, i * 540, 960, 540, 0, 0, 584, 328); g.globalAlpha = 1; }
      });
      if (on !== state) { state = on; off.classList.toggle('is', !on); lit.classList.toggle('is', on); }
    });
    return { enter() { state = null; A.play(); }, leave() { A.stop(); } };
  })();

  /* surfaces: slanted bands of four readings slide over one playing frame */
  ctl['s-surf'] = (() => {
    const el = $('#s-surf'), g = $('.shot canvas', el).getContext('2d');
    const A = new Atlas('media/surfaces.mp4');
    const PASS = [['Rough composite', 0, 0, C.ivory], ['Depth', 1280, 0, C.ice], ['Normals', 0, 720, C.ivory], ['Base colour', 1280, 720, C.ivory]];
    const BW = 470, SLANT = 150, SPEED = 64;
    let t0 = 0;
    A.on((f, v, t) => {
      const o = reduced ? 0 : (t - t0) * SPEED, shift = Math.floor(o / BW), frac = o - shift * BW;
      for (let j = -1; j < 5; j++) {
        const x = j * BW + frac - BW * .5, p = PASS[(((j - shift) % 4) + 4) % 4];
        g.save();
        g.beginPath(); g.moveTo(x + SLANT, 0); g.lineTo(x + BW + SLANT, 0); g.lineTo(x + BW, 720); g.lineTo(x, 720); g.closePath(); g.clip();
        g.drawImage(v, p[1], p[2], 1280, 720, 0, 0, 1280, 720);
        g.restore();
        g.strokeStyle = 'rgba(241,236,221,.9)'; g.lineWidth = 3;
        g.beginPath(); g.moveTo(x + SLANT, 0); g.lineTo(x, 720); g.stroke();
        const lx = x + SLANT + 18;
        if (lx > -160 && lx < 1180) tapeLabel(g, p[0], Math.max(12, lx), 18, p[3], 26);
      }
    });
    return { enter() { t0 = performance.now() / 1000; A.play(); }, leave() { A.stop(); } };
  })();

  /* track: the head's ground plane carried through the supplied poses, redrawn every frame */
  ctl['s-track'] = (() => {
    const el = $('#s-track'), g = $('.shot canvas', el).getContext('2d'), read = $('.read', el);
    const A = new Atlas('media/track.mp4'), T = D.track;
    const lines = [];
    for (let X = -8; X <= 8; X++) { const l = []; for (let Y = -6; Y <= 70; Y += 2) l.push([X, Y]); lines.push([l, X % 4 === 0]); }
    for (let Y = -6; Y <= 70; Y++) { const l = []; for (let X = -8; X <= 8; X += 2) l.push([X, Y]); lines.push([l, Y % 4 === 0]); }
    let lastRead = -1;
    A.on((f, v, t) => {
      const n = Math.min(f, T.frames - 1), H = T.H[n], [X, Y] = T.ground[n];
      g.drawImage(v, 0, 0);
      g.lineCap = g.lineJoin = 'round';
      for (const [l, strong] of lines) {
        g.lineWidth = strong ? 2.2 : 1.1; g.strokeStyle = strong ? 'rgba(159,216,255,.62)' : 'rgba(159,216,255,.3)';
        if (groundLine(g, H, l, 1)) g.stroke();
      }
      const x0 = Math.floor(X), y0 = Math.floor(Y);
      if (groundLine(g, H, [[x0, y0], [x0 + 1, y0], [x0 + 1, y0 + 1], [x0, y0 + 1]], 1, true)) {
        g.fillStyle = `rgba(23,214,74,${.3 + .14 * Math.sin(t * 4)})`; g.fill();
        g.lineWidth = 3; g.strokeStyle = C.key; g.stroke();
      }
      const p = project(H, X, Y);
      if (p) {
        g.strokeStyle = C.tape; g.lineWidth = 3;
        g.beginPath(); g.moveTo(p[0] - 150, p[1] - 150); g.lineTo(p[0] - 60, p[1] - 12); g.stroke();
        tapeLabel(g, 'World anchor', p[0] - 300, p[1] - 180, C.tape, 24);
      }
      if (n !== lastRead && n % 3 === 0) {
        lastRead = n;
        read.innerHTML = `Pose <b>${String(n + 1).padStart(3, '0')} / ${T.frames}</b> supplied<br>Anchor <b>X ${X >= 0 ? '+' : ''}${X.toFixed(2)} m, Y ${Y.toFixed(2)} m</b><br>` +
          `Head's plane <b>${T.camera.height.toFixed(2)} m under the lens</b><br>Grid <b>1 m</b>, bold every <b>4 m</b>`;
      }
    });
    return { enter() { lastRead = -1; A.play(); }, leave() { A.stop(); } };
  })();

  /* features: the same frame under the RGB-only head (left) and the RGB + features head (right), split, with a
     loupe on each side. While the RGB-only head has no frames its side is a green screen: nothing keyed in yet. */
  ctl['s-feat'] = (() => {
    const el = $('#s-feat');
    const A = new Atlas('media/features.mp4');
    const g = $('canvas[data-c=split]', el).getContext('2d'), gi = $('canvas[data-c=in]', el).getContext('2d'), gt = $('canvas[data-c=tok]', el).getContext('2d');
    const lr = $('.loupe.r canvas', el).getContext('2d'), lf = $('.loupe.f canvas', el).getContext('2d');
    const mode = $('.mode', el), tabs = $$('[data-clip]', el);
    // what the loupes look at, in the 960 x 540 tile: the walkers on the path, the wall and shelf, the car
    const SPOT = [[516, 362], [150, 230], [112, 262]], N = 150, W = 1312, Hh = 738;
    const waiting = !D.pass2.rgb_only.frames;
    el.classList.toggle('waiting', waiting);
    $('[data-note]', el).innerHTML = waiting
      ? '<b>Left of the divider is reserved.</b> The RGB-only head is still training; its normals and depth of these same frames are keyed in there. Right of it: the RGB + features head, the one pass 2 runs on every page of this deck.'
      : '<b>Same spot under both loupes.</b> Left, the frame alone: surfaces break up along texture and brightness, and depth loses the layout of the scene. Right, the same decoder with the frozen features: ground, walls and things come apart.';
    const GREEN = '#17d64a', DARK = 'rgba(6, 62, 24, .8)';
    /* The reserved side: a green screen with tracking crosses, a lamp, and what is to come. Drawn every frame
       (it is cheap), so the type is set in the deck's fonts once they have loaded. */
    const reserved = (c, w, h, t, what) => {
      c.fillStyle = GREEN; c.fillRect(0, 0, w, h);
      const shade = c.createRadialGradient(w * .5, h * .5, h * .2, w * .5, h * .5, w * .75);
      shade.addColorStop(0, 'rgba(0, 40, 12, 0)'); shade.addColorStop(1, 'rgba(0, 40, 12, .42)');
      c.fillStyle = shade; c.fillRect(0, 0, w, h);
      c.strokeStyle = DARK; c.lineWidth = 3; c.lineCap = 'butt';
      if (!what) return;                                          // the loupe: the screen alone
      for (let y = 92; y < h; y += 184) for (let x = 92; x < w; x += 184) {
        if (x < 400 && y > 280 && y < 530) continue;              // none behind the sign
        c.beginPath(); c.moveTo(x - 12, y); c.lineTo(x + 12, y); c.moveTo(x, y - 12); c.lineTo(x, y + 12); c.stroke();
      }
      const x0 = 38;
      c.textBaseline = 'alphabetic'; c.fillStyle = C.ink;
      c.fillStyle = `rgba(255, 106, 26, ${reduced || Math.sin(t * 4.2) > -.2 ? 1 : .22})`;     // the lamp
      c.beginPath(); c.arc(x0 + 10, 300, 10, 0, 7); c.fill();
      c.strokeStyle = C.ink; c.lineWidth = 2.5; c.stroke();
      c.fillStyle = C.ink;
      c.font = `500 19px ${MONO}`; c.fillText('IN TRAINING', x0 + 32, 307);
      c.font = `800 58px "Big Shoulders Stencil Display", ${DISPLAY}`; c.fillText('RGB-ONLY HEAD', x0 - 2, 376);
      c.font = `900 40px ${DISPLAY}`; c.fillText('NO FRAMES YET', x0 - 1, 422);
      c.font = `400 17px ${MONO}`;                                                          // all of it above the loupe, left of the sweep
      ['The same decoder, no encoder,', 'the same CARLA frames.', 'Its ' + what + ' is keyed in here.'].forEach((line, i) => c.fillText(line, x0, 462 + i * 25));
    };
    let clip = -1, shownMode = '';
    A.on((f, v, t) => {
      const ci = Math.min(2, Math.floor(f / N)), k = f - ci * N, depth = k >= N / 2, sy = depth ? 540 : 0;
      const x = reduced ? W / 2 : W * (.5 + .2 * Math.sin(t * .85));
      const [px, py] = SPOT[ci], s = W / 960;
      if (waiting) {
        g.save(); g.beginPath(); g.rect(0, 0, x, Hh); g.clip();
        reserved(g, W, Hh, t, depth ? 'depth' : 'normals');
        g.restore();
      } else g.drawImage(v, 960, sy, 960 * x / W, 540, 0, 0, x, Hh);
      g.drawImage(v, 1920 + 960 * x / W, sy, 960 * (1 - x / W), 540, x, 0, W - x, Hh);
      g.fillStyle = C.ivory; g.fillRect(x - 2, 0, 4, Hh);
      g.beginPath(); g.arc(x, Hh / 2, 20, 0, 7); g.fill();
      g.fillStyle = C.ink; g.beginPath(); g.moveTo(x - 12, Hh / 2); g.lineTo(x - 4, Hh / 2 - 7); g.lineTo(x - 4, Hh / 2 + 7); g.fill();
      g.beginPath(); g.moveTo(x + 12, Hh / 2); g.lineTo(x + 4, Hh / 2 - 7); g.lineTo(x + 4, Hh / 2 + 7); g.fill();
      g.setLineDash([7, 6]); g.lineWidth = 2.5; g.strokeStyle = waiting && px * s < x ? C.ink : C.ivory;
      g.beginPath(); g.arc(px * s, py * s, 52 * s, 0, 7); g.stroke(); g.setLineDash([]);
      gi.drawImage(v, 0, 0, 960, 540, 0, 0, 416, 234);
      gt.drawImage(v, 0, 540, 960, 540, 0, 0, 416, 234);
      if (waiting) {
        reserved(lr, 250, 250, t, '');
        lr.fillStyle = C.ink; lr.textAlign = 'center';
        lr.font = `800 30px "Big Shoulders Stencil Display", ${DISPLAY}`; lr.fillText('RESERVED', 125, 120);
        lr.font = `400 14px ${MONO}`; lr.fillText('RGB-only head', 125, 146); lr.fillText('in training', 125, 165);
        lr.textAlign = 'left';
      } else lr.drawImage(v, 960 + px - 52, sy + py - 52, 104, 104, 0, 0, 250, 250);
      lf.drawImage(v, 1920 + px - 52, sy + py - 52, 104, 104, 0, 0, 250, 250);
      const m = depth ? 'Depth' : 'Normals';
      if (m !== shownMode) { shownMode = m; mode.textContent = m; }
      if (ci !== clip) { clip = ci; tabs.forEach((n, i) => n.classList.toggle('org', i === ci)); }
    });
    return { enter() { clip = -1; shownMode = ''; A.play(); }, leave() { A.stop(); } };
  })();

  /* numbers: the RGB-only head against the RGB + features head, nothing else. Every figure comes from DECK.pass2
     (the evaluation files, read by tools/build_media.py); where the RGB-only head has none yet, its place is kept. */
  ctl['s-num'] = (() => {
    const el = $('#s-num'), chart = $('.chart', el), P = D.pass2, run = P.rgb_only.run;
    const worst = Math.max(...P.sets.flatMap(s => [s.rgb_features.depth, s.rgb_only ? s.rgb_only.depth : 0]));
    const MAX = Math.max(10, 2 * Math.ceil(worst / .93 / 2));     // an even number of metres, with room for the value after the longest bar
    let html = '', i = 0;
    const row = s => {
      const d = (0.5 + i++ * 0.28).toFixed(2), a = s.rgb_only, b = s.rgb_features;
      let top, chg;
      if (a) {
        const change = (b.depth / a.depth - 1) * 100, better = change < 0;
        top = `<div class="bar rgb" data-w="${a.depth / MAX * 100}" style="--d:${d}s"><span>${a.depth.toFixed(2)} m</span></div>`;
        chg = `<div class="chg ${better ? '' : 'worse'}" style="--d:${d}s"><small>${better ? 'error down' : 'error up'}</small>${better ? '-' : '+'}${Math.abs(change).toFixed(1)} %</div>`;
      } else {
        top = `<div class="bar rgb wait" style="--d:${d}s"><span>RGB only: in training</span></div>`;
        chg = `<div class="chg wait" style="--d:${d}s"><small>change</small>pending</div>`;
      }
      return `<div class="row"><div class="name">${s.name}<small>${s.what}</small></div><div class="bars">${top}` +
        `<div class="bar rgbf" data-w="${b.depth / MAX * 100}" style="--d:${(+d + .12).toFixed(2)}s"><span>${b.depth.toFixed(2)} m</span></div></div>${chg}</div>`;
    };
    html += '<div class="zone">At home: the training domain</div>' + P.sets.filter(s => s.home).map(row).join('');
    html += '<div class="zone away">Away: never seen in training</div>' + P.sets.filter(s => !s.home).map(row).join('');
    html += '<div class="axis">' + Array.from({ length: MAX / 2 + 1 }, (_, k) => `<span>${k * 2}${k * 2 === MAX ? ' m' : ''}</span>`).join('') + '</div>';
    chart.innerHTML = html;
    $('.normals', el).innerHTML = P.sets.map(s => s.rgb_features.normals == null
      ? `<tr><td>${s.name}</td><td class="r" colspan="2">no normals to compare with</td></tr>`
      : `<tr><td>${s.name}</td>` + (s.rgb_only ? `<td class="r"><i></i>${s.rgb_only.normals.toFixed(2)}</td>` : '<td class="r wait"><i></i>pending</td>') +
        `<td class="f"><i></i>${s.rgb_features.normals.toFixed(2)}</td></tr>`).join('');
    const millions = n => (n / 1e6).toFixed(2);
    $('.pair', el).innerHTML =
      (P.parameters.rgb_only
        ? `<div class="tile"><div class="k"><i class="r"></i>RGB only</div><div class="v"><span data-count="${millions(P.parameters.rgb_only)}">0.00</span><small>M</small></div><div class="w">trainable parameters; reads the frame</div></div>`
        : '<div class="tile wait"><div class="k"><i class="r"></i>RGB only</div><div class="v">In training</div><div class="w">the same decoder, the encoder input taken out</div></div>') +
      `<div class="tile"><div class="k"><i class="f"></i>RGB + features</div><div class="v"><span data-count="${millions(P.parameters.rgb_features)}">0.00</span><small>M</small></div><div class="w">trainable parameters; reads the frame and the DINOv3 tokens</div></div>`;
    $('[data-note]', el).innerHTML = 'Ground truth 0.5 to 100 m, no scale fitting. KITTI drives 0005 + 0014, TartanGround Downtown + ModularNeighborhood, DIODE validation, CARLA held-out split. ' +
      `RGB + features: ${P.sources.rgb_features.join(', ')}. ` +
      (run ? `RGB only: ${P.sources.rgb_only.join(', ')}.` : `<b>RGB only: still training on ${P.rgb_only.asof}. Its bars, its normals and the change are reserved.</b>`);
    // one sentence of result, counted from the data: on how many sets the features lower the depth error, and by how much
    const both = P.sets.filter(s => s.rgb_only), gains = both.map(s => (1 - s.rgb_features.depth / s.rgb_only.depth) * 100).filter(v => v > 0);
    $('[data-summary]', el).textContent = !both.length ? '' : !gains.length ? 'Depth error is not lower on any set.'
      : `Depth error with the features: lower on ${gains.length === both.length ? 'all ' + both.length : gains.length + ' of ' + both.length} sets, by ${Math.round(Math.min(...gains))} to ${Math.round(Math.max(...gains))} %.`;
    const bars = $$('.bar[data-w]', el), counts = $$('[data-count]', el);
    return {
      enter() {
        requestAnimationFrame(() => requestAnimationFrame(() => bars.forEach(b => { b.style.width = b.dataset.w + '%'; })));
        const t0 = performance.now();
        const step = () => {
          const a = reduced ? 1 : ease((performance.now() - t0 - 1600) / 1100);
          counts.forEach(n => { n.textContent = (+n.dataset.count * a).toFixed(2); });
          if (a < 1 && el.classList.contains('current')) requestAnimationFrame(step);
        };
        step();
      },
      leave() { bars.forEach(b => { b.style.transition = 'none'; b.style.width = '0'; void b.offsetWidth; b.style.transition = ''; }); },
    };
  })();

  /* finale: five cut-outs across, four unseen scenes down, keyed in tile by tile */
  ctl['s-wall'] = (() => {
    const el = $('#s-wall'), g = $('.shot canvas', el).getContext('2d'), rows = $('.rows', el);
    const A = new Atlas('media/wall.mp4');
    const TW = 336, TH = 190, X0 = 226, Y0 = 122, K = 1664 / 1680;
    const ROWS = [['The cut-outs', 'as they arrive', ''], ['Filmed park', 'never seen', 'org'], ['Blender park', 'never seen', 'org'],
      ['Blender studio', 'never seen', 'org'], ['Town02, CARLA', 'held-out town', 'org']];
    const COLS = ['Walker', 'Sedan', 'Bin', 'Sphere', 'Striped box'];
    let html = '';
    ROWS.forEach(([name, what], r) => {
      html += `<div class="rowtag rise" style="top:${Y0 + r * TH * K + 58}px;--d:${.3 + r * .12}s">${name}<small>${what}</small></div>`;
    });
    COLS.forEach((name, c) => {
      html += `<div class="tape sm coltag" style="left:${X0 + c * TW * K + 10}px;top:${Y0 + 10}px;--d:${.5 + c * .1}s;--r:${c % 2 ? 1 : -1}deg">${name}</div>`;
    });
    rows.innerHTML = html;
    let t0 = 0;
    A.on((f, v, t) => {
      g.drawImage(v, 0, 0);
      const dt = t - t0;
      for (let r = 0; r < 5; r++) for (let c = 0; c < 5; c++) {
        const a = reduced ? 1 : clamp((dt - .5 - (r * 5 + c) * .075) / .22);
        if (a >= 1) continue;
        g.fillStyle = C.key; g.fillRect(c * TW + TW * a, r * TH, TW * (1 - a) + 1, TH);
      }
      g.strokeStyle = '#0b0c0a'; g.lineWidth = 6;
      for (let c = 1; c < 5; c++) { g.beginPath(); g.moveTo(c * TW, 0); g.lineTo(c * TW, 950); g.stroke(); }
      for (let r = 1; r < 5; r++) { g.beginPath(); g.moveTo(0, r * TH); g.lineTo(1680, r * TH); g.stroke(); }
    });
    return { enter() { t0 = performance.now() / 1000; A.play(); }, leave() { A.stop(); } };
  })();

  // ------------------------------------------------------------ pages in order, keys, the wipe
  const slides = $$('.slide'), wipe = $('#wipe');
  // Page and stage numbers follow the order of the sections. A section marked data-uncounted (the blank title
  // page, the closing page) has no number and is left out of the total.
  const counted = slides.filter(el => !el.hasAttribute('data-uncounted'));
  const numbers = slides.map(el => counted.indexOf(el) + 1);    // 0: not counted
  const two = n => String(n).padStart(2, '0');
  slides.forEach((el, i) => {
    if (!numbers[i]) return;
    const no = two(numbers[i]), tag = $('.no', el), foot = $('.foot span:last-child', el);
    if (tag) tag.textContent = tag.textContent.replace(/STAGE \d+/, 'STAGE ' + no);
    if (foot) foot.textContent = `${no} / ${two(counted.length)}`;
  });
  // index.html#4 opens the page numbered 4; a page without a number goes by its name (#title, #demo).
  const hashOf = i => (numbers[i] ? String(numbers[i]) : slides[i].id.replace(/^s-/, ''));
  const fromHash = h => {
    const n = parseInt(h, 10);
    if (n >= 1) return slides.indexOf(counted[Math.min(n, counted.length) - 1]);
    return Math.max(0, slides.findIndex(el => el.id === 's-' + h));
  };
  let cur = -1, target = -1, timer = 0;
  const swap = i => {
    if (cur >= 0) { const old = slides[cur]; old.classList.remove('current', 'on'); clearTimers(); const c = ctl[old.id]; if (c) c.leave(); }
    cur = i;
    const el = slides[cur];
    el.classList.add('current'); void el.offsetWidth; el.classList.add('on');
    const c = ctl[el.id]; if (c) c.enter();
    history.replaceState(null, '', '#' + hashOf(cur));
    document.title = numbers[cur] ? `Soundstage, RGB + features ${two(numbers[cur])} / ${counted.length}` : 'Soundstage, RGB + features';
  };
  const go = (i, dir) => {
    if (i < 0 || i >= slides.length || i === target) return;
    clearTimeout(timer);
    if (cur !== target && target >= 0) swap(target);          // a wipe was under way: land it now
    target = i;
    wipe.classList.remove('run', 'back');
    if (cur < 0 || reduced) { swap(i); return; }
    void wipe.offsetWidth;
    wipe.classList.add('run'); if (dir < 0) wipe.classList.add('back');
    timer = setTimeout(() => swap(i), 290);                   // the page changes behind the green
  };
  addEventListener('keydown', e => {
    if (e.altKey || e.ctrlKey || e.metaKey) return;
    if (e.key === 'ArrowRight') { e.preventDefault(); go(target + 1, 1); }
    else if (e.key === 'ArrowLeft') { e.preventDefault(); go(target - 1, -1); }
    else if (e.key === 'f' || e.key === 'F') {
      if (document.fullscreenElement) document.exitFullscreen();
      else document.documentElement.requestFullscreen().catch(() => {});
    }
  });
  let idle = 0;                                                // the pointer gets out of the picture when it rests
  const rest = () => { document.body.classList.remove('idle'); clearTimeout(idle); idle = setTimeout(() => document.body.classList.add('idle'), 1800); };
  addEventListener('mousemove', rest);
  rest();
  const first = fromHash(location.hash.slice(1));
  const begin = () => go(first, 1);
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(begin); else begin();
  window.__deck = { get page() { return cur; }, count: slides.length, numbers, pages: counted.length };   // read by the automated check
})();
