// The live page: one WebGL 2 fragment shader draws the background from the background clip's atlas video
// (the only clock) and the object and its shadow from the object clip's sheet of pictures.
const params = new URLSearchParams(location.search);
const overlay = document.getElementById('overlay');
let errorText = '';
const fail = msg => { errorText = `Error: ${msg}\n`; overlay.hidden = false; overlay.textContent = errorText; };
addEventListener('error', e => fail(e.message));
addEventListener('unhandledrejection', e => fail(e.reason?.message ?? e.reason));

async function getJson(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status} ${r.statusText}`);
  try { return await r.json(); } catch (e) { throw new Error(`${url}: ${e.message}`); }
}

async function getOptionalJson(url) {  // null when the file does not exist
  const r = await fetch(url);
  return r.status === 404 ? null : getJson(url);
}

async function getBlob(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status} ${r.statusText}`);
  return r.blob();
}

const CLIPS = await getJson('clips.json');  // clip names, written by hand
const SPEED = 2;  // m/s
const LIMITS = { x: [-6, 6], z: [4, 30] };

const state = { x: 0, z: 8, clock: 0 };  // clock: seconds of video time seen so far
window.state = state;
let bg = null, obj = null;  // the loaded background and object, see loadBackground and loadObject

// Projection of a world point to a pixel (u right, v down) with the background's camera, the same formula the shader inverts.
window.project = (X, Y, Z) => {
  const cam = bg.clip.camera, theta = cam.theta_deg * Math.PI / 180;
  const yc = (cam.h - Y) * Math.cos(theta) - Z * Math.sin(theta);
  const zc = (cam.h - Y) * Math.sin(theta) + Z * Math.cos(theta);
  return [cam.cx + cam.f * X / zc, cam.cy + cam.f * yc / zc];
};

const FRAG = `#version 300 es
precision highp float;
uniform sampler2D atlas, sheet;
uniform vec2 atlasSize, sheetSize;
uniform vec4 bgRect, codeRect, objRect;               // [x, y, width, height] in atlas or sheet pixels, y down
uniform float f, h, cosT, sinT, ppm;
uniform vec2 c, foot, pos;                            // foot: tile foot pixel; pos: object (X, Z)
uniform vec3 shadowRatio;
uniform mat2 sunCard;                                 // columns p and (sx, sz): ground offset from the foot = a*p + y*(sx, sz)
uniform bool showObject, showShadow, showCode;
out vec4 outColor;

// Bilinear lookup inside one atlas rectangle, clamped so the filter never reads across its border.
vec4 atlasAt(vec4 rect, vec2 p) {
  p = clamp(p, vec2(0.5), rect.zw - 0.5);
  return texture(atlas, (rect.xy + p) / atlasSize);
}

// Object (premultiplied colour, alpha) at card point (a, y) in metres; zero outside the tile.
vec4 objectAt(vec2 ay) {
  vec2 t = vec2(foot.x + ay.x * ppm, foot.y - ay.y * ppm);
  if (ay.y < 0.0 || any(lessThan(t, vec2(0.0))) || any(greaterThan(t, objRect.zw))) return vec4(0.0);
  t = clamp(t, vec2(0.5), objRect.zw - 0.5);
  return texture(sheet, (objRect.xy + t) / sheetSize);
}

void main() {
  vec2 px = vec2(gl_FragCoord.x, bgRect.w - gl_FragCoord.y);  // picture pixel, v down
  if (showCode) { outColor = atlasAt(codeRect, px); return; }
  vec3 bg = atlasAt(bgRect, px).rgb;
  if (!showObject) { outColor = vec4(bg, 1.0); return; }

  // Ray through the pixel: X = t*p, h - Y = t*down, Z = t*fwd.
  float p = (px.x - c.x) / f, q = (px.y - c.y) / f;
  float down = q * cosT + sinT, fwd = cosT - q * sinT;

  if (showShadow && down > 0.0) {  // the pixel shows the ground at (gx, gz)
    float t = h / down;
    vec2 ay = inverse(sunCard) * (vec2(t * p, t * fwd) - pos);  // the shadow's card faces the sun
    float a = ay.x, y = ay.y;
    float d = 2.0 / ppm + 0.01 * max(y, 0.0), s = 0.0;  // soft edge: 3 x 3 samples, spread grows with height (0.01 tuned)
    for (int i = -1; i <= 1; i++)
      for (int j = -1; j <= 1; j++) s += objectAt(vec2(a, y) + d * vec2(i, j)).a;
    bg *= mix(vec3(1.0), shadowRatio, s / 9.0);
  }

  float t = pos.y / fwd;  // hit the card plane Z = pos.y
  vec4 o = objectAt(vec2(t * p - pos.x, h - t * down));
  // shortcut: blends sRGB values, not linear light; upgrade when edges or shadows look too dark.
  outColor = vec4(o.rgb + (1.0 - o.a) * bg, 1.0);  // colour is premultiplied already
}`;

const canvas = document.getElementById('view');
const gl = canvas.getContext('webgl2', { preserveDrawingBuffer: true });

const prog = gl.createProgram();
for (const [type, src] of [[gl.VERTEX_SHADER, `#version 300 es
void main() { gl_Position = vec4(vec2(gl_VertexID & 1, gl_VertexID >> 1) * 4.0 - 1.0, 0.0, 1.0); }`],
                           [gl.FRAGMENT_SHADER, FRAG]]) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  gl.attachShader(prog, s);
}
gl.linkProgram(prog);
if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
gl.useProgram(prog);

const u = name => gl.getUniformLocation(prog, name);
gl.uniform1i(u('atlas'), 0);
gl.uniform1i(u('sheet'), 1);
gl.uniform1i(u('showObject'), params.has('noobject') ? 0 : 1);

function newTexture(unit) {
  const tex = gl.createTexture();
  gl.activeTexture(gl.TEXTURE0 + unit);
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  return tex;
}
newTexture(0);  // the atlas video frame, uploaded on every frame

// The object: its sheet in a texture, and its size and foot point. Everything about the object comes from its own clip.
async function loadObject(name) {
  const dir = `../data/clips/${name}/`;
  const clip = await getJson(dir + 'clip.json');
  if (!clip.object_sheet) throw new Error(`${name} has no object_sheet entry: run tools/make_sheet.py`);
  // 'none': the PNG's values arrive untouched, so the premultiplied colour and the alpha stay exact.
  const bitmap = await createImageBitmap(await getBlob(dir + 'object_sheet.png'),
                                         { premultiplyAlpha: 'none', colorSpaceConversion: 'none' });
  // shortcut: the whole loop is one texture, fine for tens of 512 px frames; a long object video needs a video or a texture array.
  const tex = newTexture(1);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, bitmap);
  bitmap.close();
  if (obj) gl.deleteTexture(obj.tex);
  obj = { name, clip, tex, sheet: clip.object_sheet };
  gl.uniform2f(u('sheetSize'), obj.sheet.columns * obj.sheet.tile, obj.sheet.rows * obj.sheet.tile);
  gl.uniform1f(u('ppm'), clip.tile.px_per_m);
  gl.uniform2fv(u('foot'), clip.tile.foot);
}

// The background: its atlas video, camera, sun, walk and shadow darkness. Everything about the scene comes from here.
let video = null, frameHandle = null;
async function loadBackground(name) {
  const dir = `../data/clips/${name}/`;
  const clip = await getJson(dir + 'clip.json');
  const track = (await getOptionalJson(dir + 'track.json'))?.frames ?? null;  // only the benchmark and the capture replay it
  const settings = await getOptionalJson(`clips/${name}.json`);  // shadow: shadow-to-lit brightness ratio per channel, from tools/shadow_ratio.py
  const noShadow = clip.sun ? (settings ? '' : `no shadow: web/clips/${name}.json is missing`) : 'no shadow: the clip has no sun';
  // shortcut: the whole atlas is fetched into memory (python's http.server has no Range requests, Chrome cannot seek without them); upgrade for clips of more than a few hundred MB.
  const src = URL.createObjectURL(await getBlob(dir + 'atlas.mp4'));

  if (video) {
    video.cancelVideoFrameCallback(frameHandle);
    video.pause();
    URL.revokeObjectURL(video.src);
    video.removeAttribute('src');
    video.load();  // releases the decoder
  }
  video = document.createElement('video');
  video.src = src;
  video.muted = true;
  video.loop = true;
  video.playsInline = true;
  bg = { name, clip, track, settings, noShadow };
  lastMediaTime = lastNow = lastIndex = null;

  const cam = clip.camera, theta = cam.theta_deg * Math.PI / 180, A = clip.atlas;
  canvas.width = clip.width;
  canvas.height = clip.height;
  gl.viewport(0, 0, clip.width, clip.height);
  gl.uniform2f(u('atlasSize'), A.width, A.height);
  gl.uniform4fv(u('bgRect'), A.background);
  gl.uniform4fv(u('codeRect'), A.frame_code);
  gl.uniform1f(u('f'), cam.f);
  gl.uniform1f(u('h'), cam.h);
  gl.uniform1f(u('cosT'), Math.cos(theta));
  gl.uniform1f(u('sinT'), Math.sin(theta));
  gl.uniform2f(u('c'), cam.cx, cam.cy);
  gl.uniform1i(u('showShadow'), noShadow ? 0 : 1);
  if (!noShadow) {
    const [dx, dy, dz] = clip.sun;
    // p: horizontal unit vector at a right angle to the sun, with positive X so the picture is not mirrored.
    const sunLen = Math.hypot(dx, dz);
    gl.uniformMatrix2fv(u('sunCard'), false, [-dz / sunLen, dx / sunLen, -dx / dy, -dz / dy]);
    gl.uniform3fv(u('shadowRatio'), settings.shadow);
  }
}

// Switches run one after another, so ten quick key presses cannot load two clips at once.
// `wanted` is the last requested pair, so each press moves on from it, not from the pair still loading.
let switching = Promise.resolve(), wanted = null;
const objSelect = document.getElementById('obj'), bgSelect = document.getElementById('bg');
for (const sel of [objSelect, bgSelect]) sel.innerHTML = CLIPS.map(n => `<option>${n}</option>`).join('');

function switchTo(objName, bgName) {
  wanted = { obj: objName, bg: bgName };
  switching = switching.then(async () => {
    if (objName !== obj?.name) await loadObject(objName);
    if (bgName !== bg?.name) {
      await loadBackground(bgName);
      const [fu, fv] = project(state.x, 0, state.z);
      if (!(fu >= 0 && fu < bg.clip.width && fv >= 0 && fv < bg.clip.height))
        Object.assign(state, bg.track ? { x: bg.track[0].x, z: bg.track[0].z } : { x: 0, z: 8 });
      if (!capturing) {
        frameHandle = video.requestVideoFrameCallback(onFrame);
        await video.play();
      }
    }
    errorText = '';
    showLoaded();
  }).catch(e => {
    fail(e.message);
    if (!obj || !bg) return;
    wanted = { obj: obj.name, bg: bg.name };  // the next key press moves on from what is on screen
    showLoaded();
  });
  return switching;
}

function showLoaded() {  // lists and address follow the pair on screen
  objSelect.value = obj.name;
  bgSelect.value = bg.name;
  params.set('obj', obj.name);
  params.set('bg', bg.name);
  history.replaceState(null, '', '?' + params);
  window.bg = bg;
  window.obj = obj;
}
window.switchTo = switchTo;
window.idle = () => switching;  // resolves when every queued switch is done
objSelect.addEventListener('change', () => { objSelect.blur(); switchTo(objSelect.value, wanted.bg); });
bgSelect.addEventListener('change', () => { bgSelect.blur(); switchTo(wanted.obj, bgSelect.value); });
const next = name => CLIPS[(CLIPS.indexOf(name) + 1) % CLIPS.length];

function upload() {
  gl.activeTexture(gl.TEXTURE0);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, video);
}

// Draw background frame `index` with object frame `index` mod the object's loop length.
function draw(index) {
  const s = obj.sheet, k = index % s.frames;
  gl.uniform4f(u('objRect'), (k % s.columns) * s.tile, Math.floor(k / s.columns) * s.tile, s.tile, s.tile);
  gl.uniform2f(u('pos'), state.x, state.z);
  gl.uniform1i(u('showCode'), 0);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
}

// Draw the atlas's frame-code strip into the canvas's top rows and decode it from the pixels.
function readCode() {
  gl.uniform1i(u('showCode'), 1);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
  const n = bg.clip.atlas.code_bits, sq = bg.clip.atlas.code_square;
  const px = new Uint8Array(n * sq * 4);
  gl.readPixels(0, bg.clip.height - sq / 2, n * sq, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);  // one row through the square centres
  let code = 0;
  for (let k = 0; k < n; k++) code = code * 2 + (px[(k * sq + sq / 2) * 4] > 127 ? 1 : 0);
  return code;
}

// Keys and overlay.
const keys = new Set();
addEventListener('keydown', e => {  // e.code names the physical key, so any keyboard layout works
  if (e.repeat) return keys.add(e.code);
  if (e.code === 'KeyH') { overlay.hidden = !overlay.hidden; showInfo(); }
  if (e.code === 'KeyO') switchTo(next(wanted.obj), wanted.bg);
  if (e.code === 'KeyB') switchTo(wanted.obj, next(wanted.bg));
  keys.add(e.code);
});
addEventListener('keyup', e => keys.delete(e.code));
addEventListener('blur', () => keys.clear());  // a key released in another window never sends keyup here
const clamp = (v, [lo, hi]) => Math.min(hi, Math.max(lo, v));

function move(dt) {
  const k = c => keys.has(c) ? 1 : 0;
  const mx = k('KeyD') - k('KeyA'), mz = k('KeyW') - k('KeyS');
  const len = Math.hypot(mx, mz) || 1;  // two keys held: same speed as one
  state.x = clamp(state.x + mx / len * SPEED * dt, LIMITS.x);
  state.z = clamp(state.z + mz / len * SPEED * dt, LIMITS.z);
}

const fpsWindow = [];
function showInfo() {
  if (overlay.hidden || !bg || !obj) return;
  const ms = fpsWindow.reduce((a, b) => a + b, 0) / fpsWindow.length;
  const [fu, fv] = project(state.x, 0, state.z);
  const s1 = obj.clip.sun, s2 = bg.clip.sun;
  const angle = s1 && s2 ? `sun angle object to background ${(Math.acos(Math.min(1, (s1[0] * s2[0] + s1[1] * s2[1] + s1[2] * s2[2]) /
                           (Math.hypot(...s1) * Math.hypot(...s2)))) * 180 / Math.PI).toFixed(1)} deg` : 'sun angle unknown';
  overlay.textContent = `${errorText}object ${obj.name}  background ${bg.name}
X ${state.x.toFixed(2)}  Z ${state.z.toFixed(2)}  ${(1000 / ms).toFixed(1)} fps
foot u ${fu.toFixed(3)}  v ${fv.toFixed(3)}
${angle}${bg.noShadow ? '\n' + bg.noShadow : ''}`;
}

// Benchmark: replay track.json for 600 presented frames and time them.
const bench = params.has('bench');
const BENCH_FRAMES = 600;
const frameMs = [];
let skipped = 0, repeated = 0, lastIndex = null;
const benchLog = window.benchLog = [];  // per presented frame: [video frame, time in ms, meta.presentedFrames]

function showBench() {
  const ext = gl.getExtension('WEBGL_debug_renderer_info');
  const renderer = ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
  const sorted = [...frameMs].sort((a, b) => a - b);
  const pick = q => sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))].toFixed(2);
  const software = /SwiftShader|llvmpipe/i.test(renderer);
  const box = document.getElementById('bench');
  box.hidden = false;
  box.innerHTML = `${software ? '<p class="warn">Software rendering: these timings do not reflect a graphics chip.</p>' : ''}
<p>median ${pick(0.5)} ms, 95th percentile ${pick(0.95)} ms, max ${sorted.at(-1).toFixed(2)} ms,
video frames skipped ${skipped}, shown twice ${repeated}, renderer: ${renderer}</p><textarea readonly></textarea>`;
  box.querySelector('textarea').value = JSON.stringify({ fps_target: bg.clip.fps, frame_ms: frameMs, renderer });
  window.benchResult = { skipped, repeated, renderer, median: +pick(0.5), p95: +pick(0.95), max: sorted.at(-1) };
}

// The atlas video is the only clock: everything happens when it presents a new frame.
let capturing = false, lastMediaTime = null, lastNow = null;

function onFrame(now, meta) {
  if (capturing) return;
  const { fps, frames } = bg.clip;
  let dt = lastMediaTime === null ? 0 : meta.mediaTime - lastMediaTime;
  if (dt < 0) dt += video.duration;  // the loop wrapped
  lastMediaTime = meta.mediaTime;
  state.clock += dt;

  const index = Math.round(meta.mediaTime * fps) % frames;
  if (bench) {
    if (lastIndex !== null) {
      const step = (index - lastIndex + frames) % frames;
      if (step === 0) repeated++;
      else skipped += step - 1;
      frameMs.push(now - lastNow);
    }
    lastIndex = index;
    benchLog.push([index, now, meta.presentedFrames]);
    if (bg.track) Object.assign(state, { x: bg.track[index].x, z: bg.track[index].z });
  } else {
    move(dt);
  }

  upload();
  draw(index);

  if (lastNow !== null) fpsWindow.push(now - lastNow);
  if (fpsWindow.length > 30) fpsWindow.shift();
  lastNow = now;
  showInfo();

  if (bench && frameMs.length >= BENCH_FRAMES) { video.pause(); showBench(); return; }
  frameHandle = video.requestVideoFrameCallback(onFrame);
}

// Capture: draw frame i of the background with the object at walk position i; rejects if the frame code is not i.
window.renderFrame = async i => {
  await switching;
  capturing = true;
  video.pause();
  const seeked = new Promise(r => video.addEventListener('seeked', r, { once: true }));
  video.currentTime = (i + 0.5) / bg.clip.fps;
  await seeked;
  if (bg.track) Object.assign(state, { x: bg.track[i].x, z: bg.track[i].z });
  // 'seeked' can come before the new frame is decoded: retry on the next presented frame, at most 20 times.
  let code;
  for (let tries = 0; ; tries++) {
    upload();
    code = readCode();
    if (code === i || tries === 20) break;
    await new Promise(r => { video.requestVideoFrameCallback(r); setTimeout(r, 50); });
  }
  draw(i);
  showInfo();
  if (code !== i) throw new Error(`frame code ${code}, expected ${i}`);
  return code;
};

const unknown = ['obj', 'bg'].filter(k => params.has(k) && !CLIPS.includes(params.get(k))).map(k => `${k}=${params.get(k)}`);
const fromAddress = name => CLIPS.includes(params.get(name)) ? params.get(name) : 'lawn-v1';
await switchTo(fromAddress('obj'), fromAddress('bg'));
window.ready = !errorText;
if (unknown.length) fail(`unknown clip ${unknown.join(', ')} (not in web/clips.json), showing lawn-v1`);
