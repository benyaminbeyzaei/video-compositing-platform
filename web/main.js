// The live page: one WebGL 2 fragment shader draws background, shadow and object from one atlas video frame.
const CLIP = '../data/clips/lawn-v1/';
const params = new URLSearchParams(location.search);
const clip = await (await fetch(CLIP + 'clip.json')).json();
const track = (await (await fetch(CLIP + 'track.json')).json()).frames;
const settings = await (await fetch('clips/lawn-v1.json')).json();  // shadow: shadow-to-lit brightness ratio per channel, from tools/shadow_ratio.py

const cam = clip.camera;
const theta = cam.theta_deg * Math.PI / 180;
const [dx, dy, dz] = clip.sun;
const W = clip.width, H = clip.height;

const SPEED = 2;  // m/s
const LIMITS = { x: [-6, 6], z: [4, 30] };

const state = { x: 0, z: 8, clock: 0 };  // clock: seconds of video time seen so far
window.state = state;

// Projection of a world point to a pixel (u right, v down), the same formula the shader inverts.
window.project = (X, Y, Z) => {
  const yc = (cam.h - Y) * Math.cos(theta) - Z * Math.sin(theta);
  const zc = (cam.h - Y) * Math.sin(theta) + Z * Math.cos(theta);
  return [cam.cx + cam.f * X / zc, cam.cy + cam.f * yc / zc];
};

const FRAG = `#version 300 es
precision highp float;
uniform sampler2D atlas;
uniform vec2 atlasSize;
uniform vec4 bgRect, colorRect, alphaRect, codeRect;  // [x, y, width, height] in atlas pixels, y down
uniform float f, h, cosT, sinT, ppm;
uniform vec2 c, foot, pos;                            // foot: tile foot pixel; pos: object (X, Z)
uniform vec3 shadowRatio;
uniform mat2 sunCard;                                 // columns p and (sx, sz): ground offset from the foot = a*p + y*(sx, sz)
uniform bool showObject, showCode;
out vec4 outColor;

// Bilinear lookup inside one atlas rectangle, clamped so the filter never reads across its border.
vec4 fetchRect(vec4 rect, vec2 p) {
  p = clamp(p, vec2(0.5), rect.zw - 0.5);
  return texture(atlas, (rect.xy + p) / atlasSize);
}

vec2 tilePos(vec2 ay) { return vec2(foot.x + ay.x * ppm, foot.y - ay.y * ppm); }

// Object alpha at card point (a, y) in metres; compression noise below 0.02 counts as transparent.
float alphaAt(vec2 ay) {
  vec2 t = tilePos(ay);
  if (ay.y < 0.0 || any(lessThan(t, vec2(0.0))) || any(greaterThan(t, alphaRect.zw))) return 0.0;
  float a = fetchRect(alphaRect, t).r;
  return a < 0.02 ? 0.0 : (a - 0.02) / 0.98;
}

void main() {
  vec2 px = vec2(gl_FragCoord.x, bgRect.w - gl_FragCoord.y);  // picture pixel, v down
  if (showCode) { outColor = fetchRect(codeRect, px); return; }
  vec3 bg = fetchRect(bgRect, px).rgb;
  if (!showObject) { outColor = vec4(bg, 1.0); return; }

  // Ray through the pixel: X = t*p, h - Y = t*down, Z = t*fwd.
  float p = (px.x - c.x) / f, q = (px.y - c.y) / f;
  float down = q * cosT + sinT, fwd = cosT - q * sinT;

  if (down > 0.0) {  // the pixel shows the ground at (gx, gz)
    float t = h / down;
    vec2 ay = inverse(sunCard) * (vec2(t * p, t * fwd) - pos);  // the shadow's card faces the sun
    float a = ay.x, y = ay.y;
    float d = 2.0 / ppm + 0.01 * max(y, 0.0), s = 0.0;  // soft edge: 3 x 3 samples, spread grows with height (0.01 tuned)
    for (int i = -1; i <= 1; i++)
      for (int j = -1; j <= 1; j++) s += alphaAt(vec2(a, y) + d * vec2(i, j));
    bg *= mix(vec3(1.0), shadowRatio, s / 9.0);
  }

  float t = pos.y / fwd;  // hit the card plane Z = pos.y
  vec2 ay = vec2(t * p - pos.x, h - t * down);
  float al = alphaAt(ay);
  vec3 col = al > 0.0 ? fetchRect(colorRect, tilePos(ay)).rgb : vec3(0.0);
  outColor = vec4(col + (1.0 - al) * bg, 1.0);  // colour is premultiplied already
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
const A = clip.atlas;
gl.uniform2f(u('atlasSize'), A.width, A.height);
gl.uniform4fv(u('bgRect'), A.background);
gl.uniform4fv(u('colorRect'), A.color);
gl.uniform4fv(u('alphaRect'), A.alpha);
gl.uniform4fv(u('codeRect'), A.frame_code);
gl.uniform1f(u('f'), cam.f);
gl.uniform1f(u('h'), cam.h);
gl.uniform1f(u('cosT'), Math.cos(theta));
gl.uniform1f(u('sinT'), Math.sin(theta));
gl.uniform1f(u('ppm'), clip.tile.px_per_m);
gl.uniform2f(u('c'), cam.cx, cam.cy);
gl.uniform2fv(u('foot'), clip.tile.foot);
// p: horizontal unit vector at a right angle to the sun, with positive X so the picture is not mirrored.
const sunLen = Math.hypot(dx, dz);
gl.uniformMatrix2fv(u('sunCard'), false, [-dz / sunLen, dx / sunLen, -dx / dy, -dz / dy]);
gl.uniform3fv(u('shadowRatio'), settings.shadow);
gl.uniform1i(u('showObject'), params.has('noobject') ? 0 : 1);

gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

const video = document.createElement('video');
// A blob URL, because python's http.server has no Range requests and Chrome cannot seek without them.
video.src = URL.createObjectURL(await (await fetch(CLIP + 'atlas.mp4')).blob());
video.muted = true;
video.loop = true;
video.playsInline = true;

function upload() {
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, video);
}

function draw() {
  gl.uniform2f(u('pos'), state.x, state.z);
  gl.uniform1i(u('showCode'), 0);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
}

// Draw the atlas's frame-code strip into the canvas's top rows and decode it from the pixels.
function readCode() {
  gl.uniform1i(u('showCode'), 1);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
  const n = A.code_bits, sq = A.code_square;
  const px = new Uint8Array(n * sq * 4);
  gl.readPixels(0, H - sq / 2, n * sq, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);  // one row through the square centres
  let code = 0;
  for (let k = 0; k < n; k++) code = code * 2 + (px[(k * sq + sq / 2) * 4] > 127 ? 1 : 0);
  return code;
}

// Keys and overlay.
const keys = new Set();
addEventListener('keydown', e => {  // e.code names the physical key, so any keyboard layout works
  if (e.code === 'KeyH' && !e.repeat) overlay.hidden = !overlay.hidden;
  keys.add(e.code);
});
addEventListener('keyup', e => keys.delete(e.code));
addEventListener('blur', () => keys.clear());  // a key released in another window never sends keyup here
const overlay = document.getElementById('overlay');
const clamp = (v, [lo, hi]) => Math.min(hi, Math.max(lo, v));

function move(dt) {
  const k = c => keys.has(c) ? 1 : 0;
  const mx = k('KeyD') - k('KeyA'), mz = k('KeyW') - k('KeyS');
  const len = Math.hypot(mx, mz) || 1;  // two keys held: same speed as one
  state.x = clamp(state.x + mx / len * SPEED * dt, LIMITS.x);
  state.z = clamp(state.z + mz / len * SPEED * dt, LIMITS.z);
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
  box.querySelector('textarea').value = JSON.stringify({ fps_target: clip.fps, frame_ms: frameMs, renderer });
  window.benchResult = { skipped, repeated, renderer };
}

// The atlas video is the only clock: everything happens when it presents a new frame.
let capturing = false, lastMediaTime = null, lastNow = null;
const fpsWindow = [];

function onFrame(now, meta) {
  if (capturing) return;
  let dt = lastMediaTime === null ? 0 : meta.mediaTime - lastMediaTime;
  if (dt < 0) dt += video.duration;  // the loop wrapped
  lastMediaTime = meta.mediaTime;
  state.clock += dt;

  const index = Math.round(meta.mediaTime * clip.fps) % clip.frames;
  if (bench) {
    if (lastIndex !== null) {
      const step = (index - lastIndex + clip.frames) % clip.frames;
      if (step === 0) repeated++;
      else skipped += step - 1;
      frameMs.push(now - lastNow);
    }
    lastIndex = index;
    benchLog.push([index, now, meta.presentedFrames]);
    state.x = track[index].x;
    state.z = track[index].z;
  } else {
    move(dt);
  }

  upload();
  draw();

  if (lastNow !== null) fpsWindow.push(now - lastNow);
  if (fpsWindow.length > 30) fpsWindow.shift();
  lastNow = now;
  if (!overlay.hidden) {
    const ms = fpsWindow.reduce((a, b) => a + b, 0) / fpsWindow.length;
    overlay.textContent = `X ${state.x.toFixed(2)}  Z ${state.z.toFixed(2)}  ${(1000 / ms).toFixed(1)} fps`;
  }

  if (bench && frameMs.length >= BENCH_FRAMES) { video.pause(); showBench(); return; }
  video.requestVideoFrameCallback(onFrame);
}

// Capture: draw frame i of the clip with the object at walk position i; rejects if the frame code is not i.
window.renderFrame = async i => {
  capturing = true;
  video.pause();
  const seeked = new Promise(r => video.addEventListener('seeked', r, { once: true }));
  video.currentTime = (i + 0.5) / clip.fps;
  await seeked;
  state.x = track[i].x;
  state.z = track[i].z;
  // 'seeked' can come before the new frame is decoded: retry on the next presented frame, at most 20 times.
  let code;
  for (let tries = 0; ; tries++) {
    upload();
    code = readCode();
    if (code === i || tries === 20) break;
    await new Promise(r => { video.requestVideoFrameCallback(r); setTimeout(r, 50); });
  }
  draw();
  if (code !== i) throw new Error(`frame code ${code}, expected ${i}`);
  return code;
};

video.requestVideoFrameCallback(onFrame);
await video.play();
window.ready = true;
