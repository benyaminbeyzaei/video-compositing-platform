// The live page: one WebGL 2 fragment shader draws the background from the background clip's atlas video
// (the only clock) and the object and its shadow from the object clip's sheet of pictures.
const params = new URLSearchParams(location.search);
// ?embed=1: the page inside the studio client (app/): only the picture; the parent sends keys and reads `state` messages.
const embed = params.get('embed') === '1';
// ?live=gpu:<method>: the object comes as pictures from a live method on a GPU (loadLive, web/live/remote.js).
const live = params.get('live');
if (live) params.set('obj', 'live');
document.body.classList.toggle('embed', embed);
const overlay = document.getElementById('overlay');
let errorText = '';
const fail = msg => { errorText = `Error: ${msg}\n`; overlay.hidden = false; overlay.textContent = errorText;
  if (embed) parent.postMessage({ type: 'state', error: errorText.trim() }, location.origin); };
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

// web/clips.json, written by hand, then web/clips.local.json (git-ignored, written by prep/run.py; same name wins).
// A name means data/clips/<name>/; {"name", "path", "kind"} names another folder; kind is "clip" (default), "background" or "object".
const LIST = [...await getJson('clips.json'), ...(await getOptionalJson('clips.local.json') ?? [])];
const ENTRIES = Object.values(Object.fromEntries(LIST.map(e => typeof e === 'string' ? { name: e } : e)
  .map(e => [e.name, { kind: 'clip', path: `data/clips/${e.name}`, ...e }])));
const DIRS = Object.fromEntries(ENTRIES.map(e => [e.name, `../${e.path}/`]));
const BGS = ENTRIES.filter(e => e.kind !== 'object').map(e => e.name);
// Only clips with an object sheet are offered as objects; a background prepared from a plain video has none.
const OBJS = live ? ['live'] : (await Promise.all(ENTRIES.filter(e => e.kind !== 'background').map(async e =>
  (await getOptionalJson(DIRS[e.name] + 'clip.json'))?.object_sheet ? e.name : null))).filter(Boolean);
const SPEED = 2;  // m/s
// shortcut: the same walk limits for every background, in metres; upgrade to limits from the camera's view (ground seen
// on screen) when a background's ground is smaller or larger than this.
const LIMITS = { x: [-6, 6], z: [4, 30] };

const state = { x: 0, z: 8 };
window.state = state;
let bg = null, obj = null;  // the loaded background and object, see loadBackground and loadObject
let setup = null;  // the values in use for this pair, see loadSetup

// The filmed camera with the set-up's tilt and f, the shader's toScreen and rayAt: world point to pixel (u right, v down)
// and depth zc; the ray through a pixel as [p, down, fwd], its point at depth t being (t p, h - t down, t fwd).
const camera = () => ({ ...bg.clip.camera, theta_deg: setup.theta_deg, f: setup.f });
function toScreen(X, Y, Z) {
  const cam = camera(), theta = cam.theta_deg * Math.PI / 180;
  const yc = (cam.h - Y) * Math.cos(theta) - Z * Math.sin(theta);
  const zc = (cam.h - Y) * Math.sin(theta) + Z * Math.cos(theta);
  return [cam.cx + cam.f * X / zc, cam.cy + cam.f * yc / zc, zc];
}
function rayAt(u, v) {
  const cam = camera(), theta = cam.theta_deg * Math.PI / 180;
  const p = (u - cam.cx) / cam.f, q = (v - cam.cy) / cam.f;
  return [p, q * Math.cos(theta) + Math.sin(theta), Math.cos(theta) - q * Math.sin(theta)];
}
window.project = (X, Y, Z) => toScreen(X, Y, Z).slice(0, 2);  // tools/occlusion_pass.mjs, tools/capture users
window.rayAt = rayAt;

// The lamp's fall-off (web/README.md, The lamp): fall(d) = LAMP_D0² / max(d², LAMP_DMIN²), 1 at LAMP_D0, never above
// (LAMP_D0 / LAMP_DMIN)²; the shader gets the same two numbers.
const LAMP_D0 = 2.5, LAMP_DMIN = 1.0;  // metres
const fall = d => LAMP_D0 ** 2 / Math.max(d * d, LAMP_DMIN ** 2);

const FRAG = `#version 300 es
precision highp float;
uniform sampler2D atlas, sheet, depth, normals;      // normals: the object's surface directions, a sheet laid out like sheet
uniform vec2 atlasSize, sheetSize;
uniform vec4 bgRect, codeRect, objRect;               // [x, y, width, height] in atlas or sheet pixels, y down
uniform float f, h, cosT, sinT, ppm;
uniform vec2 c, foot, pos;                            // foot: tile foot pixel; pos: object (X, Z)
uniform float horizonRow;                             // a thin line is drawn at this row; far outside the picture when hidden
uniform vec3 shadowRatio;
uniform bool relit;                                   // the background has light.json: shade the object by it
uniform vec3 sunDir, sunDir0, ambient, sun, sun0;     // light now and at frame 0 (where ambient is 1), linear, see lightAt
uniform mat2 sunCard;                                 // columns p and (sx, sz): ground offset from the foot = a*p + y*(sx, sz)
uniform bool showObject, showCode, useDepth, hardMask;  // hardMask: the baseline's alpha thresholded at 0.5 (?mask=hard)
uniform float invZcMax, band;                         // depth PNG scale (tools/make_depth_png.py); band: share of zc
uniform bool useRows;                                 // depth holds ground rows (the rows stage, prep/rows/), not 1/zc
uniform float rowsScale;
// Moving things (the movers stage, web/README.md, Moving things): per frame, in the atlas's band at moversRect, shrunk by
// moversScale; grey = moversCode.x + moversCode.y * ground row / moversCode.z, below moversCode.x / 2 nothing moves.
uniform bool useMovers;
uniform vec4 moversRect;
uniform float moversScale;
uniform vec3 moversCode;
// Background relighting (web/README.md, The user's light): gdepth, gnormal: the background's frozen G-buffer
// (the gbuffer stage, prep/gbuffer/); litTex: the light pass's result, made only when the light changes (litPass) and read by every frame.
uniform sampler2D gdepth, gnormal, litTex;
uniform bool litPass, bgRelit;
uniform float gInvZcMax;
uniform vec3 bgSunDir, bgSky, bgSunK;                 // the clip's own sun at this frame; sky and sun parts, linear
// The lamp (web/README.md, The lamp): in place of the sun as the direct light, at world point lamp (metres); bgLampK: its
// part for the background, like bgSunK.
uniform bool lampOn;
uniform vec3 lamp, bgLampK;
out vec4 outColor;

const float LAMP_D0 = ${LAMP_D0.toFixed(3)}, LAMP_DMIN = ${LAMP_DMIN.toFixed(3)};
float fall(float d) { return LAMP_D0 * LAMP_D0 / max(d * d, LAMP_DMIN * LAMP_DMIN); }

// Bilinear lookup inside one atlas rectangle, clamped so the filter never reads across its border.
vec4 atlasAt(vec4 rect, vec2 p) {
  p = clamp(p, vec2(0.5), rect.zw - 0.5);
  return texture(atlas, (rect.xy + p) / atlasSize);
}

vec4 sheetAt(sampler2D tex, vec2 ay) {
  vec2 t = vec2(foot.x + ay.x * ppm, foot.y - ay.y * ppm);
  if (ay.y < 0.0 || any(lessThan(t, vec2(0.0))) || any(greaterThan(t, objRect.zw))) return vec4(0.0);
  t = clamp(t, vec2(0.5), objRect.zw - 0.5);
  return texture(tex, (objRect.xy + t) / sheetSize);
}

// Object (premultiplied colour, alpha) at card point (a, y) in metres; zero outside the tile.
vec4 objectAt(vec2 ay) { return sheetAt(sheet, ay); }

float gzc(ivec2 px) {  // the G-buffer's zc at a pixel (v down)
  vec4 d = texelFetch(gdepth, px, 0);
  return 1.0 / max((d.r * 65280.0 + d.g * 255.0) / 65535.0 * gInvZcMax, 1e-10);
}

// The filmed camera: at (0, h, 0), tilted down by theta (cosT, sinT), no roll; pixels v down, world X right, Y up, Z forward.
// toScreen: world point P to its pixel (x, y) and its depth zc (z). rayAt: the ray through pixel px as (p, down, fwd); its
// point at depth t is (t * p, h - t * down, t * fwd), so the ground (Y = 0) is at t = h / down when down > 0.
vec3 toScreen(vec3 P) {
  float yc = (h - P.y) * cosT - P.z * sinT, zc = (h - P.y) * sinT + P.z * cosT;
  return vec3(c + f * vec2(P.x, yc) / zc, zc);
}
vec3 rayAt(vec2 px) {
  float p = (px.x - c.x) / f, q = (px.y - c.y) / f;
  return vec3(p, q * cosT + sinT, cosT - q * sinT);
}

// The world point a background pixel px shows, from the G-buffer's depth.
vec3 gPoint(vec2 px) {
  float zc = gzc(ivec2(px));
  vec3 r = rayAt(px);
  return vec3(zc * r.x, h - zc * r.y, zc * r.z);
}

// The background (plate) pixel that screen pixel px shows: the same pixel while the camera is the filmed one.
vec2 platePixel(vec2 px) { return px; }

// The light pass's result at plate pixel s (v down; the texture is y up, one texel per 2 x 2 pixels).
vec4 litAt(vec2 s) { return texture(litTex, vec2(s.x, bgRect.w - s.y) / bgRect.zw); }

// How much of the sun reaches world point P (normal n) from direction L, 0 to 1: march towards the light across the
// depth picture; a step that lands behind the pictured surface (nearer by more than a tolerance, but less than a
// thickness, so things are not infinitely deep) is in shadow. Outside the picture nothing is known: lit.
// reach: how far to march (MARCH for the sun); toLamp: a lamp may shine downwards, so no early exit for L.y <= 0.
const int STEPS = 96;
const float MARCH = 10.0, THICK = 0.3;  // metres; tuned on park-sunturn-v1 with exact depth
float litFrom(vec3 P, vec3 n, vec3 L, float reach, bool toLamp) {
  if (!toLamp && L.y <= 0.0) return 0.0;
  float jitter = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));  // breaks up banding
  float shade = 0.0;
  P += 0.05 * n;
  for (int i = 0; i < STEPS; i++) {
    vec3 S = P + L * (reach * (float(i) + jitter + 0.5) / float(STEPS));
    vec3 s = toScreen(S);
    float zs = s.z;
    vec2 q = s.xy;
    if (zs <= 0.0 || any(lessThan(q, vec2(0.0))) || any(greaterThanEqual(q, bgRect.zw))) break;
    float dz = zs - gzc(ivec2(q));
    shade = max(shade, smoothstep(0.02, 0.04, dz / zs) * (1.0 - smoothstep(THICK, 2.0 * THICK, dz)));
    if (shade == 1.0) break;
  }
  return 1.0 - shade;
}

// The light pass, at half size (one texel per 2 x 2 pixels): r, g = sun reaching the surface (max(0, n.L) x lit) for the user's light and the clip's own; b, a = lit
// for each. No normal (sky, far): r = g = 0, so the ratio is 1.
vec4 lightPass(vec2 px) {
  vec4 e = texelFetch(gnormal, ivec2(px), 0);
  if (e.a == 0.0) return vec4(0.0, 0.0, 1.0, 1.0);
  vec3 n = normalize(e.rgb * 2.0 - 1.0);
  vec3 P = gPoint(px);
  if (lampOn) {  // from litFrom's biased origin; reach stops every sample short of the lamp (largest share < 97 / 96)
    vec3 dv = lamp - (P + 0.05 * n);
    float d = length(dv);
    vec3 L = dv / max(d, 0.001);
    float litLamp = litFrom(P, n, L, min(d, MARCH) * float(STEPS) / float(STEPS + 1), true), litOld = litFrom(P, n, bgSunDir, MARCH, false);
    return vec4(max(0.0, dot(n, L)) * litLamp, max(0.0, dot(n, bgSunDir)) * litOld, litLamp, litOld);
  }
  float litNew = litFrom(P, n, sunDir, MARCH, false), litOld = litFrom(P, n, bgSunDir, MARCH, false);
  return vec4(max(0.0, dot(n, sunDir)) * litNew, max(0.0, dot(n, bgSunDir)) * litOld, litNew, litOld);
}

// The clip's own sun reaching picture pixel px (v down), per channel, and how lit it is: the light pass's march (lp), but
// on the ground a shadow the march finds counts only where the picture really is dark (gnormal's alpha: brightness over
// the lit ground's, the gbuffer stage). Monocular depth finds shadows that are not there; those would be brightened.
vec3 oldSun(vec2 px, vec4 lp, out vec3 lit) {
  vec4 e = texelFetch(gnormal, ivec2(px), 0);
  lit = vec3(lp.a);
  if (e.g < 0.999 || abs(e.r - 128.0 / 255.0) > 0.002) return vec3(lp.g);  // not ground
  float cosOld = max(bgSunDir.y, 0.0);
  vec3 dark = bgSky / (bgSky + bgSunK * cosOld);  // a full shadow's brightness over the lit ground's, linear
  vec3 seen = max(lit, smoothstep(dark, 0.5 * (1.0 + dark), vec3((e.a * 255.0 - 1.0) / 254.0)));
  vec3 sunOld = lp.g + cosOld * (seen - lit);  // only the veto's change, so where it changes nothing this is lp.g exactly
  lit = seen;
  return sunOld;
}

void main() {
  vec2 px = vec2(gl_FragCoord.x, bgRect.w - gl_FragCoord.y);  // picture pixel, v down
  if (litPass) { outColor = lightPass(vec2(gl_FragCoord.x * 2.0, bgRect.w - gl_FragCoord.y * 2.0)); return; }  // half size
  if (showCode) { outColor = atlasAt(codeRect, px); return; }
  if (floor(px.y) == floor(horizonRow)) { outColor = vec4(1.0, 0.2, 0.2, 1.0); return; }
  vec2 src = platePixel(px);  // the background pixel this pixel shows
  vec3 bg = atlasAt(bgRect, src).rgb;
  vec4 lp = vec4(0.0, 0.0, 1.0, 1.0);  // this pixel's light pass
  if (bgRelit) {  // picture x shading(user's light) / shading(clip's light), in linear values; exactly 1 when they agree
    lp = litAt(src);
    // The lamp's fall-off is applied here, from this pixel's world point: litTex (8 bits) cannot hold values above 1.
    vec3 litOld, ratio = clamp((bgSky + (lampOn ? bgLampK * fall(length(lamp - gPoint(src))) : bgSunK) * lp.r) / (bgSky + bgSunK * oldSun(src, lp, litOld)), 0.4, 2.5);
    bg = pow(pow(bg, vec3(2.2)) * ratio, vec3(1.0 / 2.2));
  }
  if (!showObject) { outColor = vec4(bg, 1.0); return; }

  vec3 r = rayAt(px);
  float p = r.x, down = r.y, fwd = r.z;

  // Occlusion (web/README.md): the background's zc against the object's one zc, softened over a band proportional to depth.
  // ground: 1 where the background is the ground itself, which never hides the object and does take its shadow.
  float ground = 1.0, inFront = 1.0;
  vec3 foot3 = toScreen(vec3(pos.x, 0.0, pos.y));  // the object's foot: pixel and zc
  float horizon = c.y - f * sinT / cosT, zo = foot3.z;
  float vo = foot3.y;  // the object's foot row on screen
  // band: 3 rows, or 1 % of the distance to the horizon where one row is many metres (prep/README.md, Ground rows for occlusion)
  float bo = max(3.0, 0.01 * (vo - horizon));
  if (useRows) {  // the ground-row test: rows against rows, no camera needed (0: beyond the ground, never hides)
    vec4 d = texelFetch(depth, ivec2(src), 0);
    float v = d.r * 65280.0 + d.g * 255.0, rg = v == 0.0 ? -1e6 : (v - 1.0) / rowsScale;
    float bp = max(3.0, 0.01 * (src.y - horizon));
    ground = 1.0 - smoothstep(bp, 2.0 * bp, abs(rg - src.y));
    inFront = smoothstep(-bo, bo, vo - rg);
  } else if (useDepth) {
    vec4 d = texelFetch(depth, ivec2(src), 0);
    float zb = 1.0 / max((d.r * 65280.0 + d.g * 255.0) / 65535.0 * invZcMax, 1e-10);
    float zg = down > 0.0 ? h / down : 1e10;
    ground = 1.0 - smoothstep(band, 2.0 * band, abs(zb - zg) / zg);
    inFront = smoothstep(-band * zo, band * zo, zb - zo);
  }
  if (useMovers) {  // a moving thing shows here: the same row test with its ground row; it is not ground (no shadow on it)
    float g = texelFetch(atlas, ivec2(moversRect.xy + min(floor(src / moversScale), moversRect.zw - 1.0)), 0).g * 255.0;
    if (g >= 0.5 * moversCode.x) {
      ground = 0.0;
      inFront = smoothstep(-bo, bo, vo - (g - moversCode.x) / moversCode.y * moversCode.z);
    }
  }

  if (down > 0.0) {  // the pixel shows the ground at (gx, gz)
    float t = h / down;
    vec2 ay = inverse(sunCard) * (vec2(t * p, t * fwd) - pos);  // the shadow's card faces the sun
    if (lampOn) {  // the card stands at the foot facing the lamp; ground point g is where the line from the lamp through card point (a, y) lands
      // A lamp far along the sun, l = pos + R (dx, dz), lamp.y = R dy, R -> infinity, gives exactly inverse(sunCard) above.
      vec2 l = lamp.xz, g = vec2(t * p, t * fwd), w = (l - pos) / length(l - pos), across = vec2(-w.y, w.x);
      float Dh = length(l - pos), den = dot(l - g, w), tau = Dh / den;
      // Lamp straight above the foot (no shadow of a flat card) or g on the lamp's side: no shadow (sheetAt is 0 for y < 0).
      ay = Dh < 0.001 || den <= 0.0 ? vec2(0.0, -1e6) : vec2(tau * dot(g - l, across), lamp.y * (1.0 - tau));
    }
    float a = ay.x, y = ay.y;
    float d = 2.0 / ppm + 0.01 * max(y, 0.0), s = 0.0;  // soft edge: 3 x 3 samples, spread grows with height (0.01 tuned)
    for (int i = -1; i <= 1; i++)
      for (int j = -1; j <= 1; j++) s += objectAt(vec2(a, y) + d * vec2(i, j)).a;
    bg *= mix(vec3(1.0), shadowRatio, ground * s / 9.0 * lp.b);  // no second shadow inside the background's own
  }

  float t = pos.y / fwd;  // hit the card plane Z = pos.y
  vec2 ay = vec2(t * p - pos.x, h - t * down);
  vec4 o = objectAt(ay);
  if (hardMask) o = o.a >= 0.5 ? vec4(o.rgb / o.a, 1.0) : vec4(0.0);  // colour is premultiplied: undo it
  o *= max(inFront, ground);
  vec2 fp = clamp(platePixel(foot3.xy), vec2(0.5), bgRect.zw - 0.5);
  // The object dims where the user's light puts its foot into a shadow of the background (never brightens); not when the
  // foot is hidden behind something, whose light is not the ground's.
  if (bgRelit && texelFetch(gnormal, ivec2(fp), 0).g > 0.999) {
    vec4 l = litAt(fp);
    vec3 litOld;
    oldSun(fp, l, litOld);
    o.rgb *= min(vec3(1.0), mix(shadowRatio, vec3(1.0), l.b) / mix(shadowRatio, vec3(1.0), litOld));
  }
  if (relit && o.a > 0.0) {  // keep the picture's detail, times (shading now / shading at frame 0), in linear values
    vec4 e = sheetAt(normals, ay);
    vec3 n = normalize(e.rgb / max(e.a, 1e-3) * 2.0 - 1.0);  // the sheet is premultiplied: undo it, then n * 0.5 + 0.5
    vec3 now = ambient + sun * max(0.0, dot(n, sunDir)), then = 1.0 + sun0 * max(0.0, dot(n, sunDir0));
    if (lampOn) {  // the object as a flat card: its pixel's world point P, the direction and distance to the lamp from there
      vec3 dv = lamp - vec3(pos.x + ay.x, ay.y, pos.y);
      float d = length(dv);
      now = ambient + sun * fall(d) * max(0.0, dot(n, dv / max(d, 0.001)));
    }
    o.rgb = pow(pow(o.rgb / o.a, vec3(2.2)) * now / then, vec3(1.0 / 2.2)) * o.a;
  }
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
gl.uniform1i(u('depth'), 2);
gl.uniform1i(u('normals'), 3);
gl.uniform1i(u('gdepth'), 4);
gl.uniform1i(u('gnormal'), 5);
gl.uniform1i(u('litTex'), 6);
gl.uniform1f(u('band'), +(params.get('band') ?? 0.015));  // occlusion edge width as a share of zc
gl.uniform1i(u('showObject'), params.has('noobject') ? 0 : 1);
gl.uniform1i(u('hardMask'), params.get('mask') === 'hard' ? 1 : 0);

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

// 'none': the PNG's values arrive untouched, so premultiplied colour, alpha and depth bytes stay exact.
const RAW = { premultiplyAlpha: 'none', colorSpaceConversion: 'none' };
const getBitmap = async url => createImageBitmap(await getBlob(url), RAW);
function textureFrom(bitmap, unit) {
  const tex = newTexture(unit);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, bitmap);
  bitmap.close();
  return tex;
}

async function optionalTexture(url, unit) {  // null when the file does not exist
  const r = await fetch(url);
  if (r.status === 404) return null;
  if (!r.ok) throw new Error(`${url}: ${r.status} ${r.statusText}`);
  return textureFrom(await createImageBitmap(await r.blob(), RAW), unit);
}

// ?normals=exact (the engine's, the default), inflate or model (the normals stage, prep/normals/, from the object's pictures only).
const NORMALS_FILE = { exact: 'object_normal_sheet.png', inflate: 'object_normal_inflate_sheet.png',
                       model: 'object_normal_model_sheet.png' }[params.get('normals') ?? 'exact'];
if (!NORMALS_FILE) fail(`unknown normals=${params.get('normals')}: use exact, inflate or model`);

// The object: its sheet in a texture, and its size and foot point. Everything about the object comes from its own clip.
async function loadObject(name) {
  if (live) return loadLive();
  const dir = DIRS[name];
  const clip = await getJson(dir + 'clip.json');
  if (!clip.object_sheet) throw new Error(`${name} has no object_sheet entry: run tools/make_sheet.py`);
  const bitmap = await getBitmap(dir + 'object_sheet.png');
  const normals = await optionalTexture(dir + NORMALS_FILE, 3);  // a rendered clip, or the normals stage
  // ?normals= set but this object has no such sheet: shade it without normals (one gain per channel) and say so.
  const normalsNote = !normals && params.has('normals') ? `${name} has no ${NORMALS_FILE}: shaded without normals (run prep/normals.py)` : '';
  if (normalsNote) overlay.hidden = false;
  // shortcut: the whole loop is one texture (prep/run.py caps it at 300 frames of 384 px); a video texture when longer objects matter.
  const tex = textureFrom(bitmap, 1);
  if (obj) for (const t of [obj.tex, obj.normals]) if (t) gl.deleteTexture(t);
  obj = { name, dir, clip, tex, sheet: clip.object_sheet, normals, normalsNote };
  gl.uniform2f(u('sheetSize'), obj.sheet.columns * obj.sheet.tile, obj.sheet.rows * obj.sheet.tile);
  gl.uniform2fv(u('foot'), clip.tile.foot);
}

// The live object (web/README.md, Live object): web/live/remote.js draws each picture from the GPU into one square tile,
// so to the shader it is a sheet of one tile, with no normals unless the method sends them (a second tile, unit 3). Foot and height are found from the tile's alpha (findFoot).
const LIVE_TILE = 512;
let liveFrame = 0;  // counts keyed frames, so each new one is drawn
async function loadLive() {
  if (!live.startsWith('gpu:')) throw new Error(`live=${live}: use live=gpu:<method>, a method in live/methods/`);
  const method = 'remote';
  // ?live_opt=key=value,key=value: the method's options (live/README.md); a value is JSON when it parses, else text.
  const request = Object.fromEntries((params.get('live_opt') ?? '').split(',').filter(Boolean).map(part => {
    const k = part.indexOf('=');
    if (k < 1) throw new Error(`live_opt: '${part}' is not key=value`);
    try { return [part.slice(0, k), JSON.parse(part.slice(k + 1))]; } catch { return [part.slice(0, k), part.slice(k + 1)]; }
  }));
  const module = await import('./live/remote.js');  // no video here: the method calls fresh() per picture
  const keyer = module.create(gl, null, {}, { source: live, request, fresh: () => { if (obj?.live) obj.live.fresh = true; } });
  const hello = await keyer.ready;
  const height = hello?.object_height ?? 1.7;  // a GPU method may know the object's real height
  gl.useProgram(prog);
  const T = LIVE_TILE, tex = newTexture(1);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, T, T, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
  gl.generateMipmap(gl.TEXTURE_2D);  // allocates the 64 px level findFoot reads
  const normals = hello?.panels?.includes('normals') ? newTexture(3) : null;  // the method sends surface directions with each picture
  if (normals) gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, T, T, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
  const fbo = gl.createFramebuffer(), small = gl.createFramebuffer(), nfbo = normals && gl.createFramebuffer();
  for (const [f, t, level] of [[fbo, tex, 0], [small, tex, 3], [nfbo, normals, 0]]) {
    if (!f) continue;
    gl.bindFramebuffer(gl.FRAMEBUFFER, f);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, level);
  }
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  // Until the first alpha is read: a guess, so the object is never drawn with zero pixels per metre.
  const clip = { tile: { size: T, foot: [T / 2, 0.9 * T], px_per_m: 0.6 * T / height }, object_height: height };
  obj = { name: 'live', dir: null, clip, tex, sheet: { columns: 1, rows: 1, frames: 1, tile: T }, normals, normalsNote: '',
          live: { source: live, method, keyer, fbo, small, nfbo, fresh: true, lastFind: -1e9, found: false, background: hello?.background } };
  gl.uniform2f(u('sheetSize'), T, T);
  gl.uniform2fv(u('foot'), clip.tile.foot);
}

// The page's state for the live method (live/README.md, the state message); remote.js sends it only when it changed.
function liveState() {
  const L = obj.live, cam = bg.clip.camera, theta = setup.theta_deg * Math.PI / 180;
  if (L.background && L.background !== bg.name && L.warned !== bg.name) {
    L.warned = bg.name;
    console.warn(`the GPU session has the background ${L.background}, the page shows ${bg.name}: start it with --bg ${bg.name}`);
  }
  L.keyer.state({ bg: bg.name, frame: index, x: state.x, z: state.z, foot_px: project(state.x, 0, state.z),
                  px_per_m: setup.f / (cam.h * Math.sin(theta) + state.z * Math.cos(theta)), object_height: setup.object_height,
                  camera: { f: setup.f, theta_deg: setup.theta_deg, h: cam.h, cx: cam.cx, cy: cam.cy } });
}

function keyLive() {  // the method draws the newest picture into the tile; the foot is looked for five times a second
  const L = obj.live;
  gl.bindFramebuffer(gl.FRAMEBUFFER, L.fbo);
  gl.viewport(0, 0, LIVE_TILE, LIVE_TILE);
  L.keyer.frame(LIVE_TILE);
  if (L.nfbo) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, L.nfbo);
    L.keyer.frameNormals(LIVE_TILE);
  }
  gl.useProgram(prog);
  if (performance.now() - L.lastFind > 200) findFoot();
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.viewport(0, 0, bg.clip.width, bg.clip.height);
  liveFrame++;
}

// Foot and height from the tile's alpha at 64 px (the mipmap level, a box average): the lowest and highest rows that
// hold the object (an average alpha over 0.1, so stray pixels do not count), refined by how much of the edge row is
// covered, and the alpha's centre column; smoothed over time so the object does not jitter.
function findFoot() {
  const L = obj.live, n = LIVE_TILE / 8, px = new Uint8Array(n * n * 4);
  L.lastFind = performance.now();
  gl.activeTexture(gl.TEXTURE1);
  gl.bindTexture(gl.TEXTURE_2D, obj.tex);
  gl.generateMipmap(gl.TEXTURE_2D);
  gl.bindFramebuffer(gl.FRAMEBUFFER, L.small);
  gl.readPixels(0, 0, n, n, gl.RGBA, gl.UNSIGNED_BYTE, px);  // row 0 is the tile's top
  const rowMax = new Array(n).fill(0);
  let sum = 0, sumX = 0;
  for (let k = 0; k < n * n; k++) {
    const a = px[4 * k + 3] / 255, r = Math.floor(k / n);
    rowMax[r] = Math.max(rowMax[r], a);
    sum += a;
    sumX += a * (k % n + 0.5);
  }
  const top = rowMax.findIndex(a => a > 0.1), bottom = rowMax.findLastIndex(a => a > 0.1);
  if (top < 0) return;  // nothing keyed: keep the last values
  const foot = [8 * sumX / sum, 8 * (bottom + rowMax[bottom])], height = foot[1] - 8 * (top + 1 - rowMax[top]);
  const k = L.found ? 0.3 : 1, T = obj.clip.tile;
  T.foot = T.foot.map((v, i) => v + k * (foot[i] - v));
  T.px_per_m += k * (height / obj.clip.object_height - T.px_per_m);
  L.found = true;
  gl.uniform2fv(u('foot'), T.foot);
  setPpm();
}

// The background: its atlas video, camera, sun, walk and shadow darkness. Everything about the scene comes from here.
let video = null, frameHandle = null, depthTex = null, gbTex = [], litTex = null, litKey = null;
const litFbo = gl.createFramebuffer();
async function loadBackground(name) {
  const dir = DIRS[name];
  const clip = await getJson(dir + 'clip.json');
  const track = (await getOptionalJson(dir + 'track.json'))?.frames ?? null;  // only the benchmark and the capture replay it
  // shadow: shadow-to-lit brightness ratio per channel, from tools/shadow_ratio.py; setup and objects: saved set-up values
  const settings = await getOptionalJson(`clips/${name}.json`);
  // ?light=off: frame 0's light in every frame, as if the clip had no light.json. A prepared background's light.json
  // (the light stage) has the ground's gain per frame and no sun; constant light has no frames, so nothing changes.
  const lightFile = params.get('light') === 'off' ? null : await getOptionalJson(dir + 'light.json');
  const light = lightFile?.frames?.length ? lightFile.frames : null;
  // Moving things (the movers stage, web/README.md): a busy video's layer rides in the band of its own copy of the atlas,
  // played instead of the plate's; ?movers=0 (and ?occlusion=0) plays the same copy with the test off.
  const movers = clip.movers?.path === 'frame_diff' ? clip.movers : null;
  // shortcut: the whole atlas is fetched into memory (python's http.server has no Range requests, Chrome cannot seek without them); upgrade for clips of more than a few hundred MB.
  const src = URL.createObjectURL(await getBlob(dir + (movers ? 'movers/atlas.mp4' : 'atlas.mp4')));
  // Occlusion (web/README.md): the ground-row test when depth/rows.json says the rows are usable; it needs no camera, so
  // "occlusion": "off" (a guard for the metric test) does not apply. Otherwise the metric test with the depth picture,
  // when web/clips/<bg>.json has its scale, unless clip.json says "occlusion": "off" (an uncertain camera) and there is no
  // ?occlusion=1. ?occlusion=metric forces the metric test, ?occlusion=0 turns both off.
  const occlusion = params.get('occlusion');
  const rows = await getOptionalJson(dir + 'depth/rows.json');
  const useRows = rows?.rows_ok === true && occlusion !== '0' && occlusion !== 'metric';
  const metric = !useRows && settings?.depth && occlusion !== '0' && (occlusion !== null || clip.occlusion !== 'off');
  const depthBitmap = useRows ? await getBitmap(dir + 'depth/rows.png') : metric ? await getBitmap(dir + 'depth/0000.png') : null;
  // The G-buffer for relighting the background (the gbuffer stage): ?gbuffer=estimated (default) or exact; ?bgrelight=0 off.
  const gbKind = params.get('gbuffer') ?? 'estimated';
  const gb = params.get('bgrelight') === '0' ? null : (await getOptionalJson(dir + 'gbuffer/gbuffer.json'))?.[gbKind] ?? null;
  const gbBitmaps = gb && await Promise.all([gb.depth, gb.normal].map(file => getBitmap(dir + 'gbuffer/' + file)));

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
  bg = { name, dir, clip, track, settings, light, lightFile };
  if (clip.confidence === 'low') overlay.hidden = false;  // so the user sees the hint without pressing H
  if (depthTex) gl.deleteTexture(depthTex);
  depthTex = null;
  if (depthBitmap) {
    depthTex = textureFrom(depthBitmap, 2);
    if (useRows) gl.uniform1f(u('rowsScale'), rows.scale);
    else gl.uniform1f(u('invZcMax'), settings.depth.inv_zc_max);
  }
  gl.uniform1i(u('useRows'), useRows ? 1 : 0);
  gl.uniform1i(u('useDepth'), depthTex && !useRows ? 1 : 0);
  bg.occlusion = depthTex ? (useRows ? 'rows' : 'metric') : null;
  bg.movers = movers && occlusion !== '0' && params.get('movers') !== '0';
  gl.uniform1i(u('useMovers'), bg.movers ? 1 : 0);
  if (movers) {
    gl.uniform4fv(u('moversRect'), movers.layer);
    gl.uniform1f(u('moversScale'), movers.scale);
    gl.uniform3f(u('moversCode'), movers.row_code.offset, movers.row_code.span, movers.row_code.rows);
  }
  bg.rowsAvailable = rows?.rows_ok === true;
  for (const t of gbTex) gl.deleteTexture(t);
  gbTex = gbBitmaps ? gbBitmaps.map((bitmap, k) => textureFrom(bitmap, 4 + k)) : [];
  if (gb) gl.uniform1f(u('gInvZcMax'), gb.inv_zc_max);
  bg.gbuffer = gb ? gbKind : null;
  gl.deleteTexture(litTex);
  litTex = newTexture(6);  // the light pass's result, one texel per 2 x 2 picture pixels (it is soft anyway)
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, Math.ceil(clip.width / 2), Math.ceil(clip.height / 2), 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
  gl.bindFramebuffer(gl.FRAMEBUFFER, litFbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, litTex, 0);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  litKey = null;
  lastNow = lastIndex = index = null;

  const cam = clip.camera, A = clip.atlas;
  canvas.width = clip.width;
  canvas.height = clip.height;
  gl.viewport(0, 0, clip.width, clip.height);
  gl.uniform2f(u('atlasSize'), A.width, A.height);
  gl.uniform4fv(u('bgRect'), A.background);
  gl.uniform4fv(u('codeRect'), A.frame_code);
  gl.uniform1f(u('h'), cam.h);
  gl.uniform2f(u('c'), cam.cx, cam.cy);
}

// Set-up: the few values estimation gets wrong, corrected once per pair with keys, then frozen.
// Estimate < web/clips/<bg>.json ("setup", "objects") < localStorage (written by P).
const DEFAULT_SUN = [-0.5, Math.SQRT1_2, -0.5];  // 45 deg high, from the upper left behind the camera
const DEFAULT_SHADOW = [0.65, 0.65, 0.65];
// A prepared background whose clip.json version is above 1 was made again from another video: older saved values do not apply.
const storageKey = () => `setup:${bg.name}` + (bg.clip.version > 1 ? `:v${bg.clip.version}` : '');
function readStorage() {
  try { return JSON.parse(localStorage.getItem(storageKey())); } catch { return null; }
}
function estimated() {
  // A prepared background's sun and darkness come from its own shadows (the shadow stage, in clip.json); a rendered clip's
  // darkness was measured (tools/shadow_ratio.py, web/clips/<bg>.json) and wins.
  return { theta_deg: bg.clip.camera.theta_deg, f: bg.clip.camera.f, sun: bg.clip.sun ?? DEFAULT_SUN,
           shadow: bg.settings?.shadow ?? (bg.clip.shadow_source === 'estimated' ? bg.clip.shadow : DEFAULT_SHADOW), object_height: obj.clip.object_height,
           light: 'sun', lamp: null };  // light: 'sun' or 'lamp'; lamp: [X, Z, height] in metres, see LAMP_KEYS
}
// ?lamp=X,Z,height (metres): start with the lamp there, over the saved values.
const lampParam = params.has('lamp') ? params.get('lamp').split(',').map(Number) : null;
if (lampParam && (lampParam.length !== 3 || !lampParam.every(Number.isFinite))) fail(`lamp=${params.get('lamp')}: use lamp=X,Z,height in metres`);
function loadSetup(keepScene) {  // keepScene: an object-only switch keeps the unsaved background values
  const flat = saved => saved ? { ...saved.setup, ...saved.objects?.[obj.name] } : {};
  const fresh = { ...estimated(), ...flat(bg.settings), ...flat(readStorage()), ...(lampParam && { light: 'lamp', lamp: lampParam }) };
  setSetup(keepScene ? { ...setup, object_height: fresh.object_height } : fresh);
}
// Where the shadow's direction on screen comes from: 'estimated' (the shadow stage found it), 'not visible' (it looked and
// found none, so the default), or null (set by hand, saved, or a rendered clip's sun).
const sunFrom = () => !bg.clip.sun_source ? null : setup.sun === bg.clip.sun && bg.clip.sun_source === 'estimated' ? 'estimated'
  : setup.sun === DEFAULT_SUN && bg.clip.sun_source === 'default' ? 'not visible' : null;
function setSetup(values) {  // also used by scripts: window.setSetup({...window.setup, f: 1244.44})
  setup = window.setup = values;
  document.getElementById('save').hidden = true;  // its text would be stale
  const theta = setup.theta_deg * Math.PI / 180;
  gl.uniform1f(u('f'), setup.f);
  gl.uniform1f(u('cosT'), Math.cos(theta));
  gl.uniform1f(u('sinT'), Math.sin(theta));
  setPpm();
  setShadow(setup.sun, setup.shadow);
  sunIcon.hidden = setup.light === 'lamp';
}
window.setSetup = setSetup;
// A taller object H at the same camera height h: fewer tile pixels per metre.
const setPpm = () => gl.uniform1f(u('ppm'), obj.clip.tile.px_per_m * (obj.clip.object_height / setup.object_height));
function setShadow([dx, dy, dz], shadow) {
  const sunLen = Math.hypot(dx, dz);
  // p: horizontal unit vector at a right angle to the sun, with positive X so the picture is not mirrored.
  gl.uniformMatrix2fv(u('sunCard'), false, [-dz / sunLen, dx / sunLen, -dx / dy, -dz / dy]);
  gl.uniform3fv(u('shadowRatio'), params.get('shadow') === '0' ? [1, 1, 1] : shadow);  // ?shadow=0: no cast shadow
}

// The user's light turn (keys ; ' 9 0, L resets): compass and height change in degrees, on top of the clip's light.
const [turnCompass = 0, turnHeight = 0] = (params.get('turn') ?? '').split(',').map(v => +v || 0);  // ?turn=90,0
let turn = [turnCompass, turnHeight];
const turned = sun => {
  if (!turn[0] && !turn[1]) return sun;  // exactly the clip's light, so the picture stays identical
  const [a, e] = sunAngles(sun);
  return toSun(a + turn[0] * deg, clamp(e + turn[1] * deg, [2 * deg, 89 * deg]));
};

// Changing light (web/README.md): background frame i is lit by light.json frame i, strengths relative to frame 0.
// Without light.json the clip's light is the set-up sun at full strength in every frame.
// The frame-0 shadow ratio r = sky / (sky + sun x cos) per channel on flat ground gives the sun-to-sky part sunPart.
// The ratios are sRGB values; light adds up in linear values, so they go through a 2.2 power first.
const lin = x => x ** 2.2, srgb = x => x ** (1 / 2.2);
function setLightAt(i) {
  const L0 = bg.light?.[0] ?? { sun_strength: 1, sky_strength: 1 }, L = bg.light?.[i] ?? L0;
  const sun0 = L0.sun ?? setup.sun;  // an estimated light.json has no sun: the set-up sun, the same in every frame
  const sunDir = turned(L.sun ?? setup.sun), cos = Math.max(0, sunDir[1]);
  const q = setup.shadow.map(r => 1 / lin(Math.min(0.99, r)) - 1);  // sun / sky on the ground at frame 0; 1 (no sun) would give 0 / 0 below
  // An estimated ground gain G is split by a rule (brightness alone cannot): the sky stays and the sun changes,
  // G = (1 + k q) / (1 + q); a gain below the sky's own share dims the sky too, with no sun left.
  const k = q.map((x, c) => L.gain ? Math.max(0, (L.gain[c] * (1 + x) - 1) / x) : L.sun_strength);
  const s = q.map((x, c) => L.gain ? Math.min(1, L.gain[c] * (1 + x)) : L.sky_strength);
  const sunPart = q.map(x => x / sun0[1]);  // sun / sky on a surface facing the sun, frame 0
  setShadow(sunDir, sunPart.map((x, c) => srgb(s[c] / (s[c] + k[c] * x * cos))));
  // The object's unlit side gets light bounced off the ground too, so its ambient part follows the ground's brightness.
  gl.uniform3fv(u('ambient'), sunPart.map((x, c) => (s[c] + k[c] * x * cos) / (1 + x * sun0[1])));
  // Without normals only that part stays: one gain per channel for the whole object.
  gl.uniform3fv(u('sun'), sunPart.map((x, c) => obj.normals ? x * k[c] : 0));
  const lampOn = setup.light === 'lamp';
  if (lampOn) {  // the lamp in place of the sun: the same parts with k = 1 (a lamp's strength is constant) and its "cos" at the foot
    const [lx, lz, ly] = setup.lamp, dF = Math.hypot(lx - state.x, ly, lz - state.z), cosF = Math.max(0, ly / Math.max(dF, 0.001)) * fall(dF);  // a lamp at the foot: no NaN
    setShadow(sunDir, sunPart.map((x, c) => srgb(s[c] / (s[c] + x * cosF))));  // its card goes unused: the shader's lamp branch
    gl.uniform3fv(u('ambient'), sunPart.map((x, c) => (s[c] + x * cosF) / (1 + x * sun0[1])));
    gl.uniform3fv(u('sun'), sunPart.map(x => obj.normals ? x : 0));
    gl.uniform3f(u('lamp'), lx, ly, lz);
    gl.uniform3fv(u('bgLampK'), sunPart);
  }
  gl.uniform3fv(u('sun0'), sunPart.map(x => obj.normals ? x : 0));
  gl.uniform3fv(u('sunDir'), sunDir);
  gl.uniform3fv(u('sunDir0'), sun0);
  // The background: the same sky and sun parts, the clip's own sun of this frame against the user's.
  const bgRelit = !!bg.gbuffer && (lampOn || turn[0] || turn[1]);
  gl.uniform1i(u('bgRelit'), bgRelit ? 1 : 0);
  if (!bgRelit) return;
  gl.uniform3fv(u('bgSky'), s);
  gl.uniform3fv(u('bgSunK'), sunPart.map((x, c) => x * k[c]));
  const bgSun = L.sun ?? setup.sun, key = [...sunDir, ...bgSun, setup.f, setup.theta_deg, ...(lampOn ? ['lamp', ...setup.lamp] : [])].join();
  if (key === litKey) return;  // the light pass depends only on the two lights and the camera: redo it when they change
  litKey = key;
  gl.uniform3fv(u('bgSunDir'), bgSun);
  gl.activeTexture(gl.TEXTURE6);
  gl.bindTexture(gl.TEXTURE_2D, null);  // a texture cannot be read while it is drawn into
  gl.bindFramebuffer(gl.FRAMEBUFFER, litFbo);
  gl.viewport(0, 0, Math.ceil(bg.clip.width / 2), Math.ceil(bg.clip.height / 2));
  gl.uniform1i(u('litPass'), 1);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
  gl.uniform1i(u('litPass'), 0);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.viewport(0, 0, bg.clip.width, bg.clip.height);
  gl.bindTexture(gl.TEXTURE_2D, litTex);
}
gl.uniform1f(u('horizonRow'), -1e6);

const horizon = () => bg.clip.camera.cy - setup.f * Math.tan(setup.theta_deg * Math.PI / 180);
const thetaFor = (row, f) => Math.atan((bg.clip.camera.cy - row) / f) * 180 / Math.PI;
const toSun = (az, el) => [Math.cos(el) * Math.sin(az), Math.sin(el), Math.cos(el) * Math.cos(az)];
const sunAngles = ([x, y, z]) => [Math.atan2(x, z), Math.atan2(y, Math.hypot(x, z))];  // compass angle, height (radians)
const deg = Math.PI / 180;
let horizonUntil = 0;  // the horizon line shows until this time (ms)

// Key: [character, what it changes, step, function(setup, step) -> changed values]. Shift: a ten times smaller step.
const SETUP_KEYS = {
  BracketLeft: ['[', 'horizon up', 1, (s, d) => ({ theta_deg: thetaFor(horizon() - d, s.f) })],
  BracketRight: [']', 'horizon down', 1, (s, d) => ({ theta_deg: thetaFor(horizon() + d, s.f) })],
  Minus: ['-', 'object smaller (m)', 0.01, (s, d) => ({ object_height: Math.max(0.01, s.object_height - d) })],
  Equal: ['=', 'object larger (m)', 0.01, (s, d) => ({ object_height: s.object_height + d })],
  Comma: [',', 'field of view wider: f down (px)', 10, (s, d) => ({ f: Math.max(50, s.f - d), theta_deg: thetaFor(horizon(), Math.max(50, s.f - d)) })],
  Period: ['.', 'field of view narrower: f up (px)', 10, (s, d) => ({ f: s.f + d, theta_deg: thetaFor(horizon(), s.f + d) })],
  Digit7: ['7', 'shadow darker', 0.02, (s, d) => ({ shadow: s.shadow.map(r => Math.max(0.3, r - d)) })],
  Digit8: ['8', 'shadow lighter', 0.02, (s, d) => ({ shadow: s.shadow.map(r => Math.min(0.99, r + d)) })],  // 1: no sun to split
};

// Light keys: [character, what it does, step in degrees, [compass, height] sign]. They turn the light for shadow and
// shading together, on every clip; P makes the turned sun the pair's set-up sun (not for a clip with light.json).
const LIGHT_KEYS = {
  Semicolon: [';', 'light turns left', 5, [-1, 0]],
  Quote: ["'", 'light turns right', 5, [1, 0]],
  Digit9: ['9', 'light lower, longer shadow', 2, [0, -1]],
  Digit0: ['0', 'light higher, shorter shadow', 2, [0, 1]],
};
// In Lamp mode (K) the light keys move the lamp: [character, what it does, step in metres, [X, Z, height] sign].
const LAMP_KEYS = {
  Semicolon: [';', 'lamp left', 0.25, [-1, 0, 0]],
  Quote: ["'", 'lamp right', 0.25, [1, 0, 0]],
  Digit5: ['5', 'lamp nearer', 0.25, [0, -1, 0]],
  Digit6: ['6', 'lamp farther', 0.25, [0, 1, 0]],
  Digit9: ['9', 'lamp lower', 0.1, [0, 0, -1]],
  Digit0: ['0', 'lamp higher', 0.1, [0, 0, 1]],
};
const LAMP_LIMITS = [[-10, 10], [0.5, 40], [0.2, 10]];
// Rounded to 1 mm so key presses there and back end where they started.
const lampAt = v => v.map((x, i) => clamp(Math.round(x * 1000) / 1000, LAMP_LIMITS[i]));
const lampStart = () => lampAt([state.x - 1.5, state.z - 1.0, 2.0]);  // 1.5 m left of the object, 1 m nearer, 2 m high
const sunIcon = document.getElementById('sun');
function setTurn(compassDeg, heightDeg) {  // also used by scripts: window.setTurn(90, 0)
  // Rounded to 0.1 deg so key presses there and back end at exactly 0; the height stops where the light stops (2 to 89).
  const e0 = sunAngles(bg.light?.[0]?.sun ?? setup.sun)[1] / deg, round = v => Math.round(v * 10) / 10;
  turn = [round(compassDeg), round(clamp(e0 + heightDeg, [2, 89]) - e0)];
  // shortcut: the icon shows a light.json clip's frame-0 sun, not the moving one; update it per frame when a clip whose sun
  // turns (lawn-sunmove-v1) is shown with the icon.
  // The icon: the light seen from above, centre = straight overhead, rim = on the horizon, up = away from the camera.
  const [x, y, z] = turned(bg.light?.[0]?.sun ?? setup.sun), r = 22 * Math.acos(Math.min(1, y)) / (Math.PI / 2) / (Math.hypot(x, z) || 1);
  sunIcon.firstElementChild.style.transform = `translate(${x * r}px, ${-z * r}px)`;
  sunIcon.classList.toggle('turned', !!(turn[0] || turn[1]));
}
window.setTurn = setTurn;

function saveText() {  // the form of web/clips/<bg>.json, for tools/save_setup.py
  const { theta_deg, f, sun, shadow, light, lamp, object_height } = setup;
  return { setup: { theta_deg, f, sun, shadow, light, lamp }, objects: { [obj.name]: { object_height } } };
}
function save() {
  // Only in Sun mode: a new sun height would change sunPart, the lamp's strength, so saving would change the Lamp picture.
  if (setup.light !== 'lamp' && !bg.light?.[0]?.sun && (turn[0] || turn[1])) { setSetup({ ...setup, sun: turned(setup.sun) }); setTurn(0, 0); }
  const text = saveText();
  try {
    const old = readStorage();
    localStorage.setItem(storageKey(), JSON.stringify({ ...text, objects: { ...old?.objects, ...text.objects } }));
  } catch { /* no storage (private window): the text box still has the values */ }
  const box = document.getElementById('save');
  box.hidden = false;
  box.querySelector('textarea').value = JSON.stringify(text);
  box.querySelector('p').textContent = `Copy into: .venv/bin/python tools/save_setup.py ${bg.name}`;
}
document.querySelector('#save button').addEventListener('click', e => {
  navigator.clipboard.writeText(document.querySelector('#save textarea').value);
  e.target.blur();
});
document.getElementById('help').textContent = 'Set-up keys (Shift: ten times smaller steps): ' +
  Object.values(SETUP_KEYS).map(([key, what, step]) => `${key} ${what} ${step}`).join(' | ') +
  ' | P save | R back to the estimates | Light keys: ' +
  Object.values(LIGHT_KEYS).map(([key, what, step]) => `${key} ${what} ${step}`).join(' | ') + ' | L back to the clip\'s light' +
  ' | K Sun or Lamp | Lamp keys (m): ' + Object.values(LAMP_KEYS).map(([key, what, step]) => `${key} ${what} ${step}`).join(' | ') +
  ' | L lamp back beside the object';

// Switches run one after another, so ten quick key presses cannot load two clips at once.
// `wanted` is the last requested pair, so each press moves on from it, not from the pair still loading.
let switching = Promise.resolve(), wanted = null;
const objSelect = document.getElementById('obj'), bgSelect = document.getElementById('bg');
objSelect.innerHTML = OBJS.map(n => `<option>${n}</option>`).join('');
bgSelect.innerHTML = BGS.map(n => `<option>${n}</option>`).join('');

let pending = 0;  // switches queued or loading; the embed report waits for them (the old pair would undo a pick)
function switchTo(objName, bgName, reload = false) {  // reload: the same background again, keeping the set-up (setSwitch)
  wanted = { obj: objName, bg: bgName };
  pending++;
  switching = switching.then(async () => {
    for (const name of [objName, bgName]) if (name !== 'live' && !DIRS[name])
      throw new Error(`${name} is not in web/clips.json or web/clips.local.json: run tools/build_catalog.py`);
    const newBg = reload || bgName !== bg?.name;
    if (objName !== obj?.name) await loadObject(objName);
    if (newBg) await loadBackground(bgName);
    if (reload) setSetup(setup);
    else loadSetup(!newBg && setup !== null);
    if (newBg) {
      const [fu, fv] = project(state.x, 0, state.z);
      if (!(fu >= 0 && fu < bg.clip.width && fv >= 0 && fv < bg.clip.height))
        Object.assign(state, bg.track ? { x: bg.track[0].x, z: bg.track[0].z } : { x: 0, z: 8 });
      if (!capturing) {
        frameHandle = video.requestVideoFrameCallback(onVideoFrame);
        await video.play();
      }
    }
    errorText = '';
    showLoaded();
  }).catch(e => {
    fail(e.message);
    if (!obj || !bg) return;
    if (setup) loadSetup(true);  // the object may have changed before the background failed
    wanted = { obj: obj.name, bg: bg.name };  // the next key press moves on from what is on screen
    showLoaded();
  }).finally(() => pending--);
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
  setTurn(...turn);  // the icon shows the new background's light
  if (embed && pending <= 1) report();  // this switch is the last one queued
}
window.switchTo = switchTo;
// The studio's Show switches (shadow, mask, occlusion, light, bgrelight: the address switches above) without reloading the page.
window.setSwitch = values => {  // {name: value}, null removes the switch; one reload for all of them
  for (const [name, value] of Object.entries(values)) if (value === null) params.delete(name); else params.set(name, value);
  gl.uniform1i(u('hardMask'), params.get('mask') === 'hard' ? 1 : 0);
  return switchTo(wanted.obj, wanted.bg, true);
};
window.idle = () => switching;  // resolves when every queued switch is done
objSelect.addEventListener('change', () => { objSelect.blur(); switchTo(objSelect.value, wanted.bg); });
bgSelect.addEventListener('change', () => { bgSelect.blur(); switchTo(wanted.obj, bgSelect.value); });
const next = (list, name) => list[(list.indexOf(name) + 1) % list.length];

function upload() {
  gl.activeTexture(gl.TEXTURE0);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, video);
}

// Draw background frame `index` with object frame `index` mod the object's loop length.
function draw(index) {
  const s = obj.sheet, k = index % s.frames;
  gl.uniform4f(u('objRect'), (k % s.columns) * s.tile, Math.floor(k / s.columns) * s.tile, s.tile, s.tile);
  gl.uniform2f(u('pos'), state.x, state.z);
  gl.uniform1f(u('horizonRow'), performance.now() < horizonUntil ? horizon() : -1e6);
  gl.uniform1i(u('showCode'), 0);
  const relit = bg.light || turn[0] || turn[1] || setup.light === 'lamp';
  gl.uniform1i(u('relit'), relit ? 1 : 0);
  gl.uniform1i(u('lampOn'), setup.light === 'lamp' ? 1 : 0);
  if (relit) setLightAt(index);
  else {
    setShadow(setup.sun, setup.shadow);  // after L, back to exactly the uniforms the set-up gives
    gl.uniform1i(u('bgRelit'), 0);
  }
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
  if (e.ctrlKey || e.metaKey || e.altKey) return;  // browser shortcuts such as Ctrl+- (zoom) and Ctrl+R
  const k = SETUP_KEYS[e.code];
  if (k && setup) {  // acts on every repeat while the key is held
    setSetup({ ...setup, ...k[3](setup, e.shiftKey ? k[2] / 10 : k[2]) });
    if (['BracketLeft', 'BracketRight', 'Comma', 'Period'].includes(e.code)) horizonUntil = performance.now() + 1500;
    overlay.hidden = false;
    showInfo();
  }
  const lk = LIGHT_KEYS[e.code], lamp = setup?.light === 'lamp';
  if (lk && setup && !lamp) {
    const d = e.shiftKey ? lk[2] / 10 : lk[2];
    setTurn(turn[0] + lk[3][0] * d, turn[1] + lk[3][1] * d);
    showInfo();
  }
  const mk = LAMP_KEYS[e.code];
  if (mk && setup && lamp) {  // acts on every repeat, like the light keys
    const d = e.shiftKey ? mk[2] / 10 : mk[2];
    setSetup({ ...setup, lamp: lampAt(setup.lamp.map((v, i) => v + mk[3][i] * d)) });
    showInfo();
    if (embed) report();  // the Stage must learn it even while a capture holds the page's own reports
  }
  if (e.repeat) return keys.add(e.code);
  if (e.code === 'KeyK' && setup) {
    setSetup({ ...setup, light: lamp ? 'sun' : 'lamp', lamp: setup.lamp ?? lampStart() });
    showInfo();
    if (embed) report();
  }
  if (e.code === 'KeyL' && setup && lamp) { setSetup({ ...setup, lamp: lampStart() }); showInfo(); if (embed) report(); }
  if (e.code === 'KeyL' && setup && !lamp) { setTurn(0, 0); showInfo(); }
  if (e.code === 'KeyP' && setup) save();
  if (e.code === 'KeyR' && setup) { setSetup(estimated()); setTurn(0, 0); showInfo(); }
  if (e.code === 'KeyH') { overlay.hidden = !overlay.hidden; showInfo(); }
  if (e.code === 'KeyO' && !embed) switchTo(next(OBJS, wanted.obj), wanted.bg);
  if (e.code === 'KeyB' && !embed) switchTo(wanted.obj, next(BGS, wanted.bg));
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
  const [az, el] = sunAngles(turned(setup.sun));
  const shadowDefault = setup.sun === DEFAULT_SUN || setup.shadow === DEFAULT_SHADOW ? '  shadow: default' : '';
  const shadowFrom = sunFrom();
  const shadowLine = shadowFrom === 'estimated' ? `\nshadow: estimated from the scene's shadows (confidence ${bg.clip.sun_confidence})`
    : shadowFrom === 'not visible' ? "\nshadow direction: not visible in this scene, set it with ; and '" : '';
  const uncertain = bg.clip.confidence === 'low' ? '\ncamera uncertain: press [ and ] to set the horizon' : '';
  const lf = bg.lightFile, gain = bg.light?.[index]?.gain;
  const lightLine = lf?.source === 'estimated' ? `\nlight: estimated from the video, ${
    gain ? 'gain ' + gain.map(g => g.toFixed(3)).join(' ') : 'constant'}` : '';
  const bgLine = turn[0] || turn[1] ? `\nbackground: ${bg.gbuffer ? `relit from the ${bg.gbuffer} G-buffer`
    : `not relit (no ${params.get('gbuffer') ?? 'estimated'} G-buffer: prep/gbuffer.py; or ?bgrelight=0)`}` : '';
  const prepared = bg.clip.prepared ? `${uncertain}${bg.occlusion === 'rows' ? '\nhiding behind things: by ground row (no camera needed)' : ''}${bg.clip.movers ? `\nmoving things: ${bg.clip.movers.path === 'frame_diff' ? (bg.movers ? 'hide the object, frame by frame' : 'found, test off') : 'none (estimated once)'}` : ''}\ncamera: estimated (${bg.clip.scale_source ?? ''})${(bg.clip.warnings ?? []).map(w => '\nwarning: ' + w).join('')}` : '';
  overlay.textContent = `${errorText}object ${obj.name}  background ${bg.name}
X ${state.x.toFixed(2)}  Z ${state.z.toFixed(2)}  ${(1000 / ms).toFixed(1)} fps
foot u ${fu.toFixed(3)}  v ${fv.toFixed(3)}
${angle}${prepared}${shadowLine}${lightLine}${bgLine}${obj.normalsNote ? '\nnote: ' + obj.normalsNote : ''}${obj.live ? `\nlive object: ${obj.live.source}, method ${obj.live.method}, ${obj.live.found ? `height ${(obj.clip.tile.px_per_m * obj.clip.object_height).toFixed(1)} tile px` : 'not found yet'}` : ''}
${setup.light === 'lamp' ? `lamp X ${setup.lamp[0].toFixed(2)}  Z ${setup.lamp[1].toFixed(2)}  height ${setup.lamp[2].toFixed(2)} m (K: back to the sun, L: beside the object)\n` : ''}horizon row ${horizon().toFixed(3)}  theta ${setup.theta_deg.toFixed(4)} deg  f ${setup.f.toFixed(2)} px
object height ${setup.object_height.toFixed(3)} m  (H / h ${(setup.object_height / bg.clip.camera.h).toFixed(4)})
${turn[0] || turn[1] ? `light turned ${turn[0].toFixed(1)} deg, height ${turn[1].toFixed(1)} deg (L resets)  ` : ''}${bg.light?.[0]?.sun ? 'sun: from light.json, frame-0' : `sun compass ${(az / deg).toFixed(2)} deg  height ${(el / deg).toFixed(2)} deg `} shadow ${setup.shadow.map(r => r.toFixed(3)).join(' ')}${shadowDefault}`;
}

// Benchmark: replay track.json for 600 presented video frames and time them, and the screen refreshes drawn meanwhile.
const bench = params.has('bench');
const BENCH_FRAMES = 600;
const frameMs = [], displayMs = [];  // time between new video frames; time between screen refreshes (drawn or not)
let skipped = 0, repeated = 0, lastIndex = null;
// per presented video frame: [video frame, time in ms, meta.presentedFrames, callback delay, upload, first draw (ms, CPU side),
// GPU ms of upload + first draw or null]
const benchLog = window.benchLog = [];
const timer = bench ? gl.getExtension('EXT_disjoint_timer_query_webgl2') : null;  // GPU time of upload + draw, if offered
let query = null, queryOpen = null, queryRow = null;

function showBench() {
  const ext = gl.getExtension('WEBGL_debug_renderer_info');
  const renderer = ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
  const stats = ms => { const s = [...ms].sort((a, b) => a - b), pick = q => +s[Math.min(s.length - 1, Math.floor(q * s.length))].toFixed(2);
    return { median: pick(0.5), p95: pick(0.95), max: s.at(-1) }; };
  const video = stats(frameMs), display = stats(displayMs);
  const software = /SwiftShader|llvmpipe/i.test(renderer);
  const box = document.getElementById('bench');
  box.hidden = false;
  box.innerHTML = `${software ? '<p class="warn">Software rendering: these timings do not reflect a graphics chip.</p>' : ''}
<p>video frames: median ${video.median} ms, 95th percentile ${video.p95} ms, max ${video.max.toFixed(2)} ms,
skipped ${skipped}, shown twice ${repeated}; screen refreshes: median ${display.median} ms, 95th percentile
${display.p95} ms, max ${display.max.toFixed(2)} ms; renderer: ${renderer}</p><textarea readonly></textarea>`;
  box.querySelector('textarea').value = JSON.stringify({ fps_target: bg.clip.fps, frame_ms: frameMs, display_ms: displayMs, renderer });
  window.benchResult = { skipped, repeated, renderer, ...video,
                         display_median: display.median, display_p95: display.p95, display_max: display.max };
}

// The atlas video is the only clock for what is shown: each new video frame is uploaded once, when it is presented
// (onVideoFrame), and the picture is drawn on every screen refresh with the newest frame (onRefresh), so the keys
// respond at the display's rate even on a 25 fps clip. index: the uploaded video frame, null until one arrived.
let capturing = false, lastNow = null, index = null, lastRefresh = null, lastDrawn = null, lastDraw = null;

function onVideoFrame(now, meta) {
  if (capturing) return;
  const { fps, frames } = bg.clip;
  index = Math.round(meta.mediaTime * fps) % frames;
  if (bench) {
    if (lastIndex !== null) {
      const step = (index - lastIndex + frames) % frames;
      if (step === 0) repeated++;
      else skipped += step - 1;
      frameMs.push(now - lastNow);
    }
    lastIndex = index;
  }
  lastNow = now;

  const t0 = performance.now();
  if (query && gl.getQueryParameter(query, gl.QUERY_RESULT_AVAILABLE)) {  // a disturbed ("disjoint") timing is dropped
    if (!gl.getParameter(timer.GPU_DISJOINT_EXT)) queryRow[6] = gl.getQueryParameter(query, gl.QUERY_RESULT) / 1e6;
    gl.deleteQuery(query);
    query = null;
  }
  if (timer && !query && !queryOpen) {  // one query in flight at a time; onRefresh ends it after the next draw
    queryOpen = gl.createQuery();
    gl.beginQuery(timer.TIME_ELAPSED_EXT, queryOpen);
  }
  upload();
  if (bench) {
    benchLog.push([index, now, meta.presentedFrames, t0 - now, performance.now() - t0, null, null]);
    if (queryOpen) queryRow = benchLog.at(-1);
  }

  if (bench && frameMs.length >= BENCH_FRAMES) { video.pause(); showBench(); return; }
  frameHandle = video.requestVideoFrameCallback(onVideoFrame);
}

function onRefresh(now) {
  if (capturing) return;
  requestAnimationFrame(onRefresh);
  const dt = lastRefresh === null ? 0 : Math.min(0.1, (now - lastRefresh) / 1000);  // a hidden tab pauses rAF: no jump
  if (bench && lastRefresh !== null && index !== null && !window.benchResult) displayMs.push(now - lastRefresh);
  lastRefresh = now;
  if (bench) { if (index !== null && bg.track) Object.assign(state, { x: bg.track[index].x, z: bg.track[index].z }); }
  else move(dt);
  if (obj?.live?.fresh && setup) { obj.live.fresh = false; keyLive(); }
  if (index === null) return;  // no frame of this background uploaded yet
  // Draw only when the picture would change: the canvas keeps the last one (preserveDrawingBuffer). Drawing on every
  // refresh with nothing new made video frames arrive late in headless runs (plan 016: 95th percentile 50 ms, not 33.4).
  const drawn = [index, state.x, state.z, turn[0], turn[1], setup, obj, performance.now() < horizonUntil, liveFrame];
  if (lastDrawn && drawn.every((v, k) => v === lastDrawn[k])) return;
  lastDrawn = drawn;

  const t0 = performance.now();
  draw(index);
  if (obj?.live) liveState();
  const row = benchLog.at(-1);
  if (row && row[5] === null) row[5] = performance.now() - t0;
  if (queryOpen) { gl.endQuery(timer.TIME_ELAPSED_EXT); query = queryOpen; queryOpen = null; }

  if (lastDraw !== null) fpsWindow.push(now - lastDraw);  // the overlay's fps: pictures drawn, not screen refreshes
  lastDraw = now;
  if (fpsWindow.length > 30) fpsWindow.shift();
  showInfo();
  if (embed && !pending && now - lastReport > 200) report();
}
requestAnimationFrame(onRefresh);

// ?embed=1: the page's state for the studio, at most five times a second while the picture changes, and after each switch.
let lastReport = -1e9;
function report() {
  lastReport = performance.now();
  const ms = fpsWindow.reduce((a, b) => a + b, 0) / fpsWindow.length;
  parent.postMessage({ type: 'state', error: errorText.trim(), obj: obj?.name, bg: bg?.name,
    x: state.x, z: state.z, frame: index, fps: fpsWindow.length ? 1000 / ms : null, turn,
    setup: setup && { horizon_row: horizon(), f: setup.f, object_height: setup.object_height, shadow: setup.shadow,
                      sun_default: setup.sun === DEFAULT_SUN, shadow_default: setup.shadow === DEFAULT_SHADOW,
                      sun_from: sunFrom(), sun_confidence: bg.clip.sun_confidence ?? null, light: setup.light, lamp: setup.lamp },
    switches: Object.fromEntries(['shadow', 'mask', 'occlusion', 'light', 'bgrelight'].map(k => [k, params.get(k)])),
    occlusion: !!depthTex, occlusion_test: bg?.occlusion ?? null, movers: bg?.movers ?? null, depth_available: !!bg?.settings?.depth || !!bg?.rowsAvailable, gbuffer: bg?.gbuffer ?? null,
    live: obj?.live ? { source: obj.live.source, method: obj.live.method, found: obj.live.found, stats: obj.live.keyer.stats?.() ?? null } : null,
    light: bg?.lightFile?.source === 'estimated' ? (bg.light ? 'estimated' : 'steady') : bg?.light ? 'render' : 'steady',
  }, location.origin);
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

const lists = { obj: OBJS, bg: BGS };
const unknown = ['obj', 'bg'].filter(k => params.has(k) && !lists[k].includes(params.get(k))).map(k => `${k}=${params.get(k)}`);
const fromAddress = k => lists[k].includes(params.get(k)) ? params.get(k) : 'lawn-v1';
await switchTo(fromAddress('obj'), fromAddress('bg'));
window.ready = !errorText;
if (unknown.length) fail(`unknown clip ${unknown.join(', ')} (not in web/clips.json), showing lawn-v1`);
