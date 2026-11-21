// Live cut-out method: a green-screen key on the GPU (web/README.md, Live object).
// Distance to the key colour in CbCr (colour without brightness), alpha a linear ramp between t1 and t2, the key's
// share taken out of the colour (c - (1 - a) * key), remaining green spill clamped, output premultiplied.
export const DEFAULTS = { key: '00b140', t1: 0.05, t2: 0.4, spill: 0.5 };  // t1, t2 tuned on tools/check_live.mjs

const FRAG = `#version 300 es
precision highp float;
uniform sampler2D video;
uniform vec4 fit;             // video rectangle inside the tile, [x, y, width, height] in tile pixels, y down
uniform vec3 key;
uniform float t1, t2, spill;
out vec4 outColor;
vec2 cbcr(vec3 c) { float y = dot(c, vec3(0.299, 0.587, 0.114)); return vec2(0.564 * (c.b - y), 0.713 * (c.r - y)); }
void main() {
  vec2 t = (gl_FragCoord.xy - fit.xy) / fit.zw;  // the tile's row 0 is its top, and so is the video's
  if (any(lessThan(t, vec2(0.0))) || any(greaterThan(t, vec2(1.0)))) { outColor = vec4(0.0); return; }
  vec3 c = texture(video, t).rgb;
  float a = clamp((distance(cbcr(c), cbcr(key)) - t1) / (t2 - t1), 0.0, 1.0);
  vec3 o = clamp(c - (1.0 - a) * key, 0.0, 1.0);
  o.g = mix(o.g, min(o.g, max(o.r, o.b)), spill);
  outColor = vec4(min(o, vec3(a)), a);
}`;

export function create(gl, video, settings) {
  const prog = gl.createProgram();
  for (const [type, src] of [[gl.VERTEX_SHADER, `#version 300 es
void main() { gl_Position = vec4(vec2(gl_VertexID & 1, gl_VertexID >> 1) * 4.0 - 1.0, 0.0, 1.0); }`], [gl.FRAGMENT_SHADER, FRAG]]) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    gl.attachShader(prog, s);
  }
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
  const u = name => gl.getUniformLocation(prog, name);
  const UNIT = 7;  // the main shader uses units 0 to 6
  const tex = gl.createTexture();
  gl.activeTexture(gl.TEXTURE0 + UNIT);
  gl.bindTexture(gl.TEXTURE_2D, tex);
  for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR],
                        [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
  const set = s => {  // s: every setting, as in DEFAULTS
    const hex = String(s.key).replace('#', '');
    if (!/^[0-9a-f]{6}$/i.test(hex)) throw new Error(`live key colour ${s.key}: use six hex digits, such as 00b140`);
    gl.useProgram(prog);
    gl.uniform1i(u('video'), UNIT);
    gl.uniform3f(u('key'), ...[0, 2, 4].map(i => parseInt(hex.slice(i, i + 2), 16) / 255));
    gl.uniform1f(u('t1'), +s.t1);
    gl.uniform1f(u('t2'), Math.max(+s.t2, +s.t1 + 1e-3));
    gl.uniform1f(u('spill'), +s.spill);
  };
  set(settings);
  return {
    // Draws the keyed tile into the bound framebuffer (size x size); the caller restores its own program afterwards.
    frame(size) {
      const w = video.videoWidth, h = video.videoHeight, k = size / Math.max(w, h);
      gl.useProgram(prog);
      gl.activeTexture(gl.TEXTURE0 + UNIT);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, video);
      gl.uniform4f(u('fit'), (size - w * k) / 2, (size - h * k) / 2, w * k, h * k);  // whole frame, centred, aspect kept
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    },
    set,
    destroy() { gl.deleteTexture(tex); gl.deleteProgram(prog); },
  };
}
