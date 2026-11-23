// Live method: pictures made by a live method on a GPU (live/README.md), streamed through tools/serve.py's
// /api/live/stream. Picked with ?live=gpu:<method>, which sets &method=remote. Two kinds, said by the GPU program:
// object_layer: each picture is the object's tile (premultiplied colour left, alpha right), drawn into the page's tile,
//   so the shader composes it with the background as any live object;
// frame: each picture is a finished frame, shown over the canvas; the tile stays empty.
// The keys held are sent up in both kinds. stats() gives what the Stage shows beside the picture.
export const DEFAULTS = {};

const FRAG = `#version 300 es
precision highp float;
uniform sampler2D pic;
uniform float size;
out vec4 outColor;
void main() {
  vec2 t = gl_FragCoord.xy / size;  // tile row 0 is the picture's top row
  outColor = vec4(texture(pic, vec2(t.x * 0.5, t.y)).rgb, texture(pic, vec2(0.5 + t.x * 0.5, t.y)).r);
}`;

const median = a => a.length ? [...a].sort((x, y) => x - y)[a.length >> 1] : null;
const recent = (list, value, n = 60) => { list.push(value); if (list.length > n) list.shift(); };

export function create(gl, video, settings, { source, fresh }) {
  const method = source.slice(4);  // gpu:<method>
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
  const UNIT = 7;  // the main shader uses units 0 to 6
  const tex = gl.createTexture();
  gl.activeTexture(gl.TEXTURE0 + UNIT);
  gl.bindTexture(gl.TEXTURE_2D, tex);
  for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR],
                        [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);

  // The frame kind's pictures, over the WebGL canvas.
  const screen = document.createElement('canvas');
  screen.style.cssText = 'position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; background: #000; display: none';
  gl.canvas.after(screen);

  let kind = null, picture = null, fps = 30, hello, refuse;
  const ready = new Promise((resolve, reject) => { hello = resolve; refuse = reject; });
  const arrivals = [], gpuMs = [], bytes = [], delays = [], rtts = [];
  let lastKeyT = null;
  const ws = new WebSocket(new URL('../api/live/stream', location.href).href.replace(/^http/, 'ws'));
  ws.binaryType = 'arraybuffer';
  ws.onopen = () => ws.send(JSON.stringify({ type: 'open', method, request: {} }));
  ws.onclose = e => { refuse(new Error('the GPU stream closed')); if (!closing) setTimeout(() => { throw new Error(`the GPU stream closed${e.reason ? ': ' + e.reason : ''}`); }); };
  ws.onmessage = async e => {
    if (typeof e.data === 'string') {
      const m = JSON.parse(e.data);
      if (m.type === 'error') { refuse(new Error(m.message)); throw new Error(m.message); }
      if (m.type === 'hello') { kind = m.kind; fps = m.fps; screen.style.display = kind === 'frame' ? 'block' : 'none'; hello(m); }
      if (m.type === 'pong') recent(rtts, performance.now() - m.t);
      return;
    }
    const data = new Uint8Array(e.data), cut = data.indexOf(10);
    const head = JSON.parse(new TextDecoder().decode(data.subarray(0, cut)));
    const bitmap = await createImageBitmap(new Blob([data.subarray(cut + 1)], { type: 'image/jpeg' }));
    const now = performance.now();
    recent(arrivals, now);
    recent(gpuMs, head.timings.step_ms + head.timings.encode_ms);
    recent(bytes, data.length - cut - 1);
    if (head.key_t !== null && head.key_t !== lastKeyT) {  // the first picture made after a key change
      lastKeyT = head.key_t;
      recent(delays, now - head.key_t, 20);
    }
    picture?.close();
    picture = bitmap;
    if (kind === 'frame') {
      if (screen.width !== bitmap.width) Object.assign(screen, { width: bitmap.width, height: bitmap.height });
      screen.getContext('2d').drawImage(bitmap, 0, 0);
    }
    fresh();
  };
  let closing = false;
  const ping = setInterval(() => ws.readyState === 1 && ws.send(JSON.stringify({ type: 'ping', t: performance.now() })), 1000);

  const held = new Set();
  const onKey = e => {
    if (!e.code || (e.type === 'keydown') === held.has(e.code)) return;
    if (e.type === 'keydown') held.add(e.code); else held.delete(e.code);
    if (ws.readyState === 1) ws.send(JSON.stringify({ type: 'keys', keys: [...held], t: performance.now() }));
  };
  addEventListener('keydown', onKey);
  addEventListener('keyup', onKey);

  return {
    frame(size) {
      if (kind !== 'object_layer' || !picture) { gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT); return; }
      gl.useProgram(prog);
      gl.activeTexture(gl.TEXTURE0 + UNIT);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, picture);
      gl.uniform1i(gl.getUniformLocation(prog, 'pic'), UNIT);
      gl.uniform1f(gl.getUniformLocation(prog, 'size'), size);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    },
    set() {},
    ready,  // the GPU program's hello: {kind, fps, object_height?}; rejects with its error
    // Over the last 60 pictures: received per second, the GPU node's time per picture (making and encoding it, median), bytes per picture (median);
    // the delay from a key change to the first picture made after it (median of the last 20); the round trip of a ping.
    stats: () => {
      const span = arrivals.length > 1 ? arrivals.at(-1) - arrivals[0] : 0, stalled = performance.now() - arrivals.at(-1) > 2000;
      return { kind, method, fps_target: fps, fps: stalled ? 0 : span ? (arrivals.length - 1) * 1000 / span : null, gpu_ms: median(gpuMs),
               bytes: median(bytes), delay_ms: median(delays), rtt_ms: median(rtts) };
    },
    destroy() {
      closing = true;
      ws.close();
      clearInterval(ping);
      removeEventListener('keydown', onKey);
      removeEventListener('keyup', onKey);
      screen.remove();
      picture?.close();
      gl.deleteTexture(tex);
      gl.deleteProgram(prog);
    },
  };
}
