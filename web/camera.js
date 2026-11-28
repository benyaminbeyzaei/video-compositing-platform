// The virtual camera (web/README.md, Moving the camera): the filmed camera moved parallel to the ground by o = (oX, oZ)
// metres and zoomed by `zoom`, over a background seen as two flat surfaces, the ground and an upright backdrop at Z = zWall.
// The same formulas as platePixel and the card ray in the shader of web/main.js; web/test_camera.mjs tests them.
// cam: { f, h, cx, cy, theta_deg, W, H }, the filmed camera and its picture's size; pixels u right, v down.

const trig = cam => [Math.cos(cam.theta_deg * Math.PI / 180), Math.sin(cam.theta_deg * Math.PI / 180)];

// The object's foot at ground point (X, Z) seen from the camera at offset o with zoom: pixel (u, v), depth zc and pixels per
// metre. zoom 1 and o = (0, 0): the filmed camera.
export function footPixel(cam, zoom, [X, Z], [oX, oZ] = [0, 0]) {
  const [cosT, sinT] = trig(cam), fv = zoom * cam.f, x = X - oX, z = Z - oZ;
  const zc = cam.h * sinT + z * cosT;
  return { u: cam.cx + fv * x / zc, v: cam.cy + fv * (cam.h * cosT - z * sinT) / zc, zc, ppm: fv / zc };
}

// The units of a move, fixed when the camera goes home: forward D0 and side (the picture's width in metres at the start foot).
export function units(cam, zoom, zStart) {
  const [cosT, sinT] = trig(cam), zcStart = cam.h * sinT + zStart * cosT;
  return { zStart, zcStart, D0: Math.max(zStart, cam.h), side: zcStart * cam.W / (zoom * cam.f) };
}

// The backdrop stands at least 1.1 times the object's distance away, so a foot never slides.
export const wall = (un, posZ) => Math.max(1.5 * un.D0, 1.1 * posZ);

// The object's ground distance range that keeps its size between 0.05 and 4 times its start size.
function sizeRange(cam, un) {
  const [cosT, sinT] = trig(cam);
  return [(un.zcStart / 4 - cam.h * sinT) / cosT, (un.zcStart / 0.05 - cam.h * sinT) / cosT];
}

// The offset's limits with the object at posZ: { x: [lo, hi], z: [lo, hi] }; if lo > hi in z, hi wins.
export function limits(cam, un, posZ) {
  const [zNear, zFar] = sizeRange(cam, un);
  return { x: [-0.3 * un.side, 0.3 * un.side],
           z: [Math.max(-0.5 * un.D0, posZ - zFar), Math.min(0.6 * un.D0, posZ - zNear)] };
}
const clampTo = (v, [lo, hi]) => Math.min(Math.max(v, lo), hi);

// One refresh of dt seconds with right (L - J) and forward (I - K) each -1, 0 or 1: a quarter of the starting view per second.
export function step(cam, un, [oX, oZ], right, forward, dt, posZ) {
  const lim = limits(cam, un, posZ);
  return [clampTo(oX + right * dt * 0.25 * un.side, lim.x), clampTo(oZ + forward * dt * 0.25 * un.D0, lim.z)];
}

// The object's Z range with the camera at oZ, so its size stays in range seen from both cameras; walk: the page's own limits.
export function objectZ(cam, un, oZ, [lo, hi]) {
  const [zNear, zFar] = sizeRange(cam, un);
  return [Math.max(lo, zNear, zNear + oZ), Math.min(hi, zFar, zFar + oZ)];
}

// The filmed picture's pixel (u, v) that view pixel (x, y) shows: the ray meets the nearer of ground and backdrop.
// front: the spot is in front of the filmed camera; valid: also inside its picture.
export function sourcePixel(cam, zoom, [oX, oZ], zWall, x, y) {
  const [cosT, sinT] = trig(cam), fv = zoom * cam.f;
  const p = (x - cam.cx) / fv, q = (y - cam.cy) / fv;
  const down = q * cosT + sinT, fwd = cosT - q * sinT;
  const w = Math.max(down / cam.h, fwd / (zWall - oZ), 0);  // inverse distances: the larger is nearer
  const qz = 1 + w * oZ * cosT;
  const front = qz > 1e-6;
  if (!front) return { u: NaN, v: NaN, front, valid: false };
  const u = cam.cx + cam.f * (p + w * oX) / qz, v = cam.cy + cam.f * (q - w * oZ * sinT) / qz;
  return { u, v, front, valid: u >= 0 && u <= cam.W && v >= 0 && v <= cam.H };
}

// The ground point (X, Z) a view pixel shows, in the filmed camera's world (offset added back); null above the horizon.
export function groundAt(cam, zoom, [oX, oZ], x, y) {
  const [cosT, sinT] = trig(cam), fv = zoom * cam.f;
  const p = (x - cam.cx) / fv, q = (y - cam.cy) / fv, down = q * cosT + sinT;
  if (down <= 0) return null;
  const t = cam.h / down;
  return [t * p + oX, t * (cosT - q * sinT) + oZ];
}
