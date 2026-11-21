# Checks prep/shadow/scene.py on synthetic pictures: a textured ground with one darker patch of the same tone (a shadow) and
# one patch of another colour (soil): only the first is found, with its darkness; and the march casts a box's shadow away
# from the sun, so the search finds that sun. Run: prep/.venv/bin/python prep/test_shadow.py   (prints ok)
import numpy as np

from metric_depth import ground_zc, world_points
from shadow.scene import darkness, search, shadow_mask, sun_angles, sun_vector, predict, angle_diff

rng = np.random.default_rng(0)
h, w = 240, 320
ground = np.zeros((h, w), bool)
ground[60:] = True
lawn = np.array([90.0, 140.0, 60.0])
rgb = lawn * (1 + 0.15 * rng.standard_normal((h, w, 1))) * np.linspace(0.8, 1.1, h)[:, None, None]
rgb[100:140, 40:120] *= [0.55, 0.56, 0.65]          # shadow: darker, same tone, a little bluer
rgb[160:200, 200:280] = [120, 80, 50] * (1 + 0.15 * rng.standard_normal((40, 80, 1)))  # soil: another colour
rgb = np.clip(rgb, 0, 255)
m = shadow_mask(rgb, ground)
assert m[110:130, 50:110].mean() > 0.95, m[110:130, 50:110].mean()
assert m[165:195, 205:275].mean() < 0.05, m[165:195, 205:275].mean()
assert m.sum() < 1.3 * 40 * 80, m.sum()
r = darkness(rgb, m, ground)
assert np.allclose(r, [0.55, 0.56, 0.65], atol=0.05), r

# a 1 m box at 6 m in front of a camera 1.6 m high: its march shadow for a sun from the right falls to the left
cam = {"f": 300.0, "cx": w / 2, "cy": h / 2, "h": 1.6, "theta_deg": 10.0}
zc = ground_zc(cam, h, w).copy()
P = world_points(np.where(np.isfinite(zc), zc, 1.0), cam)
box = (np.abs(P[..., 0]) < 0.5) & (np.abs(P[..., 2] - 6) < 0.5) & np.isfinite(zc)  # its footprint on the ground
rows = np.nonzero(box.any(1))[0]
front = rows.max()  # the box's front face: the picture above its footprint up to 1 m, at the front's depth
zf = zc[front, int(cx := w / 2)]
for v in range(h):
    y = world_points(np.full((h, w), zf), cam)[v, int(cx)][1]
    if 0 <= y <= 1.0:
        cols = np.abs(world_points(np.full((h, w), zf), cam)[v, :, 0]) < 0.5
        zc[v, cols] = np.minimum(zc[v, cols], zf)
sun = sun_vector(90, 40)
g = np.isfinite(ground_zc(cam, h, w)) & (zc == ground_zc(cam, h, w))
obs = np.zeros((h, w), bool)
obs[g] = predict(P[g], zc, cam, sun)
assert obs.sum() > 50, obs.sum()
assert P[obs][:, 0].mean() < 0, "the shadow of a sun from the right falls to the left"
s, score, peak, _ = search(obs, g, zc, cam)
az, el = sun_angles(s)
assert angle_diff(az, 90) <= 15 and abs(el - 40) <= 10 and peak > 2, (az, el, score, peak)
print("ok")
