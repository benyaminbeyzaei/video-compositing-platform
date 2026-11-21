# Checks prep/light/ground_ratio.py on synthetic frames: a brightness ramp is recovered, a steady clip gives constant light,
# and a bright blob moving over the ground does not change the result.
# Run: prep/.venv/bin/python prep/test_light.py      (prints ok)
import os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from light.ground_ratio import gains, ground_mask, light, smooth

rng = np.random.default_rng(0)
H, W, N = 60, 80, 40
ground = rng.uniform(60, 200, (H, W, 3))           # a textured ground
true = 1 - 0.5 * np.sin(np.linspace(0, np.pi, N))  # linear gain: 1 -> 0.5 -> 1
tint = np.array([1.0, 0.95, 0.85])                 # the dark middle is also warmer


def frames(blob=False, change=True):
    for i in range(N):
        g = (true[i] * tint ** (1 - true[i]) / 0.5) if change else np.ones(3)
        f = ground * g ** (1 / 2.2)                 # sRGB values scale by gain^(1/2.2)
        if blob:  # a white square crossing the ground
            x = 2 * i % (W - 10)
            f[30:40, x:x + 10] = 255
        yield np.clip(f + rng.normal(0, 0.5, f.shape), 0, 255).round().astype(np.uint8)


def test_ramp_recovered_with_tint():
    plate = ground.round().astype(np.uint8)
    g = gains(frames(), plate, ground_mask(plate, 0))
    g /= g[0]
    want = true[:, None] * tint ** (1 - true[:, None]) / 0.5
    want /= want[0]
    assert np.abs(g - want).max() < 0.01, np.abs(g - want).max()
    assert g[N // 2, 2] < g[N // 2, 0]              # the tint survives


def test_steady_is_constant():
    plate = ground.round().astype(np.uint8)
    g = smooth(gains(frames(change=False), plate, ground_mask(plate, 0)))
    out = light(g / g[0])
    assert out == {"source": "estimated", "constant": True, "frames": []}, out


def test_moving_blob_ignored():
    plate = ground.round().astype(np.uint8)
    mask = ground_mask(plate, 0)
    assert np.abs(gains(frames(blob=True), plate, mask) - gains(frames(), plate, mask)).max() < 0.01


def test_smooth_is_centred():
    assert np.allclose(smooth(np.array([0.0, 0, 5, 0, 0])), [5 / 3, 5 / 4, 1, 5 / 4, 5 / 3])


def test_sun_strength_inverts_ground_gain():
    from score_light import sun_strength
    ratio = np.array([0.61, 0.66, 0.78])
    q = 1 / ratio ** 2.2 - 1
    k = np.array([1.0, 0.25, 0.6])
    assert np.allclose(sun_strength((1 + k[:, None] * q) / (1 + q), ratio), k)


def test_mask_starts_below_horizon():
    plate = ground.round().astype(np.uint8)
    assert not ground_mask(plate, 20.5)[:20].any() and ground_mask(plate, 20.5)[20:].all()


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
    print("ok")
