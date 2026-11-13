# Self-check of the key, the time filter and the foot point on a synthetic object video.
# Run: prep/.venv/bin/python prep/test_object.py
import os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from object import backdrop, foot_and_height, key_alpha, time_filter

H = W = 128


def video():
    """A grey wall and floor, an orange box (rows 40-79, columns 50-69) and a grey shadow beside it on the floor."""
    y, x = np.mgrid[0:H, 0:W]
    back = np.where(y < 64, 150.0, 170.0)[..., None] + np.array([0.0, 3.0, 6.0]) + 0.1 * x[..., None]
    f = back.copy()
    f[85:95, 70:110] *= 0.5                                  # shadow: darker, same tone
    f[40:80, 50:70] = [180, 90, 40]                          # object
    frames = np.repeat(f[None], 6, 0)
    return np.clip(frames + np.random.default_rng(0).normal(0, 1, frames.shape), 0, 255).astype(np.uint8), back


def test_backdrop_fit():
    frames, back = video()
    assert np.abs(backdrop(frames) - back).mean() < 1.5


def test_key_keeps_object_drops_shadow():
    frames, _ = video()
    a = key_alpha(frames, backdrop(frames))
    assert a[:, 42:78, 52:68].min() == 1, "object not solid"
    assert a[:, 85:95, 72:110].max() == 0, "shadow kept"
    assert a[:, :30].max() == 0, "wall kept"


def test_time_filter_keeps_sure_parts_and_removes_a_pop():
    a = np.zeros((5, 20, 20))
    a[:, 5:15, 5:15] = 1
    a[:, 5:15, 15] = 0.5                                     # an edge column
    a[2, 5:15, 15] = 0.9                                     # one frame pops
    b = time_filter(a)
    assert (b[:, 6:14, 6:14] == 1).all() and (b[:, :, :3] == 0).all()
    assert np.allclose(b[2, 5:15, 15], 0.5)


def test_foot_and_height():
    a = np.zeros((3, 50, 50))
    a[:2, 10:30, 20:31] = 1                                  # the last frame is empty and is skipped
    assert foot_and_height(a) == ([25.5, 30.0], 20.0)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
