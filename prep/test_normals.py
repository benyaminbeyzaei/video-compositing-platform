# Self-check of prep/normals/ on a disc: inflated, it is a half sphere, so its normals face the camera in the middle and
# point outwards near the edge; the camera's tilt turns them as expected; the time mean keeps a steady field unchanged.
# Run: prep/.venv/bin/python prep/test_normals.py
import os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from normals import smooth_in_time, to_world
from normals.inflate import inflate
from normals.model import from_depth

yy, xx = np.mgrid[:101, :101]
DISC = np.where(np.hypot(xx - 50, yy - 50) < 40, 255, 0).astype(np.uint8)


def test_inflated_disc():
    n = inflate(DISC)
    assert np.allclose(n[50, 50], [0, 0, -1], atol=0.05), n[50, 50]
    assert n[50, 85, 0] > 0.6 and n[15, 50, 1] > 0.6, (n[50, 85], n[15, 50])  # right edge points right, top edge up


def test_tilt():
    c, s = np.cos(np.radians(8)), np.sin(np.radians(8))
    assert np.allclose(to_world(np.array([0.0, 0.0, -1.0]), 8), [0, s, -c])


def test_depth_and_time_mean():
    n = from_depth(-np.hypot(xx - 50, yy - 50).astype(float), DISC)  # nearer in the middle: a cone towards the camera
    assert n[50, 70, 0] > 0.2 and n[50, 30, 0] < -0.2, (n[50, 70], n[50, 30])
    assert np.allclose(smooth_in_time([n, n, n], [DISC] * 3)[1], n)


if __name__ == "__main__":
    test_inflated_disc()
    test_tilt()
    test_depth_and_time_mean()
    print("ok")
