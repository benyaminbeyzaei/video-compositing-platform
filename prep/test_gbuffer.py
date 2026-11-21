# Self-check of prep/gbuffer/from_depth.py: a tilted plane seen by a known camera gives its own normal; the flat ground gives exactly
# (0, 1, 0); the sky gives no normal. Run: prep/.venv/bin/python prep/test_gbuffer.py
import os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gbuffer.from_depth import normals
from metric_depth import ground_mask, world_points

CAM = {"f": 600.0, "cx": 160, "cy": 90, "h": 1.6, "theta_deg": 10}


def plane_zc(n, d, h, w):
    """zc where each pixel's ray meets the plane n . X = d (the ray's point with zc = 1 is world_points(1))."""
    ray = world_points(np.ones((h, w)), CAM) - [0, CAM["h"], 0]
    t = (d - n[1] * CAM["h"]) / (ray @ n)
    return np.where(t > 0, t, 1e10)


def test_tilted_plane_and_ground():
    n0 = np.array([0.4, 0.3, -0.8]) / np.linalg.norm([0.4, 0.3, -0.8])  # faces the camera, leans back
    zc = plane_zc(n0, n0 @ [0, 0, 6], 180, 320)  # through the point 6 m ahead on the ground
    n = normals(zc, CAM, ground_mask(zc, CAM))
    inner = n[10:-10, 10:-10]
    tilted = np.all(inner != [0, 1, 0], -1) & np.any(inner != 0, -1)
    assert tilted.mean() > 0.5, tilted.mean()
    angle = np.degrees(np.arccos(np.clip(inner[tilted] @ n0, -1, 1)))
    assert angle.max() < 0.5, angle.max()

    zc = plane_zc(np.array([0.0, 1.0, 0.0]), 0.0, 180, 320)  # the ground itself, sky above the horizon
    n = normals(zc, CAM, ground_mask(zc, CAM))
    below = np.asarray(zc < 50)
    assert np.all(n[below] == [0, 1, 0]) and np.all(n[zc > 1e9] == 0)


if __name__ == "__main__":
    test_tilted_plane_and_ground()
    print("ok")
