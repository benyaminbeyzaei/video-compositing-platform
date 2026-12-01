# Self-check of the two geometric fits on a synthetic flat ground seen by a known camera.
# Run: prep/.venv/bin/python prep/test_background.py
import math, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from camera.sky_and_depth import combine, ground_rows, line_fit, plane_fit
from plate.median import camera_motion, target_size

W, H, F, THETA, CAM_H = 1280, 720, 1244.44, math.radians(8), 1.6
CX, CY = W / 2, H / 2


def ground_depth():
    """Camera z of the ground for every pixel; the sky (above the horizon) gets a huge depth."""
    v = np.arange(H)[:, None] + 0.5 + np.zeros((1, W))
    down = (v - CY) / F * math.cos(THETA) + math.sin(THETA)  # 1/zc = down / h on the ground
    return np.where(down > 0, CAM_H / np.maximum(down, 1e-9), 1e6)


def test_line_fit_finds_horizon():
    vh, slope = line_fit(ground_depth())
    assert abs(vh - (CY - F * math.tan(THETA))) < 0.01, vh
    assert abs(slope - math.cos(THETA) / (F * CAM_H)) < 1e-9, slope


def test_plane_fit_finds_height_and_tilt():
    z = ground_depth()[ground_rows(H)]
    v, u = np.meshgrid(ground_rows(H) + 0.5, np.arange(W) + 0.5, indexing="ij")
    pts = np.stack([(u - CX) * z / F, (v - CY) * z / F, z], axis=-1).reshape(-1, 3)
    rng = np.random.default_rng(0)
    pts = pts[rng.choice(len(pts), 5000, replace=False)]
    pts[:500] += rng.normal(0, 0.5, (500, 3))  # 10% outliers
    n, d, share = plane_fit(pts, rng)
    if n[1] > 0:
        n, d = -n, -d
    assert abs(abs(d) - CAM_H) < 0.01 and abs(math.atan2(-n[2], -n[1]) - THETA) < 1e-3 and share > 0.85, (n, d, share)


def test_camera_motion():
    rng = np.random.default_rng(1)
    plate = rng.integers(0, 255, (180, 320, 3)).astype(np.uint8)
    assert camera_motion([plate, np.roll(plate, (3, -4), axis=(0, 1))], plate) == 5


def test_combine():
    est = {
        "depthpro_plane": {"f": 1225.0, "roll_deg": 0.4, "h": 0.015, "horizon_v": 264.0},
        "depthpro_line": {"horizon_v": 262.0},
        "dav2_line": {"horizon_v": 266.0},
    }
    cam, warnings, scale, fields = combine(est, W, H)
    assert cam["f"] == 1225 and cam["h"] == 0.015 and scale.startswith("depthpro plane"), cam
    assert len(warnings) == 1 and "implausible" in warnings[0], warnings  # the height; the rows agree
    assert fields == {"confidence": "high", "horizon_spread_px": 4}, fields
    assert abs(CY - cam["f"] * math.tan(math.radians(cam["theta_deg"])) - 264) < 1e-9  # the median of the rows
    est["depthpro_plane"]["f"] = 2174.0  # field of view 33 deg: kept, with a warning
    cam, warnings, _, _ = combine(est, W, H)
    assert cam["f"] == 2174 and "field of view" in warnings[0], warnings
    est["dav2_line"]["horizon_v"] = 130.0  # the rows disagree: low, and still the method's own estimate
    cam, warnings, scale, fields = combine(est, W, H)
    assert fields == {"confidence": "low", "horizon_spread_px": 134}, fields
    assert cam["f"] == 2174 and cam["h"] == 0.015 and any("uncertain" in x for x in warnings), warnings
    assert abs(CY - cam["f"] * math.tan(math.radians(cam["theta_deg"])) - 262) < 1e-9  # median of 264, 262, 130
    assert not any("by hand" in x for x in warnings), warnings


def test_target_size_keeps_720_lines():
    assert target_size(1920, 1080) == (1280, 720)
    assert target_size(2560, 1080) == (1706, 720)  # wide: the short side stays 720, sizes even
    assert target_size(1080, 1920) == (720, 1280)  # portrait
    assert target_size(1280, 720) == (1280, 720) and target_size(640, 360) == (640, 360)  # never scaled up


if __name__ == "__main__":
    test_target_size_keeps_720_lines()
    test_line_fit_finds_horizon()
    test_plane_fit_finds_height_and_tilt()
    test_camera_motion()
    test_combine()
    print("ok")
