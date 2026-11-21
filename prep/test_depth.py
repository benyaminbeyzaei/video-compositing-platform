# Self-check of the depth scale-and-offset fit and the monotone remap: a flat ground seen by a known camera, given to the fit as a model's
# depth with a wrong scale and offset, plus a post standing on the ground.
# Run: prep/.venv/bin/python prep/test_depth.py
import os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metric_depth import fit, ground_zc, monotone
from rows.depth_models import ground_rows, rows_from_models

CAM = {"f": 1244.44, "cx": 640, "cy": 360, "h": 1.6, "theta_deg": 8}


def test_fit_recovers_scale_and_offset():
    inv_ground = 1 / ground_zc(CAM, 720, 1280)
    a, b = 2.0, 0.01  # the model's 1/d is (1/zc - b) / a
    inv_model = np.maximum((inv_ground - b) / a, 1e-3)
    inv_model[400:, 600:640] *= 1.5  # a post nearer than the ground behind it
    ka, kb, err, _ = fit(inv_model, inv_ground)
    assert abs(ka - a) < 1e-6 and abs(kb - b) < 1e-6 and err < 1e-6, (ka, kb, err)


def test_monotone_recovers_a_curved_model():
    inv_ground = 1 / ground_zc(CAM, 720, 1280)
    x = np.sqrt(inv_ground) * 3 + 0.2  # monotone in 1/zc but not a straight line: the old fit cannot follow it
    x[400:, 600:640] = x[400, 620]     # a post as far as the ground at row 400 (its foot)
    zc = monotone(x, CAM)
    near = np.zeros(zc.shape, bool)
    near[280:] = True                  # the rows where this model's ground is found (above: the line continues)
    near[400:, 600:640] = False
    err = np.abs(zc[near] * inv_ground[near] - 1)
    assert err.max() < 0.01, err.max()
    assert np.abs(zc[400:, 620] / zc[400, 0] - 1).max() < 0.01  # the post takes its foot's depth
    col = zc[186:280, 0]
    assert np.all(np.diff(col) <= 0), "further up the picture must stay further away"


def test_ground_rows_without_a_camera():
    inv_ground = 1 / ground_zc(CAM, 720, 1280)  # sky: 1/zc = 0
    x = np.sqrt(inv_ground) * 3 + 0.2           # a curved, offset model; ground_rows is not told the camera
    x[400:, 600:680] = x[500, 0]                # an upright box whose base stands on row 500
    x[300:500, 600:680] = x[500, 0]
    g, ground, err = ground_rows(x)
    rows = np.arange(720)[:, None] + 0.5
    near = np.zeros(x.shape, bool)
    near[250:] = True                           # ground well below the horizon (row 185) and off the box
    near[:, 590:690] = False
    assert np.abs(g - rows)[near].max() < 1.5, np.abs(g - rows)[near].max()
    assert np.abs(g[300:500, 640] - 500.5).max() < 1.5, g[300:500, 640]  # the box gets its base's row
    assert np.isnan(g[:150]).all(), "the sky is beyond the ground"
    assert err < 1 and ground[near].mean() > 0.95, (err, ground[near].mean())


def test_no_ground_is_not_usable():
    wall = np.tile(np.linspace(1, 2, 1280), (720, 1))  # depth changes across the picture only: nothing recedes upwards
    g, record = rows_from_models(wall, wall)
    assert np.isnan(g).all() and not record["rows_ok"] and record["leftover_rows"] == [None, None], record


if __name__ == "__main__":
    test_fit_recovers_scale_and_offset()
    test_monotone_recovers_a_curved_model()
    test_ground_rows_without_a_camera()
    test_no_ground_is_not_usable()
    print("ok")
