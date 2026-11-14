# Self-check of the depth scale-and-offset fit and the monotone remap: a flat ground seen by a known camera, given to the fit as a model's
# depth with a wrong scale and offset, plus a post standing on the ground.
# Run: prep/.venv/bin/python prep/test_depth.py
import os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from depth import fit, ground_zc, monotone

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


if __name__ == "__main__":
    test_fit_recovers_scale_and_offset()
    test_monotone_recovers_a_curved_model()
    print("ok")
