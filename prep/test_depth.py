# Self-check of the depth scale-and-offset fit: a flat ground seen by a known camera, given to the fit as a model's
# depth with a wrong scale and offset, plus a post standing on the ground.
# Run: prep/.venv/bin/python prep/test_depth.py
import os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from depth import fit, ground_zc

CAM = {"f": 1244.44, "cx": 640, "cy": 360, "h": 1.6, "theta_deg": 8}


def test_fit_recovers_scale_and_offset():
    inv_ground = 1 / ground_zc(CAM, 720, 1280)
    a, b = 2.0, 0.01  # the model's 1/d is (1/zc - b) / a
    inv_model = np.maximum((inv_ground - b) / a, 1e-3)
    inv_model[400:, 600:640] *= 1.5  # a post nearer than the ground behind it
    ka, kb, err, _ = fit(inv_model, inv_ground)
    assert abs(ka - a) < 1e-6 and abs(kb - b) < 1e-6 and err < 1e-6, (ka, kb, err)


if __name__ == "__main__":
    test_fit_recovers_scale_and_offset()
    print("ok")
