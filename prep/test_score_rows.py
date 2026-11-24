# Self-check of the ground-rows ordering (prep/score_rows.py) on a synthetic scene: two occluder pixels at 5 m and 10 m.
# Run: prep/.venv/bin/python prep/test_score_rows.py
import os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_rows import foot_row, order_rows

CAM = {"f": 1244.44, "cx": 640, "cy": 360, "h": 1.7, "theta_deg": 10}
zt, occ = np.array([5.0, 10.0]), np.array([True, True])

assert order_rows(foot_row(CAM, zt), zt, occ, CAM) == 1  # each pixel's true ground row: always the right side
assert order_rows(foot_row(CAM, zt[::-1]), zt, occ, CAM) < 0.7  # the rows swapped: wrong between 5 and 10 m
print("ok")
