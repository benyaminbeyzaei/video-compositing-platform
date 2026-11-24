# The ground-rows ordering on the test stills in data/clips/depth-test-v1/ (rows.order_pct, docs/EVALUATION.md): per
# scene, the share of occluder pixels the rows stage (depth_models) puts on the correct side of an object placed every
# 0.25 m from 3 to 15 m. The rows come from DepthPro's and Depth Anything V2 Large's outputs cached in
# data/prepared/p021-depth-test/<scene>/<model>.npz by plan 021's bake-off (removed in plan 047; git history).
# stage_scores() returns {scene: {"rows_order": share}} (tools/evaluate.py, through prep/score.py rows-stills).
import json, os, sys

import numpy as np
from PIL import Image

from models import ROOT
from rows.depth_models import rows_from_models

sys.path.insert(0, os.path.join(ROOT, "tools"))
from make_depth_png import read_exr

TESTS = os.path.join(ROOT, "data", "clips", "depth-test-v1")
CACHE = os.path.join(ROOT, "data", "prepared", "p021-depth-test")
ROWS_MODELS = {"depthpro": "depth", "dav2-large": "inv"}  # what each output grows with: depth, or inverse depth
DEPTHS = np.arange(3, 15.001, 0.25)  # object depths (zc, metres)


def model_inv(scene, name):
    """The cached output as something positive that grows with inverse depth (a relative model's shift is absorbed by
    the rows fit)."""
    d = np.load(f"{CACHE}/{scene}/{name}.npz")["d"].astype(np.float64)
    return d - d.min() + 1e-3 * np.ptp(d) if ROWS_MODELS[name] == "inv" else 1 / np.maximum(d, 1e-6)


def foot_row(cam, d):
    """Row (pixel centres at + 0.5) where the flat ground is d metres away (zc)."""
    t = np.radians(cam["theta_deg"])
    return cam["cy"] + cam["f"] * (cam["h"] / d - np.sin(t)) / np.cos(t)


def order_rows(g, zt, occ, cam):
    """An object at depth d stands on row foot_row (the true camera puts it there); an occluder pixel is nearer when its
    ground row is below that (larger). nan (beyond the ground): farther."""
    return float(np.mean([np.mean((g[occ] > foot_row(cam, d)) == (zt[occ] < d)) for d in DEPTHS]))


def stage_scores():
    out = {}
    for s in sorted(s for s in os.listdir(TESTS) if os.path.exists(f"{TESTS}/{s}/depth/0000.exr")):
        cam = json.load(open(f"{TESTS}/{s}/clip.json"))["camera"]
        occ = np.asarray(Image.open(f"{TESTS}/{s}/occluders/0000.png")) > 127
        g, _ = rows_from_models(*[model_inv(s, m) for m in ROWS_MODELS])
        out[s] = {"rows_order": order_rows(g, read_exr(f"{TESTS}/{s}/depth/0000.exr"), occ, cam)}
    return out
