# Self-check of the depth measures (prep/score_depth.py) and the ground-contact layering on a synthetic scene: flat
# ground seen by park-v1's camera, a pole 10 cm wide from the picture's top to the ground at 8 m, and a box at 5 m.
# Run: prep/.venv/bin/python prep/test_score_depth.py
import os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metric_depth import ground_zc
from score_depth import layer, score

CAM = {"f": 1244.44, "cx": 640, "cy": 360, "h": 1.7, "theta_deg": 10}


def scene():
    zt = np.minimum(ground_zc(CAM, 720, 1280), 1e10).copy()
    foot = int(np.argmin(np.abs(ground_zc(CAM, 720, 1)[:, 0] - 8)))  # the row where the ground is 8 m away
    occ = np.zeros(zt.shape, bool)
    occ[:foot + 1, 600:616] = True
    occ[480:620, 900:1000] = True
    zt[:foot + 1, 600:616] = ground_zc(CAM, 720, 1)[foot, 0]
    zt[480:620, 900:1000] = ground_zc(CAM, 720, 1)[619, 0]
    return zt, occ


def test_perfect_copy():
    zt, occ = scene()
    r = score(zt.copy(), zt, occ, CAM, with_normals=False)
    assert r["occ_med"] == r["occ_p90"] == r["gnd_med"] == 0 and r["order"] == 1 and r["edge"] == 0, r


def test_known_shifts():
    zt, occ = scene()
    r = score(zt * 1.1, zt, occ, CAM, with_normals=False)  # 10 % too far everywhere
    assert abs(r["occ_med"] - 0.1) < 1e-9 and abs(r["gnd_p90"] - 0.1) < 1e-9 and r["order"] < 1, r
    zt[480:620, 900:1000], occ[480:620, 900:1000] = ground_zc(CAM, 720, 1280)[480:620, 900:1000], False  # pole only
    z = zt.copy()
    z[:, 3:] = zt[:, :-3]  # the picture moved 3 px right: every edge of the pole is 3 px off
    r = score(z, zt, occ, CAM, with_normals=False)
    assert abs(r["edge"] - 3) < 0.5, r


def test_layering_puts_things_on_their_foot():
    zt, occ = scene()
    z = zt.copy()
    z[occ] *= 1.1  # the model puts both things 10 % too far, but still nearer than the ground behind them
    for mode in ("region", "column"):
        out = layer(z, CAM, mode)
        assert np.abs(out[occ] / zt[occ] - 1).max() < 0.01, (mode, np.abs(out[occ] / zt[occ] - 1).max())
        assert np.array_equal(out[~occ], z[~occ]), mode


if __name__ == "__main__":
    test_perfect_copy()
    test_known_shifts()
    test_layering_puts_things_on_their_foot()
    print("ok")
