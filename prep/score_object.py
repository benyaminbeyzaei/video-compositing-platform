# Scores every prepared cut-out data/prepared/<name>-obj*/ against the exact object of data/clips/<name>/.
# Run: prep/.venv/bin/python prep/score_object.py <name> [<name> ...]      (only for our rendered clips)
# Columns: alpha error (0-255) over the tile and over the edge band (true alpha strictly between 0 and 255,
# widened by 3 px); flicker = mean |error(t) - error(t-1)| over the tile (lower is steadier); colour error of the
# premultiplied picture (0-255, mean of R, G, B) over the tile and the edge band; foot = distance to the true
# tile.foot in px; shadow = share of the true shadow area (darker than the backdrop, away from the object) kept.
# numbers(folder, truth(name)) returns them for any cut-out folder (tools/evaluate.py scores a run with it).
import glob, json, os, sys

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from matte import read_video
from matte.key import backdrop
from models import ROOT


def load(folder):
    tiles = np.stack([np.asarray(Image.open(p).convert("RGBA")) for p in sorted(glob.glob(f"{folder}/*.png"))])
    a = tiles[..., 3:].astype(np.float32)
    return a[..., 0], tiles[..., :3] * a / 255  # alpha, premultiplied colour


def truth(name):
    """The exact alpha and colour, the shadow area and the edge band of rendered clip name, and its true tile foot."""
    true_a, true_c = load(f"{ROOT}/data/clips/{name}/object")
    frames = read_video(f"{ROOT}/data/clips/{name}/object_backdrop.mp4").astype(np.float32)
    back = backdrop(frames)
    near = np.stack([ndimage.binary_dilation(t > 0, iterations=3) for t in true_a])
    shadow = (frames.mean(-1) < 0.9 * back.mean(-1)) & ~near
    band = np.stack([ndimage.binary_dilation((t > 0) & (t < 255), iterations=3) for t in true_a])
    true_foot = json.load(open(f"{ROOT}/data/clips/{name}/clip.json"))["tile"]["foot"]
    return true_a, true_c, shadow, band, true_foot


def numbers(folder, t):
    """The columns above for the cut-out in folder (object/ and clip.json) against truth(name)."""
    true_a, true_c, shadow, band, true_foot = t
    a, c = load(f"{folder}/object")
    assert a.shape == true_a.shape, f"{folder}: {a.shape} differs from the truth {true_a.shape}"
    err = np.abs(a - true_a)
    cerr = np.abs(c - true_c).mean(-1)
    foot = json.load(open(f"{folder}/clip.json"))["tile"]["foot"]
    return {"alpha": float(err.mean()), "alpha_edge": float(err[band].mean()),
            "alpha_flicker": float(np.abs(np.diff(err, axis=0)).mean()), "colour": float(cerr.mean()),
            "colour_edge": float(cerr[band].mean()), "foot_px": float(np.hypot(*np.subtract(foot, true_foot))),
            "shadow_kept": float(a[shadow].sum() / 255 / shadow.sum())}


def score(name):
    t = truth(name)
    print(f"{name}: shadow area {t[2].sum() / len(t[2]):.0f} px/frame, edge band {t[3].sum() / len(t[3]):.0f} px/frame")
    print(f"{'prepared':34} {'alpha':>6} {'a.edge':>6} {'flick':>6} {'colour':>6} {'c.edge':>6} {'foot':>5} {'shadow':>6}")
    for folder in sorted(glob.glob(f"{ROOT}/data/prepared/{name}-obj*/")):
        n = numbers(folder, t)
        print(f"{os.path.basename(folder[:-1]):34} {n['alpha']:6.2f} {n['alpha_edge']:6.2f} {n['alpha_flicker']:6.3f} "
              f"{n['colour']:6.2f} {n['colour_edge']:6.2f} {n['foot_px']:5.1f} {n['shadow_kept']:6.1%}")


if __name__ == "__main__":
    for n in sys.argv[1:]:
        score(n)
