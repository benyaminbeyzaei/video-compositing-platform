# Scores every prepared cut-out data/prepared/<name>-obj*/ against the exact object of data/clips/<name>/.
# Run: prep/.venv/bin/python prep/score_object.py <name> [<name> ...]      (only for our rendered clips)
# Columns: alpha error (0-255) over the tile and over the edge band (true alpha strictly between 0 and 255,
# widened by 3 px); flicker = mean |error(t) - error(t-1)| over the tile (lower is steadier); colour error of the
# premultiplied picture (0-255, mean of R, G, B) over the tile and the edge band; foot = distance to the true
# tile.foot in px; shadow = share of the true shadow area (darker than the backdrop, away from the object) kept.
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


def score(name):
    true_a, true_c = load(f"{ROOT}/data/clips/{name}/object")
    frames = read_video(f"{ROOT}/data/clips/{name}/object_backdrop.mp4").astype(np.float32)
    back = backdrop(frames)
    near = np.stack([ndimage.binary_dilation(t > 0, iterations=3) for t in true_a])
    shadow = (frames.mean(-1) < 0.9 * back.mean(-1)) & ~near
    band = np.stack([ndimage.binary_dilation((t > 0) & (t < 255), iterations=3) for t in true_a])
    true_foot = json.load(open(f"{ROOT}/data/clips/{name}/clip.json"))["tile"]["foot"]
    print(f"{name}: shadow area {shadow.sum() / len(shadow):.0f} px/frame, edge band {band.sum() / len(band):.0f} px/frame")
    print(f"{'prepared':34} {'alpha':>6} {'a.edge':>6} {'flick':>6} {'colour':>6} {'c.edge':>6} {'foot':>5} {'shadow':>6}")
    for folder in sorted(glob.glob(f"{ROOT}/data/prepared/{name}-obj*/")):
        a, c = load(folder + "object")
        assert a.shape == true_a.shape, f"{folder}: {a.shape} differs from the truth {true_a.shape}"
        err = np.abs(a - true_a)
        cerr = np.abs(c - true_c).mean(-1)
        foot = json.load(open(folder + "clip.json"))["tile"]["foot"]
        print(f"{os.path.basename(folder[:-1]):34} {err.mean():6.2f} {err[band].mean():6.2f} "
              f"{np.abs(np.diff(err, axis=0)).mean():6.3f} {cerr.mean():6.2f} {cerr[band].mean():6.2f} "
              f"{np.hypot(*np.subtract(foot, true_foot)):5.1f} {a[shadow].sum() / 255 / shadow.sum():6.1%}")


if __name__ == "__main__":
    for n in sys.argv[1:]:
        score(n)
