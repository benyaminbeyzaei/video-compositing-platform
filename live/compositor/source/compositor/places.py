"""Read-only access to the background-only places collected for the step 1 head.

A place is one spot of a map filmed by three static cameras with no object in the scene:
per camera a 10 s colour video and, for one reference frame, the depth and the instance
tags (data/head_only_*/local/batches/*/takes/head_<map>_<position>/). The cameras' height,
tilt and field of view were drawn independently of each other.

As with takes.py, everything here is a training label or a reference for checks; none of
it is a run-time input of the compositor. A Place answers to the few calls of takes.Take
that the label code of step 3 makes on a background (rgb, depth, ground_pixels, n, W, H).
"""

import glob
import json
import os

import numpy as np

from . import ground as G
from .takes import DATA, GROUND_TAGS, CC, read_frames

REJECT = ("ground_roi_too_small",)  # the collection's own flags under which a view has no usable ground


def place_dirs():
    return sorted(glob.glob(os.path.join(DATA, "head_only_*", "local", "batches", "*", "takes", "head_*")))


def find_place(name):
    """A place directory from a path or a place id."""
    if os.path.isdir(name):
        return os.path.abspath(name)
    hits = sorted(glob.glob(os.path.join(DATA, "head_only_*", "local", "batches", "*", "takes", name)))
    if hits:
        return hits[0]
    raise FileNotFoundError("place not found: %s" % name)


def read_png(path):
    """An 8-bit colour PNG as uint8 [H, W, 3] in B, G, R order (the order the depth and
    instance decoders of the collection expect)."""
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"))[..., ::-1]


def fit_ground(depth, ground, f, cx, cy, tol=0.02, trials=300, seed=0, rows=(0.45, 1.0), most=60000):
    """The ground plane seen in a depth picture: 1 / depth = a u + b v + c over the pixels
    tagged as ground in the lower part of the picture, fitted to the largest set of
    pixels that agree within `tol` (relative), then by least squares on that set.
    Returns (GroundCamera or None, share of the ground pixels on the plane, 95th
    percentile of their distance from it in metres)."""
    H, W = depth.shape
    use = ground.copy()
    use[: int(rows[0] * H)] = False
    use[int(rows[1] * H) :] = False
    use &= np.isfinite(depth) & (depth > 0.05) & (depth < 200.0)
    vs, us = np.nonzero(use)
    if len(vs) < 500:
        return None, 0.0, float("nan")
    rng = np.random.default_rng(seed)
    if len(vs) > most:
        pick = rng.choice(len(vs), most, replace=False)
        vs, us = vs[pick], us[pick]
    u, v, q = us + 0.5, vs + 0.5, 1.0 / depth[vs, us].astype(np.float64)
    A = np.stack([u, v, np.ones_like(u)], axis=1)
    best, best_n = None, -1
    for _ in range(trials):
        i = rng.choice(len(u), 3, replace=False)
        try:
            abc = np.linalg.solve(A[i], q[i])
        except np.linalg.LinAlgError:
            continue
        n_in = int((np.abs(A @ abc - q) <= tol * q).sum())
        if n_in > best_n:
            best, best_n = abc, n_in
    if best is None:
        return None, 0.0, float("nan")
    for _ in range(3):  # least squares on the agreeing pixels, twice tightened
        inl = np.abs(A @ best - q) <= tol * q
        if inl.sum() < 100:
            break
        best = np.linalg.lstsq(A[inl], q[inl], rcond=None)[0]
    inl = np.abs(A @ best - q) <= tol * q
    try:
        g = G.GroundCamera.from_inverse_depth_plane(best[0], best[1], best[2], f, cx, cy)
    except Exception:
        return None, float(inl.mean()), float("nan")
    if not (np.isfinite(g.h) and g.h > 0):
        return None, float(inl.mean()), float("nan")
    z = depth[vs, us].astype(np.float64)
    P = np.stack([(u - cx) / f * z, (v - cy) / f * z, z], axis=1)
    off = np.abs(g.ground_coords(P)[2])
    return g, float(inl.mean()), float(np.percentile(off[inl], 95)) if inl.any() else float("nan")


class Place:
    """One background-only place. `run` and `stream` arguments are accepted where
    takes.Take has them and must be "bg" and "rgb": there is nothing else here."""

    def __init__(self, name):
        self.dir = find_place(name)
        self.id = os.path.basename(self.dir)
        with open(os.path.join(self.dir, "meta.json")) as f:
            self.meta = json.load(f)
        self.map = self.meta["map_split_group"]
        self.n = int(self.meta["frames"])
        self.fps = float(self.meta["fps"])
        self.W, self.H = int(self.meta["width"]), int(self.meta["height"])
        self.reference = int(self.meta["reference_video_index"])
        self.lossless = False  # the colour video is lossy; depth and tags of the reference frame are exact
        self.kind = None  # no object

    def cams(self):
        return sorted(self.meta["views"])

    def intrinsics(self, cam):
        return self.meta["views"][cam]["intrinsics"]

    def path(self, run, cam, stream):
        if (run, stream) != ("bg", "rgb"):
            raise ValueError("a background-only place has no %s %s" % (run, stream))
        return os.path.join(self.dir, cam, "rgb.mp4")

    def rgb(self, run, cam, stream, indices):
        return read_frames(self.path(run, cam, stream), indices, self.W, self.H, "rgb24")

    def _reference_only(self, indices):
        if [int(i) for i in indices] != [self.reference]:
            raise ValueError("depth and tags of a place exist for frame %d only" % self.reference)

    def depth(self, run, cam, indices):
        """Planar depth in metres of the reference frame, float32 [1, H, W]."""
        self._reference_only(indices)
        return CC.depth_to_metres(read_png(os.path.join(self.dir, cam, "depth.png")), "carla24_0_1000m")[None]

    def ground_pixels(self, cam, index):
        """Pixels of the reference frame tagged as ground, bool [H, W] (exact)."""
        self._reference_only([index])
        return np.isin(read_png(os.path.join(self.dir, cam, "instance.png"))[..., 2], GROUND_TAGS)

    # ------------------------------------------------------------ labels
    def flags(self, cam):
        """The collection's own review flags of this view's ground label."""
        return [f["code"] for f in (self.meta["views"][cam].get("geometry") or {}).get("flags", [])]

    def label(self, cam):
        """The four numbers as the collection worked them out (a plane fitted to the
        reference depth over the ground at the bottom of the picture), or None."""
        lab = (self.meta["views"][cam].get("geometry") or {}).get("labels")
        if not lab:
            return None
        return G.GroundCamera(
            v0=float(lab["v0"]),
            r=float(lab["line_tilt_rad"]),
            f=float(lab["f_px"]),
            h=float(lab["h_m"]),
            cx=float(lab["cx"]),
            cy=float(lab["cy"]),
        )

    def own_label(self, cam, **kw):
        """The four numbers from this module's own plane fit to the reference depth:
        (GroundCamera or None, share of ground pixels on the plane, their 95th percentile
        distance from it in metres)."""
        k = self.intrinsics(cam)
        return fit_ground(
            self.depth("bg", cam, [self.reference])[0],
            self.ground_pixels(cam, self.reference),
            k["fx"],
            k["cx"],
            k["cy"],
            **kw,
        )
