"""Independent benchmark of step 1, path B, on all stored takes.

Path B (compositor/ground.py, docs/compositor_plan.md section 3.3) turns a ground position
into the pixel where the object's foot lands and the object's size there. No learned head
exists yet: the four numbers (v0, r, f, h) come from labels. This program measures how
well path B, driven by label numbers, reproduces the stored complete masks.

Stages
    measure   every take, every static pinhole camera: box, foot and height of the stored
              complete mask in every frame (own sequential decode), the recorded ground
              point per frame, the label numbers. Cached in OUT/measure.
    contact   does the object stand on the ground: the background depth just below the
              object's foot against the recorded ground height (OUT/contact.json)
    a         replay accuracy per take, camera and label source, for several reference
              frames; group tables; worst cases; validity of the depth labels
    b         sensitivity to errors in the four numbers (lossless takes, rigid objects)
    c         cross-check of compositor/checks.py replay() by code that does not use it

Label sources
    level     Take.camera(cam, "level"): level ground from the recorded poses
    depth     Take.camera(cam, "depth"): plane fitted to the stored background depth
    path      (added here) the plane through the recorded ground path of the object

Truth: the stored complete mask (fg/<cam>/mask_full). Foot = bottom edge and mean column,
size = mask height. Only frames whose mask box is clear of the frame border are used.

Reference frames (the start is exact by construction, errors are measured elsewhere)
    near      the usable frame with the tallest mask (what checks.replay uses), all frames
    first     the first usable frame, all frames
    pairs     every 10th usable frame as reference against all usable frames, pooled
    lead10    as checks.replay: every 10th frame only, tallest of them as reference

Usage (from the repository root):
    python -m compositor.benchmark                  all stages
    python -m compositor.benchmark --stage a        one stage (measure must have run)
Results: data/compositor_benchmark/ (replay.csv, groups.csv, sensitivity.csv,
sensitivity_detail.csv, crosscheck.csv, tables_a.txt, tables_b.txt, tables_c.txt).
"""

import argparse
import csv
import glob
import json
import math
import multiprocessing
import os
import subprocess
import time

import numpy as np

from . import ground as G
from .takes import BATCH01, DATA, Take, find_take
from .video import terminal_kept

OUT = os.path.join(DATA, "compositor_benchmark")
LOSSY = os.path.join(DATA, "icf_review", "collection150_20261114")
MIN_PX = 50  # smallest mask that is measured (as checks.measure)
SHARE_MIN_TRAVEL = 50.0  # px; a per-frame share of travel is only formed beyond this
FLAT_M, GENTLE_M, PROBLEM_M = 0.02, 0.10, 0.50  # classes of recorded height range
JUMP_M = 0.30  # a height step between two frames larger than this is a jump
ELEVATED_M = 2.0  # recorded ground height this far above the viewpoint's ground: not on the ground
POSE_DEV_M = 0.01  # foreground run displaced from the composite (collect/foreground_eligibility.py)
MOTION = {"sideways": "across", "towards": "depth", "away": "depth", "lshape": "lu", "diagonal": "zigzag"}
SOURCES = ("level", "depth", "path")
MODES = ("near", "first", "pairs", "lead10")
STATS = (
    "frames",
    "travel_px",
    "dist_m",
    "scale_min",
    "height_mean",
    "height_max",
    "height_bias",
    "foot_mean",
    "foot_max",
    "share",
    "share_worst",
    "width_mean",
    "width_max",
)
METRICS = (
    ("height_mean", "height % mean"),
    ("height_max", "height % worst"),
    ("foot_mean", "foot px mean"),
    ("foot_max", "foot px worst"),
    ("share", "share % mean"),
    ("share_worst", "share % worst"),
)


# ---------------------------------------------------------------- small helpers


class Report:
    """Prints and keeps a copy in a text file."""

    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, "w")

    def p(self, line=""):
        print(line)
        self.f.write(line + "\n")
        self.f.flush()

    def close(self):
        self.f.close()


def num(x):
    if x is None or not np.isfinite(x):
        return "-"
    a = abs(x)
    return "%.2f" % x if a < 10 else ("%.1f" % x if a < 100 else "%.0f" % x)


def stat3(vals):
    """(median, 90th percentile, largest) of the finite values."""
    v = np.array([x for x in vals if x is not None and np.isfinite(x)], dtype=np.float64)
    if not len(v):
        return (float("nan"),) * 3
    return float(np.median(v)), float(np.percentile(v, 90)), float(v.max())


def triple(vals):
    return "/".join(num(x) for x in stat3(vals))


def camera_from(nums):
    return G.GroundCamera(v0=nums[0], r=nums[1], f=nums[2], h=nums[3], cx=nums[4], cy=nums[5])


def camera_numbers(g):
    return [float(g.v0), float(g.r), float(g.f), float(g.h), float(g.cx), float(g.cy)]


def take_dirs():
    """The takes this benchmark was run on. With --takes the measure stage also reaches
    the takes fetched later (takes.take_dirs)."""
    d = sorted(glob.glob(os.path.join(BATCH01, "t[0-9]*")))
    d += sorted(glob.glob(os.path.join(LOSSY, "batches", "*", "takes", "*")))
    return [p for p in d if os.path.isfile(os.path.join(p, "meta.json"))]


def qc_index():
    """Review group and check names of the 20-second takes (index.csv of the review copy)."""
    out = {}
    p = os.path.join(LOSSY, "index.csv")
    if os.path.isfile(p):
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                out[r["take_id"]] = (r["primary_group"], r["checks"])
    return out


# ---------------------------------------------------------------- stage: measure


def _runs(idx):
    """Number of runs of consecutive indices (1 for one solid span)."""
    return 1 + int(np.count_nonzero(np.diff(idx) > 1))


def mask_stats(path, w, h):
    """Per frame of a mask stream: [pixels, x0, x1, y0, y1, mean column + 0.5, column runs,
    row runs]; x1 and y1 are one past the last pixel, as in checks.measure. The whole
    stream is decoded in order by an ffmpeg of its own (no frame selection)."""
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-threads",
        "2",
        "-i",
        path,
        "-vsync",
        "0",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "-",
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    centres = np.arange(w) + 0.5
    rows = []
    try:
        while True:
            buf = proc.stdout.read(w * h)
            if len(buf) != w * h:
                break
            m = np.frombuffer(buf, np.uint8).reshape(h, w) > 127
            col = m.sum(axis=0)
            px = int(col.sum())
            if px == 0:
                rows.append((0, -1, -1, -1, -1, np.nan, 0, 0))
                continue
            xs = np.flatnonzero(col)
            ys = np.flatnonzero(m.any(axis=1))
            rows.append((px, xs[0], xs[-1] + 1, ys[0], ys[-1] + 1, float(col @ centres) / px, _runs(xs), _runs(ys)))
    finally:
        proc.stdout.close()
        code = proc.wait()
    if code != 0:
        raise RuntimeError("ffmpeg failed on %s" % path)
    return np.array(rows, dtype=np.float64).reshape(-1, 8)


def frames_at(path, w, h, indices, pix_fmt="gray"):
    """Frames at the given indices from a sequential decode of the whole stream (own code,
    no select filter). uint8 [n, h, w] or [n, h, w, 3]."""
    ch = 1 if pix_fmt == "gray" else 3
    want = {int(i) for i in indices}
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-threads",
        "2",
        "-i",
        path,
        "-vsync",
        "0",
        "-f",
        "rawvideo",
        "-pix_fmt",
        pix_fmt,
        "-",
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    got, k, last = {}, 0, max(want)
    try:
        while k <= last:
            buf = proc.stdout.read(w * h * ch)
            if len(buf) != w * h * ch:
                break
            if k in want:
                got[k] = np.frombuffer(buf, np.uint8).reshape((h, w) if ch == 1 else (h, w, ch)).copy()
            k += 1
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()
    missing = sorted(want - set(got))
    if missing:
        raise RuntimeError("%s ends before frame %d" % (path, missing[0]))
    return np.stack([got[int(i)] for i in indices])


def _measure_one(take_dir):
    t0 = time.time()
    try:
        t = Take(take_dir)
        obj = np.asarray(t.record["object"], dtype=np.float64)
        fg = t.runs["fg"].get("fg") or {}
        roles = {c["name"]: c.get("role") for c in t.spec.get("cameras", [])}
        o = t.spec["object"]
        meta = dict(
            take=t.id,
            dir=os.path.relpath(t.dir, os.path.dirname(DATA)),
            dataset="lossless" if t.lossless else "lossy",
            n=t.n,
            fps=t.fps,
            W=t.W,
            H=t.H,
            kind=t.kind,
            object=o.get("name"),
            motion_raw=o.get("motion"),
            motion=MOTION.get(o.get("motion"), o.get("motion")),
            map=t.spec.get("map"),
            scene=t.spec.get("scene"),
            viewpoint=t.spec.get("viewpoint_id"),
            occlusion=t.spec.get("occlusion") is not None,
            second_actor=t.spec.get("second_actor") is not None,
            parked_car=t.spec.get("parked_car") is not None,
            fg_pose_max_dev_m=fg.get("object_pose_max_dev_m"),
            fg_pose_frames_over_1cm=len(fg.get("object_pose_frames_over_1cm") or []),
            cams={},
        )
        arrays = {"obj": obj, "ground_z": np.array([t.object_ground_point(i)[2] for i in range(t.n)])}
        for cam in sorted(t.meta["intrinsics"]):
            k = t.meta["intrinsics"][cam]
            c = dict(role=roles.get(cam), model=k.get("model", "pinhole"), fov_deg=k.get("fov_deg"))
            meta["cams"][cam] = c
            if c["model"] != "pinhole":
                c["skip"] = "not a pinhole camera"
                continue
            if not t.is_static(cam):
                c["skip"] = "moving camera"
                continue
            stats = mask_stats(t.path("fg", cam, "mask_full"), t.W, t.H)
            c["frames_decoded"] = int(len(stats))
            if len(stats) != t.n:
                c["skip"] = "mask stream has %d frames, the take %d" % (len(stats), t.n)
                continue
            arrays[cam + "_stats"] = stats
            arrays[cam + "_P"] = t.object_in_camera(cam, range(t.n))
            c["pose"] = [float(x) for x in t.cam_pose(cam)]
            c["level"] = camera_numbers(t.camera(cam, "level"))
            try:
                c["depth"] = camera_numbers(t.camera(cam, "depth"))
                c["depth_fit"] = {kk: float(vv) for kk, vv in t.last_fit.items()}
            except Exception as e:  # the fit can fail where ground tags are lossy
                c["depth"] = None
                c["depth_error"] = "%s: %s" % (type(e).__name__, e)
        os.makedirs(os.path.join(OUT, "measure"), exist_ok=True)
        np.savez_compressed(os.path.join(OUT, "measure", t.id + ".npz"), **arrays)
        with open(os.path.join(OUT, "measure", t.id + ".json"), "w") as f:
            json.dump(meta, f, indent=1)
        return t.id, None, time.time() - t0
    except Exception as e:
        return os.path.basename(take_dir), "%s: %s" % (type(e).__name__, e), time.time() - t0


def stage_measure(args):
    dirs = take_dirs()
    if args.takes:
        from .takes import take_dirs as every_take

        dirs = [d for d in every_take() if os.path.basename(d) in set(args.takes)]
    if not args.redo:
        dirs = [d for d in dirs if not os.path.isfile(os.path.join(OUT, "measure", os.path.basename(d) + ".json"))]
    print("measure: %d takes to do, %d worker processes (each runs one ffmpeg at a time)" % (len(dirs), args.jobs))
    t0, failed = time.time(), []
    with multiprocessing.Pool(args.jobs) as pool:
        for k, (name, err, sec) in enumerate(pool.imap_unordered(_measure_one, dirs)):
            if err:
                failed.append((name, err))
                print("  FAILED %s: %s" % (name, err))
            elif (k + 1) % 20 == 0 or k + 1 == len(dirs):
                print("  %d of %d done, %.0f s elapsed" % (k + 1, len(dirs), time.time() - t0))
    with open(os.path.join(OUT, "measure_failed.json"), "w") as f:
        json.dump(failed, f, indent=1)
    print("measure: finished in %.0f s, %d failed" % (time.time() - t0, len(failed)))


def _contact_one(take_id):
    """For up to 9 usable frames per camera: the background point seen just below the
    object's foot, and how far it lies below the object's recorded ground height (metres;
    about 0 when the object stands on the ground, positive when it hangs above it)."""
    try:
        with open(os.path.join(OUT, "measure", take_id + ".json")) as f:
            meta = json.load(f)
        arr = np.load(os.path.join(OUT, "measure", take_id + ".npz"))
        t = Take(os.path.join(os.path.dirname(DATA), meta["dir"]))
        out = {"anchor_z": (t.spec.get("anchor") or {}).get("z_ground"), "cams": {}}
        for cam, c in sorted(meta["cams"].items()):
            if c.get("skip"):
                continue
            m = frame_measures(arr[cam + "_stats"], meta["W"], meta["H"])
            idx = np.flatnonzero(m["usable"])
            if not len(idx):
                continue
            idx = idx[np.unique(np.linspace(0, len(idx) - 1, 9).astype(int))]
            g = camera_from(c["level"])
            n = g.basis()[0]  # world down in camera coordinates
            depth = t.depth("bg", cam, [meta["n"] // 2])[0]
            gz = arr["ground_z"]
            gaps = []
            for i in idx:
                row, col = int(m["v"][i]) + 2, int(m["u"][i])
                if row >= meta["H"] or not (0 <= col < meta["W"]):
                    continue
                d = float(depth[row, col])
                p = d * np.array([(col + 0.5 - g.cx) / g.f, (row + 0.5 - g.cy) / g.f, 1.0])
                # height of the camera above the object's recorded ground in this frame, minus
                # the height of the camera above the background point
                gaps.append(float(n @ p) - (c["pose"][2] - float(gz[i])))
            if gaps:
                out["cams"][cam] = dict(
                    gap_median_m=float(np.median(gaps)),
                    gap_min_m=float(np.min(gaps)),
                    gap_max_m=float(np.max(gaps)),
                    samples=len(gaps),
                )
        return take_id, out, None
    except Exception as e:
        return take_id, None, "%s: %s" % (type(e).__name__, e)


def stage_contact(args):
    ids = [os.path.basename(p)[:-5] for p in sorted(glob.glob(os.path.join(OUT, "measure", "*.json")))]
    if args.takes:
        ids = [i for i in ids if i in set(args.takes)]
    res, t0 = {}, time.time()
    with multiprocessing.Pool(args.jobs) as pool:
        for take_id, out, err in pool.imap_unordered(_contact_one, ids):
            if err:
                print("  contact FAILED %s: %s" % (take_id, err))
            else:
                res[take_id] = out
    with open(os.path.join(OUT, "contact.json"), "w") as f:
        json.dump(res, f, indent=1, sort_keys=True)
    print("contact: %d takes in %.0f s" % (len(res), time.time() - t0))


def load_contact():
    p = os.path.join(OUT, "contact.json")
    if not os.path.isfile(p):
        return {}
    with open(p) as f:
        return json.load(f)


def load_measures(only=None):
    out = []
    for p in sorted(glob.glob(os.path.join(OUT, "measure", "*.json"))):
        with open(p) as f:
            meta = json.load(f)
        if only and meta["take"] not in only:
            continue
        out.append((meta, dict(np.load(p[:-5] + ".npz"))))
    out.sort(key=lambda ma: (ma[0]["dataset"], ma[0]["take"]))
    return out


# ---------------------------------------------------------------- the replay itself


def frame_measures(stats, W, H):
    """Foot, size and usability per frame from mask_stats rows (as checks.measure)."""
    px, x0, x1, y0, y1, u = (stats[:, i] for i in range(6))
    present = px >= MIN_PX
    usable = present & (x0 > 1) & (y0 > 1) & (x1 < W - 1) & (y1 < H - 1)
    return dict(
        u=u,
        v=y1.astype(np.float64),
        height=y1 - y0,
        width=x1 - x0,
        present=present,
        usable=usable,
        col_runs=stats[:, 6],
        row_runs=stats[:, 7],
    )


def path_camera(P, level, min_extent=0.25):
    """Label source "path": the plane through the recorded ground points P (camera
    coordinates, [n, 3]). A path that spans two directions gives the plane by least
    squares; a straight path gives the plane that contains the line and is otherwise as
    level as possible; an object that stays at one spot gives the level plane through it."""
    c = P.mean(axis=0)
    _, sv, vt = np.linalg.svd(P - c, full_matrices=False)
    ext = sv / math.sqrt(len(P))
    n0 = level.basis()[0]
    if ext[1] >= min_extent:
        n, kind = vt[2], "plane"
    elif ext[0] >= min_extent:
        n, kind = n0 - (n0 @ vt[0]) * vt[0], "line"
    else:
        n, kind = n0, "point"
    n = n / np.linalg.norm(n)
    if n @ n0 < 0:
        n = -n
    return G.GroundCamera.from_normal(n, float(n @ c), level.f, level.cx, level.cy), kind


def pair_errors(g, X, Y, m, refs, targets):
    """Path B started at each reference frame and driven by the recorded ground
    displacement to each target frame. Arrays [len(refs), len(targets)]; nan where the
    target is the reference or the reference foot is not below the vanishing line.
    height and width errors are signed, in per cent of the measured value."""
    u, v, hgt, wid = m["u"], m["v"], m["height"], m["width"]
    refs, targets = np.asarray(refs, dtype=int), np.asarray(targets, dtype=int)
    ur, vr = u[refs], v[refs]
    with np.errstate(invalid="ignore", divide="ignore"):
        d_ref = g.line_distance(ur, vr)
        Xs, Ys = g.to_ground(ur, vr)
        Xt = Xs[:, None] + X[targets][None, :] - X[refs][:, None]
        Yt = Ys[:, None] + Y[targets][None, :] - Y[refs][:, None]
        pu, pv, _ = g.to_pixel(Xt, Yt)
        s = g.line_distance(pu, pv) / d_ref[:, None]
        e = dict(
            pu=pu,
            pv=pv,
            s=s,
            foot=np.hypot(pu - u[targets][None, :], pv - v[targets][None, :]),
            travel=np.hypot(u[targets][None, :] - ur[:, None], v[targets][None, :] - vr[:, None]),
            height=100.0 * (s * hgt[refs][:, None] - hgt[targets][None, :]) / hgt[targets][None, :],
            width=100.0 * (s * wid[refs][:, None] - wid[targets][None, :]) / wid[targets][None, :],
            dist=np.hypot(X[targets][None, :] - X[refs][:, None], Y[targets][None, :] - Y[refs][:, None]),
            dX=X[targets][None, :] - X[refs][:, None],
            dY=Y[targets][None, :] - Y[refs][:, None],
        )
    bad = (refs[:, None] == targets[None, :]) | ~(d_ref > 0)[:, None]
    for a in e.values():
        a[bad] = np.nan
    e["start"] = (Xs, Ys)
    return e


def summary(e, prefix):
    """The figures of one reference choice (all entries of the arrays pooled)."""
    foot, travel = e["foot"], e["travel"]
    ok = np.isfinite(foot)
    out = {prefix + "_frames": int(ok.sum())}
    if not ok.any():
        return out
    ha, wa = np.abs(e["height"][ok]), np.abs(e["width"][ok])
    far = ok & (travel >= SHARE_MIN_TRAVEL)
    out.update(
        {
            prefix + "_travel_px": float(travel[ok].max()),
            prefix + "_dist_m": float(e["dist"][ok].max()),
            prefix + "_scale_min": float(e["s"][ok].min()),
            prefix + "_height_mean": float(ha.mean()),
            prefix + "_height_max": float(ha.max()),
            prefix + "_height_bias": float(e["height"][ok].mean()),
            prefix + "_foot_mean": float(foot[ok].mean()),
            prefix + "_foot_max": float(foot[ok].max()),
            prefix + "_share": 100.0 * float(foot[ok].sum()) / max(1e-9, float(travel[ok].sum())),
            prefix + "_share_worst": 100.0 * float((foot[far] / travel[far]).max()) if far.any() else float("nan"),
            prefix + "_width_mean": float(wa.mean()),
            prefix + "_width_max": float(wa.max()),
        }
    )
    return out


def _check_against_class(g, m, X, Y, ref, targets, e):
    """The vectorised replay must equal ground.PathB, the class under test."""
    pb = G.PathB(g, m["u"][ref], m["v"][ref], 1.0)
    for j in np.linspace(0, len(targets) - 1, min(5, len(targets))).astype(int):
        i = targets[j]
        if i == ref:
            continue
        u, v, s = pb.place(pb.start[0] + X[i] - X[ref], pb.start[1] + Y[i] - Y[ref])
        if not np.isfinite(u) and not np.isfinite(e["pu"][0, j]):
            continue  # behind the camera in both
        if not (abs(u - e["pu"][0, j]) < 1e-6 and abs(v - e["pv"][0, j]) < 1e-6 and abs(s - e["s"][0, j]) < 1e-9):
            raise AssertionError("vectorised replay differs from ground.PathB")


def evaluate(g, P, m, n):
    """All figures of one take, camera and label source."""
    out = {"status": "ok"}
    X, Y, off = g.ground_coords(P)
    usable = m["usable"]
    idx = np.flatnonzero(usable)
    if len(idx) < 2:
        out["status"] = "fewer than two usable frames"
        return out
    with np.errstate(invalid="ignore"):
        d = g.line_distance(m["u"], m["v"])
    below = usable & (d > 0)
    out.update(
        off_plane_max_m=float(np.abs(off[idx]).max()),
        off_plane_mean_m=float(off[idx].mean()),
        above_line=int((usable & ~below).sum()),
    )
    ib = np.flatnonzero(below)
    if len(ib) < 2:
        out["status"] = "fewer than two usable frames below the vanishing line"
        return out
    # what the method assumes: the foot is one fixed ground point of the object, and the
    # mask height is proportional to the foot's distance below the vanishing line
    gx, gy = g.to_ground(m["u"][ib], m["v"][ib])
    b = m["height"][ib] / d[ib]
    out.update(
        anchor_x_range_m=float(np.ptp(gx - X[ib])),
        anchor_y_range_m=float(np.ptp(gy - Y[ib])),
        size_law_spread_pct=100.0 * float(b.max() / b.min() - 1.0),
    )
    near = ib[int(np.argmax(m["height"][ib]))]
    e = pair_errors(g, X, Y, m, [near], idx)
    _check_against_class(g, m, X, Y, near, idx, e)
    out.update(summary(e, "near"))
    out["near_ref"] = int(near)
    out.update(summary(pair_errors(g, X, Y, m, [ib[0]], idx), "first"))
    out["first_ref"] = int(ib[0])
    refs = ib[::10]
    e = pair_errors(g, X, Y, m, refs, idx)
    out.update(summary(e, "pairs"))
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(e["foot"])
        cnt = np.maximum(1, ok.sum(axis=1))
        h_ref = np.nansum(np.abs(e["height"]), axis=1) / cnt
        f_ref = np.nansum(e["foot"], axis=1) / cnt
        s_ref = 100.0 * np.nansum(e["foot"], axis=1) / np.maximum(1e-9, np.nansum(e["travel"], axis=1))
    out["refs_n"] = int(len(refs))
    for name, a in (("height_mean", h_ref), ("foot_mean", f_ref), ("share", s_ref)):
        out["refs_%s_min" % name], out["refs_%s_med" % name], out["refs_%s_max" % name] = (
            float(a.min()),
            float(np.median(a)),
            float(a.max()),
        )
    # as checks.replay samples: every 10th frame, the tallest of them as reference
    s10 = np.arange(0, n, 10)
    u10 = s10[usable[s10]]
    if len(u10) >= 2:
        r10 = u10[int(np.argmax(m["height"][u10]))]
        if d[r10] > 0:
            out.update(summary(pair_errors(g, X, Y, m, [r10], u10), "lead10"))
    return out


# ---------------------------------------------------------------- stage: a


def travel_bias(g, P, m):
    """Signed error of the on-screen travel: (predicted travel along the measured travel) /
    (measured travel) - 1, in per cent, as a mean over frame pairs that travelled at least
    SHARE_MIN_TRAVEL px; for all pairs, for mostly sideways and for mostly forward moves.
    Positive: path B moves the foot further on screen than the mask's foot went."""
    X, Y, _ = g.ground_coords(P)
    idx = np.flatnonzero(m["usable"])
    if len(idx) < 20:
        return None
    refs = idx[np.linspace(0, len(idx) - 1, 12).astype(int)]
    e = pair_errors(g, X, Y, m, refs, idx)
    tu = m["u"][idx][None, :] - m["u"][refs][:, None]
    tv = m["v"][idx][None, :] - m["v"][refs][:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        along = 100.0 * (
            ((e["pu"] - m["u"][refs][:, None]) * tu + (e["pv"] - m["v"][refs][:, None]) * tv) / (tu**2 + tv**2) - 1.0
        )
        ok = np.isfinite(e["foot"]) & (e["travel"] >= SHARE_MIN_TRAVEL)
        sel = {
            "all": ok,
            "sideways": ok & (np.abs(e["dX"]) >= 2.0 * np.abs(e["dY"])),
            "depth": ok & (np.abs(e["dY"]) >= 2.0 * np.abs(e["dX"])),
        }
    return {k: (float(along[v].mean()) if v.sum() >= 20 else float("nan")) for k, v in sel.items()}


def take_ground(arr):
    z = arr["ground_z"]
    zr = float(z.max() - z.min())
    zj = float(np.abs(np.diff(z)).max()) if len(z) > 1 else 0.0
    cls = (
        "flat"
        if zr <= FLAT_M
        else ("2 to 10 cm" if zr <= GENTLE_M else ("10 to 50 cm" if zr <= PROBLEM_M else "over 50 cm"))
    )
    return zr, zj, cls


def anchor_ground_z(meta):
    """Ground height at the viewpoint's anchor, from the take's own meta.json."""
    try:
        with open(os.path.join(os.path.dirname(DATA), meta["dir"], "meta.json")) as f:
            return float(json.load(f)["spec"]["anchor"]["z_ground"])
    except Exception:
        return float("nan")


def build_rows(measures):
    qc = qc_index()
    contact = load_contact()
    rows, excluded = [], []
    for meta, arr in measures:
        zr, zj, cls = take_ground(arr)
        rise = float(np.median(arr["ground_z"])) - anchor_ground_z(meta)
        flags = []
        if meta["fg_pose_frames_over_1cm"] > 0 or (meta["fg_pose_max_dev_m"] or 0.0) > POSE_DEV_M:
            flags.append("fg_displaced")
        if zr > PROBLEM_M:
            flags.append("height_jump" if zj > JUMP_M else "height_slope")
        if rise > ELEVATED_M:
            flags.append("off_ground")
        group, checks = qc.get(meta["take"], ("", ""))
        for cam, c in sorted(meta["cams"].items()):
            if c.get("skip"):
                excluded.append((meta["take"], cam, c.get("role"), c["skip"]))
                continue
            m = frame_measures(arr[cam + "_stats"], meta["W"], meta["H"])
            P = arr[cam + "_P"]
            level = camera_from(c["level"])
            usable = m["usable"]
            hu = m["height"][usable]
            base = dict(
                take=meta["take"],
                dataset=meta["dataset"],
                cam=cam,
                role=c.get("role"),
                object=meta["object"],
                motion=meta["motion"],
                motion_raw=meta["motion_raw"],
                map=meta["map"],
                scene=meta["scene"],
                viewpoint=meta["viewpoint"],
                qc_group=group,
                qc_checks=checks,
                flags=";".join(flags),
                clean=int(not flags),
                z_range_m=zr,
                z_jump_m=zj,
                ground_class=cls,
                rise_m=rise,
                gap_median_m=((contact.get(meta["take"]) or {}).get("cams") or {}).get(cam, {}).get("gap_median_m"),
                fov_deg=c.get("fov_deg"),
                n_frames=meta["n"],
                n_present=int(m["present"].sum()),
                n_usable=int(usable.sum()),
                usable_share=float(usable.mean()),
                height_px_min=float(hu.min()) if len(hu) else float("nan"),
                height_px_med=float(np.median(hu)) if len(hu) else float("nan"),
                height_px_max=float(hu.max()) if len(hu) else float("nan"),
                fg_pose_max_dev_m=meta["fg_pose_max_dev_m"],
                split_share=float(((m["col_runs"] > 1) | (m["row_runs"] > 1))[usable].mean())
                if len(hu)
                else float("nan"),
            )
            for source in SOURCES:
                row = dict(base, source=source)
                if source == "level":
                    g = level
                elif source == "depth":
                    if c.get("depth") is None:
                        row["status"] = "no depth label: %s" % c.get("depth_error")
                        rows.append(row)
                        continue
                    g = camera_from(c["depth"])
                    row.update(
                        depth_points=c["depth_fit"]["points"],
                        depth_inlier_share=c["depth_fit"]["inlier_share"],
                        depth_residual=c["depth_fit"]["median_rel_residual"],
                    )
                else:
                    try:
                        g, row["path_kind"] = path_camera(P, level)
                    except ValueError as e:  # a recorded path that no ground plane fits (height jumps)
                        row["status"] = "no path label: %s" % e
                        rows.append(row)
                        continue
                if not (np.all(np.isfinite(camera_numbers(g))) and g.h > 0 and abs(g.v0) < 1e6):
                    row["status"] = "label numbers not usable (v0 %.3g, h %.3g)" % (g.v0, g.h)
                    rows.append(row)
                    continue
                row.update(
                    v0=g.v0,
                    r_deg=math.degrees(g.r),
                    f=g.f,
                    h=g.h,
                    tilt_deg=math.degrees(g.tilt),
                    dv0_vs_level=g.v0 - level.v0,
                    dh_pct_vs_level=100.0 * (g.h / level.h - 1.0),
                    normal_angle_vs_level_deg=math.degrees(
                        math.acos(min(1.0, max(-1.0, float(g.basis()[0] @ level.basis()[0]))))
                    ),
                )
                row.update(evaluate(g, P, m, meta["n"]))
                rows.append(row)
            if "height_jump" in flags:
                # the same take without the jump frames: level ground at the median recorded
                # height, frames whose recorded height is off it by more than JUMP_M left out
                zg = arr["ground_z"]
                zm = float(np.median(zg))
                m2 = dict(m, usable=usable & (np.abs(zg - zm) <= JUMP_M))
                g = G.GroundCamera.from_pose({"fx": level.f, "cx": level.cx, "cy": level.cy}, c["pose"], zm)
                row = dict(
                    base,
                    source="level_nojump",
                    n_usable=int(m2["usable"].sum()),
                    v0=g.v0,
                    r_deg=math.degrees(g.r),
                    f=g.f,
                    h=g.h,
                    tilt_deg=math.degrees(g.tilt),
                    dv0_vs_level=g.v0 - level.v0,
                    dh_pct_vs_level=100.0 * (g.h / level.h - 1.0),
                )
                row.update(evaluate(g, P, m2, meta["n"]))
                rows.append(row)
    return rows, excluded


def row_fields():
    f = [
        "take",
        "dataset",
        "cam",
        "role",
        "source",
        "object",
        "motion",
        "motion_raw",
        "map",
        "scene",
        "viewpoint",
        "qc_group",
        "qc_checks",
        "flags",
        "clean",
        "status",
        "ground_class",
        "z_range_m",
        "z_jump_m",
        "rise_m",
        "gap_median_m",
        "fov_deg",
        "v0",
        "r_deg",
        "f",
        "h",
        "tilt_deg",
        "dv0_vs_level",
        "dh_pct_vs_level",
        "normal_angle_vs_level_deg",
        "depth_points",
        "depth_inlier_share",
        "depth_residual",
        "path_kind",
        "off_plane_max_m",
        "off_plane_mean_m",
        "n_frames",
        "n_present",
        "n_usable",
        "usable_share",
        "above_line",
        "height_px_min",
        "height_px_med",
        "height_px_max",
        "anchor_x_range_m",
        "anchor_y_range_m",
        "size_law_spread_pct",
        "fg_pose_max_dev_m",
        "split_share",
        "near_ref",
        "first_ref",
    ]
    for mode in MODES:
        f += ["%s_%s" % (mode, s) for s in STATS]
    f.append("refs_n")
    for name in ("height_mean", "foot_mean", "share"):
        f += ["refs_%s_%s" % (name, k) for k in ("min", "med", "max")]
    return f


def write_csv(path, rows, fields):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("%.6g" % v if isinstance(v, float) else v) for k, v in r.items()})


def group_table(rep, title, rows, groups, mode="near", sink=None, note=None):
    """One line per group: number of take-cameras, then median / 90th percentile / worst
    over the take-cameras of the per-take mean and of the per-take worst error."""
    rep.p("")
    rep.p(title)
    if note:
        rep.p(note)
    rep.p("%-34s %4s  %-17s %-17s %-17s %-17s %-17s %-17s" % (("group", "n") + tuple(lbl for _, lbl in METRICS)))
    for label, sel in groups:
        rs = [r for r in rows if sel(r)]
        if not rs:
            continue
        cells = [triple([r.get("%s_%s" % (mode, key)) for r in rs]) for key, _ in METRICS]
        rep.p("%-34s %4d  %-17s %-17s %-17s %-17s %-17s %-17s" % ((label, len(rs)) + tuple(cells)))
        if sink is not None:
            rec = dict(table=title, group=label, mode=mode, n=len(rs))
            for key, _ in METRICS:
                med, p90, worst = stat3([r.get("%s_%s" % (mode, key)) for r in rs])
                rec.update({key + "_median": med, key + "_p90": p90, key + "_worst": worst})
            sink.append(rec)


def by(key, values=None, rows=None):
    """Groups for group_table: one per value of a row field."""
    if values is None:
        values = sorted({str(r.get(key)) for r in rows})
    return [("%s" % v, (lambda r, v=v: str(r.get(key)) == v)) for v in values]


def stage_a(args):
    rep = Report(os.path.join(OUT, "tables_a.txt"))
    measures = load_measures(set(args.takes) if args.takes else None)
    rows, excluded = build_rows(measures)
    write_csv(os.path.join(OUT, "replay.csv"), rows, row_fields())
    sink = []
    ok = [r for r in rows if r.get("status") == "ok"]
    lvl = [r for r in ok if r["source"] == "level"]
    clean = [r for r in lvl if r["clean"]]

    rep.p("PART A. Replay accuracy of path B with label numbers")
    rep.p(
        "takes measured: %d (%d lossless, %d lossy)"
        % (
            len(measures),
            sum(m["dataset"] == "lossless" for m, _ in measures),
            sum(m["dataset"] == "lossy" for m, _ in measures),
        )
    )
    n_cam = sum(1 for r in rows if r["source"] == "level")
    rep.p("static pinhole take-cameras: %d; cameras left out: %d" % (n_cam, len(excluded)))
    for reason in sorted({e[3] for e in excluded}):
        ex = [e for e in excluded if e[3] == reason]
        rep.p("  left out, %s: %d (%s)" % (reason, len(ex), ", ".join(sorted({"%s %s" % (e[1], e[2]) for e in ex}))))
    bad = [r for r in rows if r["source"] == "level" and r.get("status") != "ok"]
    rep.p("take-cameras that cannot be evaluated with level labels: %d" % len(bad))
    for r in bad:
        rep.p(
            "  %s %s (%s, %s): %s; usable frames %d of %d, mask present in %d"
            % (
                r["take"],
                r["cam"],
                r["role"],
                r["object"],
                r.get("status"),
                r["n_usable"],
                r["n_frames"],
                r["n_present"],
            )
        )
    flagged = [r for r in lvl if not r["clean"]]
    rep.p("flagged take-cameras (reported separately): %d; clean: %d" % (len(flagged), len(clean)))
    for fl, text in (
        ("fg_displaced", "foreground run displaced from the composite by more than 1 cm"),
        (
            "height_jump",
            "recorded height range over %.1f m, with steps of more than %.1f m between two frames"
            % (PROBLEM_M, JUMP_M),
        ),
        ("height_slope", "recorded height range over %.1f m, no such step" % PROBLEM_M),
        ("off_ground", "recorded ground height more than %.0f m above the viewpoint's ground" % ELEVATED_M),
    ):
        ts = sorted({r["take"] for r in rows if fl in r["flags"].split(";")})
        rep.p(
            "  %s (%s): %d takes: %s"
            % (fl, text, len(ts), " ".join(t.replace("s20261115_", "").replace("_r000", "") for t in ts))
        )
    rep.p("Each cell: median / 90th percentile / worst over the take-cameras of the group.")
    rep.p(
        "height %: |predicted - measured| mask height, per cent of measured. foot px: distance predicted - measured foot."
    )
    rep.p(
        "share %: mean = sum of foot errors / sum of on-screen travel; worst = largest foot error / travel over frames"
    )
    rep.p("         that travelled at least %d px from the reference." % SHARE_MIN_TRAVEL)

    objects = ["bin", "car", "pedestrian"]
    allg = [("all", lambda r: True)]
    group_table(
        rep,
        "A1. Clean take-cameras, level labels, reference = tallest mask (near), all frames",
        clean,
        allg
        + by("object", objects)
        + by("dataset", ["lossless", "lossy"])
        + by("cam", rows=clean)
        + by("role", rows=clean)
        + by("ground_class", ["flat", "2 to 10 cm", "10 to 50 cm"]),
        sink=sink,
    )
    cross = []
    for o in objects:
        for cam in ("cam1", "cam2", "cam3"):
            cross.append(("%s %s" % (o, cam), (lambda r, o=o, cam=cam: r["object"] == o and r["cam"] == cam)))
    for o in objects:
        for d in ("lossless", "lossy"):
            cross.append(("%s %s" % (o, d), (lambda r, o=o, d=d: r["object"] == o and r["dataset"] == d)))
    for o in objects:
        for gcl in ("flat", "2 to 10 cm", "10 to 50 cm"):
            cross.append(("%s %s" % (o, gcl), (lambda r, o=o, gcl=gcl: r["object"] == o and r["ground_class"] == gcl)))
    group_table(rep, "A1b. The same, crossed", clean, cross, sink=sink)
    mot = []
    for o in objects:
        for mo in sorted({r["motion"] for r in clean if r["object"] == o}):
            mot.append(("%s %s" % (o, mo), (lambda r, o=o, mo=mo: r["object"] == o and r["motion"] == mo)))
    group_table(rep, "A1c. The same, by object and motion type (old names mapped to new)", clean, mot, sink=sink)
    group_table(
        rep,
        "A1d. The same, lossy takes by review group",
        [r for r in clean if r["dataset"] == "lossy"],
        by("qc_group", rows=[r for r in clean if r["dataset"] == "lossy"]),
        sink=sink,
    )

    for mode, text in (
        ("first", "reference = first usable frame, all frames"),
        ("pairs", "every 10th usable frame as reference, all pairs pooled"),
        ("lead10", "as checks.replay: every 10th frame, tallest of them as reference"),
    ):
        group_table(
            rep,
            "A2 (%s). Clean take-cameras, level labels, %s" % (mode, text),
            clean,
            allg + by("object", objects) + by("cam", rows=clean) + by("dataset", ["lossless", "lossy"]),
            mode=mode,
            sink=sink,
        )
    rep.p("")
    rep.p(
        "A2 (spread). How much the per-take mean depends on the reference (clean, level; every 10th usable frame as reference)"
    )
    rep.p(
        "%-12s %4s  %-36s %-28s %-26s"
        % (
            "group",
            "n",
            "height % mean: best/median/worst ref",
            "foot px mean: best/med/worst",
            "share %: best/med/worst",
        )
    )
    for label, sel in allg + by("object", objects):
        rs = [r for r in clean if sel(r)]
        cells = []
        for name in ("height_mean", "foot_mean", "share"):
            cells.append(
                "/".join(
                    num(float(np.median([r["refs_%s_%s" % (name, k)] for r in rs]))) for k in ("min", "med", "max")
                )
            )
        rep.p("%-12s %4d  %-36s %-28s %-26s" % ((label, len(rs)) + tuple(cells)))
    rep.p("(medians over take-cameras of the best, the median and the worst reference of each take-camera)")

    # label sources, paired on the same take-cameras
    def paired(sel_rows, sources):
        keys = None
        for s in sources:
            ks = {(r["take"], r["cam"]) for r in ok if r["source"] == s and sel_rows(r)}
            keys = ks if keys is None else keys & ks
        return keys

    for ds in ("lossless", "lossy"):
        srcs = ("level", "depth", "path")
        keys = paired(lambda r: r["dataset"] == ds and r["clean"], srcs)
        sub = [r for r in ok if (r["take"], r["cam"]) in keys and r["dataset"] == ds]
        groups = []
        for gcl in ("flat", "2 to 10 cm", "10 to 50 cm"):
            for s in srcs:
                groups.append(
                    ("%s, %s" % (gcl, s), (lambda r, gcl=gcl, s=s: r["ground_class"] == gcl and r["source"] == s))
                )
        for o in objects:
            for s in srcs:
                groups.append(("%s, %s" % (o, s), (lambda r, o=o, s=s: r["object"] == o and r["source"] == s)))
        for s in srcs:
            groups.append(("all, %s" % s, (lambda r, s=s: r["source"] == s)))
        group_table(
            rep,
            "A3 (%s). Label sources on the same clean take-cameras (%d), reference near" % (ds, len(keys)),
            sub,
            groups,
            sink=sink,
            note="(depth labels on lossy takes are shown for information only, see A4)" if ds == "lossy" else None,
        )

    # validity of the depth labels
    rep.p("")
    rep.p(
        "A4. Depth labels against level labels on city takes whose recorded path is flat (z range <= %.0f cm): there the ground"
        % (100 * FLAT_M)
    )
    rep.p("    is level, so the two label sources should give the same numbers. Clean take-cameras.")
    rep.p(
        "%-9s %5s %7s %-20s %-20s %-20s %-18s %-12s %-12s"
        % (
            "dataset",
            "n",
            "no fit",
            "|v0 diff| px",
            "|h diff| %",
            "normal angle deg",
            "path off plane m",
            "v0>10px",
            "h>5%",
        )
    )
    for ds in ("lossless", "lossy"):
        allr = [
            r
            for r in rows
            if r["source"] == "depth"
            and r["dataset"] == ds
            and r["clean"]
            and r["ground_class"] == "flat"
            and str(r["map"]).startswith("Town10")
        ]
        fit = [r for r in allr if "v0" in r]
        nofit = len(allr) - len(fit)
        dv = [abs(r["dv0_vs_level"]) for r in fit]
        dh = [abs(r["dh_pct_vs_level"]) for r in fit]
        rep.p(
            "%-9s %5d %7d %-20s %-20s %-20s %-18s %-12s %-12s"
            % (
                ds,
                len(allr),
                nofit,
                triple(dv),
                triple(dh),
                triple([r["normal_angle_vs_level_deg"] for r in fit]),
                triple([r.get("off_plane_max_m") for r in fit]),
                "%d (%.0f %%)" % (sum(x > 10 for x in dv), 100.0 * sum(x > 10 for x in dv) / max(1, len(fit))),
                "%d (%.0f %%)" % (sum(x > 5 for x in dh), 100.0 * sum(x > 5 for x in dh) / max(1, len(fit))),
            )
        )
    for ds in ("lossless", "lossy"):
        fit = [r for r in rows if r["source"] == "depth" and r["dataset"] == ds and "depth_points" in r]
        rep.p(
            "  %s: ground pixels used by the fit, median %s; share on the plane, median %s (all take-cameras with a fit: %d)"
            % (
                ds,
                num(float(np.median([r["depth_points"] for r in fit]))) if fit else "-",
                num(float(np.median([r["depth_inlier_share"] for r in fit]))) if fit else "-",
                len(fit),
            )
        )

    rep.p("")
    rep.p("A4 (list). Clean lossless take-cameras where the depth label is clearly worse than the level label")
    rep.p("           (mean foot error larger by more than 5 px, or mean height error larger by more than 1 point)")
    rep.p(
        "%-6s %-5s %-10s %-9s %-12s %9s %9s %9s %9s %10s %8s %8s %8s"
        % (
            "take",
            "cam",
            "object",
            "motion",
            "ground",
            "foot lvl",
            "foot dep",
            "hgt lvl",
            "hgt dep",
            "v0 diff px",
            "h diff %",
            "angle",
            "on plane",
        )
    )
    key = {(r["take"], r["cam"], r["source"]): r for r in ok}
    for r in [r for r in clean if r["dataset"] == "lossless"]:
        dpt = key.get((r["take"], r["cam"], "depth"))
        if dpt is None:
            continue
        if dpt["near_foot_mean"] > r["near_foot_mean"] + 5.0 or dpt["near_height_mean"] > r["near_height_mean"] + 1.0:
            rep.p(
                "%-6s %-5s %-10s %-9s %-12s %9s %9s %9s %9s %10.1f %8.1f %8.2f %8.2f"
                % (
                    r["take"],
                    r["cam"],
                    r["object"],
                    r["motion"],
                    r["ground_class"],
                    num(r["near_foot_mean"]),
                    num(dpt["near_foot_mean"]),
                    num(r["near_height_mean"]),
                    num(dpt["near_height_mean"]),
                    dpt["dv0_vs_level"],
                    dpt["dh_pct_vs_level"],
                    dpt["normal_angle_vs_level_deg"],
                    dpt["depth_inlier_share"],
                )
            )

    # flagged
    fl_rows = [r for r in ok if not r["clean"]]
    groups = []
    for fl in ("fg_displaced", "height_jump", "height_slope", "off_ground"):
        for s in ("level", "path", "level_nojump"):
            groups.append(
                ("%s, %s" % (fl, s), (lambda r, fl=fl, s=s: fl in r["flags"].split(";") and r["source"] == s))
            )
    group_table(
        rep,
        "A5. Flagged take-cameras (not in the tables above), reference near",
        fl_rows,
        groups,
        sink=sink,
        note="(level_nojump: level ground at the median recorded height, frames with a recorded height more than "
        "%.1f m off it left out)" % JUMP_M,
    )
    rep.p("")
    rep.p("A5 (list). Flagged take-cameras, reference near")
    rep.p(
        "%-22s %-5s %-10s %-24s %-12s %7s %7s %6s %9s %9s %9s %9s %9s"
        % (
            "take",
            "cam",
            "object",
            "flags",
            "labels",
            "z rng",
            "z jump",
            "usable",
            "height %",
            "worst",
            "foot px",
            "worst",
            "share %",
        )
    )
    for r in sorted(
        [r for r in rows if r["source"] in ("level", "level_nojump") and not r["clean"]],
        key=lambda r: (r["flags"], r["take"], r["cam"], r["source"]),
    ):
        rep.p(
            "%-22s %-5s %-10s %-24s %-12s %7.2f %7.2f %6d %9s %9s %9s %9s %9s"
            % (
                r["take"].replace("s20261115_", ""),
                r["cam"],
                r["object"],
                r["flags"],
                r["source"],
                r["z_range_m"],
                r["z_jump_m"],
                r["n_usable"],
                num(r.get("near_height_mean")),
                num(r.get("near_height_max")),
                num(r.get("near_foot_mean")),
                num(r.get("near_foot_max")),
                num(r.get("near_share")),
            )
        )

    # worst cases
    def worst(title, key, sel=clean, k=10):
        rep.p("")
        rep.p(title)
        rep.p(
            "%-22s %-5s %-7s %-10s %-9s %-11s %7s %7s %7s %7s %7s | %6s %6s %7s %6s %6s %6s %5s"
            % (
                "take",
                "cam",
                "role",
                "object",
                "motion",
                "ground",
                "hgt %",
                "worst",
                "foot px",
                "worst",
                "share %",
                "tilt",
                "off m",
                "anch X",
                "anch Y",
                "law %",
                "px min",
                "use %",
            )
        )
        for r in sorted([r for r in sel if np.isfinite(r.get(key, float("nan")))], key=lambda r: -r[key])[:k]:
            rep.p(
                "%-22s %-5s %-7s %-10s %-9s %-11s %7s %7s %7s %7s %7s | %6.1f %6.2f %7.2f %6.2f %6.1f %6.0f %5.0f"
                % (
                    r["take"].replace("s20261115_", ""),
                    r["cam"],
                    r["role"],
                    r["object"],
                    r["motion"][:9],
                    r["ground_class"],
                    num(r["near_height_mean"]),
                    num(r["near_height_max"]),
                    num(r["near_foot_mean"]),
                    num(r["near_foot_max"]),
                    num(r["near_share"]),
                    r["tilt_deg"],
                    r["off_plane_max_m"],
                    r["anchor_x_range_m"],
                    r["anchor_y_range_m"],
                    r["size_law_spread_pct"],
                    r["height_px_min"],
                    100.0 * r["usable_share"],
                )
            )

    worst("A6a. Ten worst clean take-cameras by mean height error (level labels, reference near)", "near_height_mean")
    worst("A6b. Ten worst clean take-cameras by foot error as share of travel", "near_share")
    worst("A6c. Ten worst clean take-cameras by mean foot error in pixels", "near_foot_mean")
    rigid = [r for r in clean if r["object"] != "pedestrian"]
    worst("A6d. Ten worst clean RIGID take-cameras by mean height error", "near_height_mean", rigid)
    worst("A6e. Ten worst clean RIGID take-cameras by foot error as share of travel", "near_share", rigid)
    rep.p(
        "(tilt: camera tilt against the ground, deg; off m: recorded path off the label plane; anch X/Y: range of the"
    )
    rep.p(" ground point under the mask foot relative to the recorded position, m; law %: spread of mask height over")
    rep.p(
        " distance below the vanishing line, max/min - 1; px min: smallest mask height; use %: share of usable frames)"
    )

    # how many pass simple thresholds
    rep.p("")
    rep.p("A7. Share of clean take-cameras within thresholds (level labels, reference near)")
    rep.p(
        "%-12s %4s %14s %14s %14s %14s %14s"
        % ("group", "n", "height mean<=2%", "height mean<=5%", "worst<=10%", "share<=5%", "share<=10%")
    )
    for label, sel in allg + by("object", objects) + by("cam", rows=clean):
        rs = [r for r in clean if sel(r)]

        def pct(f):
            return "%.0f %%" % (100.0 * sum(1 for r in rs if f(r)) / max(1, len(rs)))

        rep.p(
            "%-12s %4d %14s %14s %14s %14s %14s"
            % (
                label,
                len(rs),
                pct(lambda r: r["near_height_mean"] <= 2),
                pct(lambda r: r["near_height_mean"] <= 5),
                pct(lambda r: r["near_height_max"] <= 10),
                pct(lambda r: r["near_share"] <= 5),
                pct(lambda r: r["near_share"] <= 10),
            )
        )

    # error against the ground distance moved
    prof = []
    index = {(m_["take"]): (m_, a_) for m_, a_ in measures}
    for r in clean:
        meta, arr = index[r["take"]]
        c = meta["cams"][r["cam"]]
        res, _ = sensitivity_one(
            camera_from(c["level"]),
            arr[r["cam"] + "_P"],
            frame_measures(arr[r["cam"] + "_stats"], meta["W"], meta["H"]),
            [("none", 0.0)],
        )
        if res is None:
            continue
        for (_, _, dname, b), rec in res.items():
            if dname == "all":
                prof.append(
                    dict(
                        rec,
                        take=r["take"],
                        cam=r["cam"],
                        object=r["object"],
                        dataset=r["dataset"],
                        bin=DIST_LABELS[b],
                        bin_index=b,
                    )
                )
    write_csv(
        os.path.join(OUT, "distance_profile.csv"),
        prof,
        ["take", "cam", "object", "dataset", "bin", "bin_index", "pairs", "height", "foot", "share", "travel"],
    )
    rep.p("")
    rep.p(
        "A8. Error against the ground distance moved from the reference (clean, level labels; 12 references per take-camera;"
    )
    rep.p(
        "    per take-camera the mean over the frame pairs of a distance bin; cells: median / 90th percentile over take-cameras)"
    )
    for name, title in (
        ("height", "height error, per cent"),
        ("foot", "foot error, pixels"),
        ("share", "foot error, per cent of on-screen travel (pairs with travel >= %d px)" % SHARE_MIN_TRAVEL),
    ):
        rep.p("  %s" % title)
        rep.p("  %-18s" % "group" + "".join("%16s" % lbl for lbl in DIST_LABELS))
        sels = [(o, (lambda d, o=o: d["object"] == o)) for o in objects]
        sels += [
            ("%s %s" % (o, cm), (lambda d, o=o, cm=cm: d["object"] == o and d["cam"] == cm))
            for o in objects
            for cm in ("cam1", "cam2")
        ]
        for label, sel in sels:
            cells, counts = [], []
            for b in range(len(DIST_LABELS)):
                vals = [d[name] for d in prof if sel(d) and d["bin_index"] == b]
                med, p90, _ = stat3(vals)
                cells.append("%s / %s" % (num(med), num(p90)) if vals else "-")
                counts.append(len(vals))
            rep.p("  %-18s" % label + "".join("%16s" % c for c in cells) + "   n " + "/".join(str(k) for k in counts))

    # does path B move the foot too far or not far enough on screen?
    bias = []
    for r in clean:
        meta, arr = index[r["take"]]
        c = meta["cams"][r["cam"]]
        tb = travel_bias(
            camera_from(c["level"]),
            arr[r["cam"] + "_P"],
            frame_measures(arr[r["cam"] + "_stats"], meta["W"], meta["H"]),
        )
        if tb is not None:
            bias.append(dict(tb, take=r["take"], cam=r["cam"], object=r["object"], dataset=r["dataset"]))
    write_csv(
        os.path.join(OUT, "travel_bias.csv"), bias, ["take", "cam", "object", "dataset", "all", "sideways", "depth"]
    )
    rep.p("")
    rep.p(
        "A9. Signed error of the on-screen travel, per cent (clean, level labels; pairs with travel >= %d px; positive = path B"
        % SHARE_MIN_TRAVEL
    )
    rep.p(
        "    moves the foot further than the mask's foot went). Cells: median [25th .. 75th percentile] over take-cameras, n."
    )
    rep.p("%-16s %-30s %-30s %-30s" % ("group", "all moves", "mostly sideways", "mostly forward or back"))
    for o in objects:
        for cm in ("cam1", "cam2", "cam3"):
            cells = []
            for k in ("all", "sideways", "depth"):
                v = np.array([b[k] for b in bias if b["object"] == o and b["cam"] == cm and np.isfinite(b[k])])
                cells.append(
                    "%+.1f [%+.1f .. %+.1f] n %d" % (np.median(v), np.percentile(v, 25), np.percentile(v, 75), len(v))
                    if len(v)
                    else "-"
                )
            rep.p("%-16s %-30s %-30s %-30s" % (("%s %s" % (o, cm),) + tuple(cells)))

    fields = ["table", "group", "mode", "n"] + [k + s for k, _ in METRICS for s in ("_median", "_p90", "_worst")]
    write_csv(os.path.join(OUT, "groups.csv"), sink, fields)
    rep.p("")
    rep.p("written: %s, %s" % (os.path.join(OUT, "replay.csv"), os.path.join(OUT, "groups.csv")))
    rep.close()
    return rows


# ---------------------------------------------------------------- stage: b

PERTURB = (
    [("none", 0.0)]
    + [("v0", d) for d in (-40.0, -20.0, -10.0, 10.0, 20.0, 40.0)]
    + [("f", k) for k in (-10.0, -5.0, 5.0, 10.0)]
    + [("h", k) for k in (-15.0, -10.0, -5.0, 5.0, 10.0, 15.0)]
    + [("r", k) for k in (-2.0, -1.0, 1.0, 2.0)]
)
DIST_EDGES = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 1e9)
DIST_LABELS = ("0-0.5 m", "0.5-1 m", "1-2 m", "2-4 m", "4-8 m", "over 8 m")
B_QUANT = ("height", "foot", "share", "dsize", "dfoot", "dshare", "travel")


def perturbed(g, what, amount):
    """One number changed, the other three kept: v0 in pixels, f and h in per cent, r in degrees."""
    if what == "none":
        return g
    if what == "v0":
        return G.GroundCamera(g.v0 + amount, g.r, g.f, g.h, g.cx, g.cy)
    if what == "f":
        return G.GroundCamera(g.v0, g.r, g.f * (1.0 + amount / 100.0), g.h, g.cx, g.cy)
    if what == "h":
        return G.GroundCamera(g.v0, g.r, g.f, g.h * (1.0 + amount / 100.0), g.cx, g.cy)
    if what == "r":
        return G.GroundCamera(g.v0, g.r + math.radians(amount), g.f, g.h, g.cx, g.cy)
    raise ValueError(what)


def sensitivity_one(g0, P, m, perturbations=None):
    """Per perturbation, direction and distance bin: mean over frame pairs of the errors.
    The ground displacement is the recorded one, measured in the unperturbed label frame
    (the metres the keys command); only the camera numbers path B uses are perturbed."""
    perturbations = PERTURB if perturbations is None else perturbations
    X, Y, _ = g0.ground_coords(P)
    idx = np.flatnonzero(m["usable"])
    with np.errstate(invalid="ignore"):
        valid = np.ones(len(idx), dtype=bool)
        for what, amount in perturbations:
            valid &= perturbed(g0, what, amount).line_distance(m["u"][idx], m["v"][idx]) > 0
    dropped = int((~valid).sum())
    idx = idx[valid]
    if len(idx) < 20:
        return None, dropped
    refs = idx[np.linspace(0, len(idx) - 1, 12).astype(int)]
    targets = idx[::2]
    base = pair_errors(g0, X, Y, m, refs, targets)
    dist, travel = base["dist"], base["travel"]
    adx, ady = np.abs(base["dX"]), np.abs(base["dY"])
    direction = {"all": np.isfinite(dist), "sideways": adx >= 2.0 * ady, "depth": ady >= 2.0 * adx}
    out = {}
    for what, amount in perturbations:
        e = pair_errors(perturbed(g0, what, amount), X, Y, m, refs, targets)
        with np.errstate(invalid="ignore", divide="ignore"):
            q = dict(
                height=np.abs(e["height"]),
                foot=e["foot"],
                share=np.where(travel >= SHARE_MIN_TRAVEL, 100.0 * e["foot"] / travel, np.nan),
                dsize=100.0 * np.abs(e["s"] / base["s"] - 1.0),
                dfoot=np.hypot(e["pu"] - base["pu"], e["pv"] - base["pv"]),
                travel=travel,
            )
            q["dshare"] = np.where(travel >= SHARE_MIN_TRAVEL, 100.0 * q["dfoot"] / travel, np.nan)
        for dname, dsel in direction.items():
            for b in range(len(DIST_LABELS)):
                sel = dsel & (dist >= DIST_EDGES[b]) & (dist < DIST_EDGES[b + 1]) & np.isfinite(e["foot"])
                if sel.sum() < 5:
                    continue
                rec = {"pairs": int(sel.sum())}
                for name in B_QUANT:
                    vals = q[name][sel]
                    vals = vals[np.isfinite(vals)]
                    rec[name] = float(vals.mean()) if len(vals) else float("nan")
                out[(what, amount, dname, b)] = rec
    return out, dropped


def stage_b(args):
    rep = Report(os.path.join(OUT, "tables_b.txt"))
    measures = load_measures(set(args.takes) if args.takes else None)
    detail, used = [], []
    for meta, arr in measures:
        if meta["dataset"] != "lossless" or meta["object"] not in ("bin", "car"):
            continue
        zr, zj, cls = take_ground(arr)
        if zr > PROBLEM_M or meta["fg_pose_frames_over_1cm"] > 0:
            continue
        for cam, c in sorted(meta["cams"].items()):
            if c.get("skip"):
                continue
            m = frame_measures(arr[cam + "_stats"], meta["W"], meta["H"])
            for source in ("level", "depth"):
                if source == "depth" and c.get("depth") is None:
                    continue
                g0 = camera_from(c[source])
                res, dropped = sensitivity_one(g0, arr[cam + "_P"], m)
                if res is None:
                    continue
                used.append((meta["take"], cam, source, dropped))
                for (what, amount, dname, b), rec in res.items():
                    detail.append(
                        dict(
                            rec,
                            take=meta["take"],
                            cam=cam,
                            role=c.get("role"),
                            object=meta["object"],
                            source=source,
                            ground_class=cls,
                            number=what,
                            amount=amount,
                            direction=dname,
                            bin=DIST_LABELS[b],
                            bin_index=b,
                        )
                    )
    write_csv(
        os.path.join(OUT, "sensitivity_detail.csv"),
        detail,
        [
            "take",
            "cam",
            "role",
            "object",
            "source",
            "ground_class",
            "number",
            "amount",
            "direction",
            "bin",
            "bin_index",
            "pairs",
        ]
        + list(B_QUANT),
    )

    agg = []
    camgroups = (
        ("all", lambda d: True),
        ("cam1", lambda d: d["cam"] == "cam1"),
        ("cam2", lambda d: d["cam"] == "cam2"),
        ("cam3", lambda d: d["cam"] == "cam3"),
    )
    index = {}
    for d in detail:
        index.setdefault((d["source"], d["number"], d["amount"], d["direction"], d["bin_index"]), []).append(d)
    for (source, what, amount, dname, b), ds in sorted(
        index.items(), key=lambda kv: (kv[0][0], PERTURB.index((kv[0][1], kv[0][2])), kv[0][3], kv[0][4])
    ):
        for cg, sel in camgroups:
            sub = [d for d in ds if sel(d)]
            if not sub:
                continue
            rec = dict(
                source=source,
                cams=cg,
                number=what,
                amount=amount,
                direction=dname,
                bin=DIST_LABELS[b],
                bin_index=b,
                take_cameras=len(sub),
            )
            for name in B_QUANT:
                med, p90, worst = stat3([d[name] for d in sub])
                rec.update({name + "_median": med, name + "_p90": p90, name + "_worst": worst})
            agg.append(rec)
    write_csv(
        os.path.join(OUT, "sensitivity.csv"),
        agg,
        ["source", "cams", "number", "amount", "direction", "bin", "bin_index", "take_cameras"]
        + [n + s for n in B_QUANT for s in ("_median", "_p90", "_worst")],
    )

    lookup = {(a["source"], a["cams"], a["number"], a["amount"], a["direction"], a["bin_index"]): a for a in agg}
    rep.p("PART B. Sensitivity of path B to errors in the four numbers")
    for source in ("level", "depth"):
        tc = sorted({(t, c) for t, c, s, _ in used if s == source})
        rep.p(
            "lossless takes with a bin or a car, %s labels: %d take-cameras from %d takes; usable frames dropped because a "
            "perturbed vanishing line passes below the foot: %d"
            % (source, len(tc), len({t for t, _ in tc}), sum(dr for _, _, s, dr in used if s == source))
        )
    rep.p(
        "One number is changed, the other three keep their label value. 12 reference frames per take-camera, every second"
    )
    rep.p(
        "usable frame as target. Pairs are binned by the ground distance between reference and target; per take-camera the"
    )
    rep.p("mean over the pairs of a bin is formed; a cell is the median / 90th percentile over take-cameras.")
    rep.p(
        "height, foot, share: error against the stored mask. dsize, dfoot, dshare: change against unperturbed path B."
    )

    def block(source, cg, dname, name, title):
        rep.p("")
        rep.p("%s  [%s labels, cameras: %s, moves: %s]" % (title, source, cg, dname))
        rep.p("%-10s" % "change" + "".join("%16s" % lbl for lbl in DIST_LABELS))
        counts = [
            (lookup.get((source, cg, "none", 0.0, dname, b)) or {}).get("take_cameras", 0)
            for b in range(len(DIST_LABELS))
        ]
        rep.p("%-10s" % "take-cams" + "".join("%16d" % c for c in counts))
        trav = [
            (lookup.get((source, cg, "none", 0.0, dname, b)) or {}).get("travel_median")
            for b in range(len(DIST_LABELS))
        ]
        rep.p("%-10s" % "travel px" + "".join("%16s" % num(x) for x in trav))
        for what, amount in PERTURB:
            if what == "none" and name.startswith("d"):
                continue
            cells = []
            for b in range(len(DIST_LABELS)):
                a = lookup.get((source, cg, what, amount, dname, b))
                cells.append("-" if a is None else "%s / %s" % (num(a[name + "_median"]), num(a[name + "_p90"])))
            unit = {"none": "none", "v0": "v0 %+.0f px", "f": "f %+.0f %%", "h": "h %+.0f %%", "r": "r %+.0f deg"}[what]
            rep.p("%-10s" % (unit % amount if what != "none" else unit) + "".join("%16s" % c for c in cells))

    src = args.sens_source
    for cg in ("all", "cam1", "cam2", "cam3"):
        block(src, cg, "all", "height", "B1. Height error against the mask, per cent")
        block(src, cg, "all", "foot", "B2. Foot error against the mask, pixels")
        block(
            src,
            cg,
            "all",
            "share",
            "B3. Foot error against the mask, per cent of on-screen travel (pairs with travel >= %d px)"
            % SHARE_MIN_TRAVEL,
        )
    for cg in ("all", "cam1", "cam2"):
        for dname in ("all", "sideways", "depth"):
            block(src, cg, dname, "dsize", "B4. Change of the size against unperturbed path B, per cent")
            block(
                src,
                cg,
                dname,
                "dshare",
                "B5. Shift of the foot against unperturbed path B, per cent of on-screen travel",
            )
        block(src, cg, "all", "dfoot", "B6. Shift of the foot against unperturbed path B, pixels")
    other = "depth" if src == "level" else "level"
    block(other, "all", "all", "height", "B7. As B1 with the other label source")
    block(other, "all", "all", "share", "B7. As B3 with the other label source")
    rep.p("")
    rep.p("written: %s, %s" % (os.path.join(OUT, "sensitivity.csv"), os.path.join(OUT, "sensitivity_detail.csv")))
    rep.close()


# ---------------------------------------------------------------- stage: c

C_CASES = (
    ("t024", "cam1", "level"),
    ("t024", "cam2", "level"),
    ("t029", "cam1", "level"),
    ("t033", "cam1", "level"),
    ("t039", "cam1", "level"),
    ("t039", "cam1", "depth"),
    ("t047", "cam3", "depth"),
    ("s20261115_city_001_r000", "cam3", "level"),
    ("s20261115_rural_003_r000", "cam2", "level"),
)
C_KEYS = (
    "frames",
    "v0",
    "f",
    "h",
    "tilt_deg",
    "scale_min",
    "travel_px",
    "foot_mean",
    "foot_max",
    "foot_share",
    "height_mean",
    "height_max",
    "width_mean",
    "width_max",
    "off_plane_m",
)


def _own_measure(mask):
    """Foot, size and box of a boolean mask, written again from the definition."""
    px = int(mask.sum())
    if px < MIN_PX:
        return None
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    top, bottom, left, right = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
    H, W = mask.shape
    weights = mask.sum(axis=0).astype(np.float64)
    u = float((weights * (np.arange(W) + 0.5)).sum() / weights.sum())
    return dict(
        u=u,
        v=float(bottom),
        height=float(bottom - top),
        width=float(right - left),
        inside=left > 1 and top > 1 and right < W - 1 and bottom < H - 1,
    )


def _own_axes(pose):
    """Camera axes (right, down, forward) in CARLA world coordinates (x forward, y right,
    z up; pitch up positive, yaw from x towards y, roll about the forward axis)."""
    pitch, yaw, roll = (math.radians(a) for a in pose[3:6])
    fwd = np.array([math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)])
    right0 = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    up0 = np.array([-math.sin(pitch) * math.cos(yaw), -math.sin(pitch) * math.sin(yaw), math.cos(pitch)])
    right = math.cos(roll) * right0 - math.sin(roll) * up0
    up = math.cos(roll) * up0 + math.sin(roll) * right0
    return right, -up, fwd


def _own_plane_fit(pts, trials=400, seed=1):
    """Plane n . p = h through 3D points: consensus of three-point planes (points within
    1 cm + 0.5 per cent of their depth), then total least squares on the consensus set."""
    rng = np.random.default_rng(seed)
    sub = pts[rng.choice(len(pts), min(len(pts), 4000), replace=False)]
    tol_sub = 0.01 + 0.005 * sub[:, 2]
    best, best_n = None, -1
    for _ in range(trials):
        a, b, c = sub[rng.choice(len(sub), 3, replace=False)]
        n = np.cross(b - a, c - a)
        ln = np.linalg.norm(n)
        if ln < 1e-9:
            continue
        n = n / ln
        cnt = int((np.abs((sub - a) @ n) < tol_sub).sum())
        if cnt > best_n:
            best_n, best = cnt, (n, float(n @ a))
    n, h = best
    tol = 0.01 + 0.005 * pts[:, 2]
    for _ in range(3):
        inl = np.abs(pts @ n - h) < tol
        c = pts[inl].mean(axis=0)
        _, _, vt = np.linalg.svd(pts[inl] - c, full_matrices=False)
        n = vt[2]
        h = float(n @ c)
    if h < 0:
        n, h = -n, -h
    return n, h, float(inl.mean())


def own_replay(take_id, cam, ground, step=10):
    """The replay check written again: own file reads, own decode, own mask measure and
    own geometry (ray and plane in three dimensions; size = depth of the start foot
    over depth of the moved foot). Uses nothing of compositor/checks.py or ground.py."""
    d = find_take(take_id)
    with open(os.path.join(d, "meta.json")) as f:
        meta = json.load(f)
    with open(os.path.join(d, meta.get("comp_dir", "comp"), "run.json")) as f:
        rec = json.load(f)["record"]
    n, W, H = int(meta["frames"]), int(meta["width"]), int(meta["height"])
    k = meta["intrinsics"][cam]
    foc = W / (2.0 * math.tan(math.radians(k["fov_deg"]) / 2.0))
    cx, cy = W / 2.0, H / 2.0
    poses = np.asarray(rec["cameras"][cam], dtype=np.float64)
    pose = np.median(poses, axis=0)
    right, down, fwd = _own_axes(pose)
    obj = np.asarray(rec["object"], dtype=np.float64)[:, :3].copy()
    if meta["spec"]["object"].get("kind") == "walker":
        obj[:, 2] -= 0.95  # the pedestrian's recorded origin is 0.95 m above the ground
    rel = obj - pose[:3]
    Pc = np.stack([rel @ right, rel @ down, rel @ fwd], axis=1)  # camera coordinates of the ground point

    def stream(run_dir, name):
        hits = sorted(glob.glob(os.path.join(run_dir, cam, name + ".*")))
        if len(hits) != 1:
            raise RuntimeError("expected one %s stream in %s" % (name, os.path.join(run_dir, cam)))
        return hits[0]

    if ground == "level":
        n_pl = np.array([-right[2], -down[2], -fwd[2]])  # world down in camera coordinates
        h_pl = float(pose[2] - obj[:, 2].mean())
        fit_share = float("nan")
    else:
        bg = os.path.normpath(os.path.join(d, meta["bg_dir"]))
        i0 = n // 2
        raw = frames_at(stream(bg, "depth"), W, H, [i0], "rgb24")[0].astype(np.float64)
        depth = 1000.0 * (raw[..., 0] + 256.0 * raw[..., 1] + 65536.0 * raw[..., 2]) / (256.0**3 - 1.0)
        tag = frames_at(stream(bg, "instance"), W, H, [i0], "rgb24")[0][..., 0]
        front = Pc[::5][Pc[::5, 2] > 0.2]
        pu, pv = cx + foc * front[:, 0] / front[:, 2], cy + foc * front[:, 1] / front[:, 2]
        x0, x1 = int(max(0, pu.min() - 200)), int(min(W, pu.max() + 200))
        y0, y1 = int(max(0, pv.min() - 60)), int(min(H, pv.max() + 120))
        region = np.zeros((H, W), dtype=bool)
        region[y0:y1, x0:x1] = True
        sel = region & np.isin(tag, (1, 2, 10, 24, 25)) & (depth < 100.0) & (depth > 1e-3)
        vv, uu = np.nonzero(sel)
        rng = np.random.default_rng(0)
        if len(vv) > 100000:
            keep = rng.choice(len(vv), 100000, replace=False)
            vv, uu = vv[keep], uu[keep]
        z = depth[vv, uu]
        pts = np.stack([(uu + 0.5 - cx) / foc * z, (vv + 0.5 - cy) / foc * z, z], axis=1)
        n_pl, h_pl, fit_share = _own_plane_fit(pts)

    frames = list(range(0, n, step))
    masks = frames_at(stream(os.path.join(d, meta.get("fg_dir", "fg")), "mask_full"), W, H, frames) > 127
    meas = [_own_measure(mk) for mk in masks]
    use = [i for i, mm in enumerate(meas) if mm is not None and mm["inside"]]
    ref = use[0]
    for i in use:  # the tallest mask, the first of them on a tie
        if meas[i]["height"] > meas[ref]["height"]:
            ref = i

    def ray(u, v):
        return np.array([(u - cx) / foc, (v - cy) / foc, 1.0])

    r0 = ray(meas[ref]["u"], meas[ref]["v"])
    start = r0 * (h_pl / float(n_pl @ r0))  # the ground point under the reference foot
    foot, travel, height, width, scales, off = [], [], [], [], [], []
    for i in use:
        off.append(abs(float(n_pl @ Pc[frames[i]]) - h_pl))
        if i == ref:
            continue
        move = Pc[frames[i]] - Pc[frames[ref]]
        move = move - float(move @ n_pl) * n_pl  # the recorded displacement, taken along the plane
        p = start + move
        u, v, s = cx + foc * p[0] / p[2], cy + foc * p[1] / p[2], start[2] / p[2]
        mm = meas[i]
        foot.append(math.hypot(u - mm["u"], v - mm["v"]))
        travel.append(math.hypot(mm["u"] - meas[ref]["u"], mm["v"] - meas[ref]["v"]))
        height.append(100.0 * abs(s * meas[ref]["height"] - mm["height"]) / mm["height"])
        width.append(100.0 * abs(s * meas[ref]["width"] - mm["width"]) / mm["width"])
        scales.append(s)
    # the vanishing line is where n . ray = 0; at the centre column that is the row v0.
    # The tilt is the angle between the optical axis and the plane.
    return dict(
        frames=len(foot),
        v0=cy - foc * n_pl[2] / n_pl[1],
        f=foc,
        h=h_pl,
        tilt_deg=math.degrees(math.asin(n_pl[2])),
        scale_min=min(scales),
        travel_px=max(travel),
        foot_mean=float(np.mean(foot)),
        foot_max=max(foot),
        foot_share=100.0 * sum(foot) / max(1e-9, sum(travel)),
        height_mean=float(np.mean(height)),
        height_max=max(height),
        width_mean=float(np.mean(width)),
        width_max=max(width),
        off_plane_m=max(off),
        fit_share=fit_share,
        masks=masks,
        frame_list=frames,
        ref_frame=frames[ref],
    )


def stage_c(args):
    from . import checks as CH  # needs torch; only this stage imports it

    rep = Report(os.path.join(OUT, "tables_c.txt"))
    rep.p("PART C. Cross-check of compositor/checks.py replay() (every 10th frame, tallest mask as reference)")
    rep.p("own = own file reads, sequential decode, mask measure and 3D ray/plane geometry; theirs = checks.replay")
    out_rows = []
    for take_id, cam, ground in C_CASES:
        t = Take(take_id)
        theirs = CH.replay(t, cam, ground)
        own = own_replay(take_id, cam, ground)
        same_masks = bool(np.array_equal(t.mask("fg", cam, "mask_full", own["frame_list"]), own["masks"]))
        rep.p("")
        rep.p(
            "%s %s, %s ground, %s (%s): masks from the two decoders identical on %d frames: %s; reference frame %d"
            % (
                take_id,
                cam,
                ground,
                theirs["object"],
                "lossless" if t.lossless else "lossy",
                len(own["frame_list"]),
                "yes" if same_masks else "NO",
                own["ref_frame"],
            )
        )
        rep.p("  %-12s %14s %14s %12s" % ("figure", "checks.replay", "own", "difference"))
        worst_rel = 0.0
        for key in C_KEYS:
            a, b = float(theirs[key]), float(own[key])
            rep.p("  %-12s %14.6f %14.6f %12.2e" % (key, a, b, b - a))
            out_rows.append(
                dict(
                    take=take_id,
                    cam=cam,
                    ground=ground,
                    figure=key,
                    checks_replay=a,
                    own=b,
                    difference=b - a,
                    masks_identical=int(same_masks),
                )
            )
            if key not in ("off_plane_m",):
                worst_rel = max(worst_rel, abs(b - a) / max(1e-9, abs(a), 1.0))
        if ground == "depth":
            rep.p(
                "  (own plane: 3D total least squares, %.0f %% of the ground pixels on it; theirs: inverse-depth fit)"
                % (100.0 * own["fit_share"])
            )
        rep.p("  largest difference relative to max(1, |value|): %.2e" % worst_rel)
    write_csv(
        os.path.join(OUT, "crosscheck.csv"),
        out_rows,
        ["take", "cam", "ground", "figure", "checks_replay", "own", "difference", "masks_identical"],
    )
    rep.p("")
    rep.p("written: %s" % os.path.join(OUT, "crosscheck.csv"))
    rep.close()


# ---------------------------------------------------------------- command line


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", default="all", choices=("all", "measure", "contact", "a", "b", "c"))
    ap.add_argument(
        "--jobs", type=int, default=3, help="worker processes of the measure stage (each runs one ffmpeg at a time)"
    )
    ap.add_argument("--takes", nargs="*", help="only these take ids")
    ap.add_argument("--redo", action="store_true", help="measure again even where a cached measurement exists")
    ap.add_argument(
        "--sens-source", default="level", choices=("level", "depth"), help="label source of the main tables of part B"
    )
    a = ap.parse_args(argv)
    os.makedirs(OUT, exist_ok=True)
    if a.stage in ("all", "measure"):
        stage_measure(a)
    if a.stage in ("all", "contact"):
        stage_contact(a)
    if a.stage in ("all", "a"):
        stage_a(a)
    if a.stage in ("all", "b"):
        stage_b(a)
    if a.stage in ("all", "c"):
        stage_c(a)


if __name__ == "__main__":
    with terminal_kept():
        main()
