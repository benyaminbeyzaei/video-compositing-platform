"""Milestone 2: the four numbers of path B from a head on frozen V-JEPA features.

Today path B takes its four numbers from stored labels, which are not available when the
compositor runs for real. This module replaces them: a small head (camhead.py) on the
features of the frozen V-JEPA 2.1 ViT-B encoder reads them off the background video.
The encoder is not trained. The head is, with the label numbers as targets.

    python -m compositor.numbers manifest   the camera views to learn from and their label
                                            numbers (reads metadata only)
    python -m compositor.numbers extract    encoder features of clips of those views,
                                            plain and turned / zoomed (GPU, about a
                                            quarter of an hour)
    python -m compositor.numbers train      train the head: once per map with that map left
                                            out, six times with a sixth of the places left
                                            out, once on everything for use
    python -m compositor.numbers eval       how good the numbers are for the views left out,
                                            and what that does to path B
    python -m compositor.numbers compare    one scripted run on label numbers and on a
                                            head's numbers, side by side

Everything is written under data/camhead/ (not in git). The encoder itself runs in its own
interpreter (compositor/vjepa/vj_views.py, vj_numbers.py), because its code is downloaded.
"""

import argparse
import glob
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

from . import camhead as CH
from . import ground as G
from . import lossplot
from . import takes as T
from .video import terminal_kept

OUT = os.path.join(T.DATA, "camhead")
PROBE = os.path.join(T.DATA, "vjepa21_probe")
REPO = os.path.join(PROBE, "src", "vjepa2")
CKPT = os.path.join(PROBE, "ckpt", "vjepa2_1_vitb_dist_vitG_384.pt")
SCRIPTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vjepa")
HEAD = os.path.join(OUT, "head.pt")
JUMP_M = 0.30  # recorded height further than this from the take's median: a jump, left out
ELEVATED_M = 2.0  # recorded ground this far above the viewpoint's ground: the object is not on the ground
ON_PLANE_M = 0.10  # a fitted ground plane is believed when the recorded path lies this close to it


# ---------------------------------------------------------------- labels and manifest


def view_label(t, cam, depth=None):
    """The four numbers of one static camera view, from labels (plan, section 3.5).

    depth   optional GroundCamera from a plane fitted to the stored background depth. It
            is used when the object's recorded ground path lies on it (within
            ON_PLANE_M): it then describes the ground as it lies, slopes included.
    Otherwise the label is the plane through the recorded path where the path spans one
    ("plane"), the plane that contains a straight path and is otherwise as level as can
    be ("line"), or level ground ("point"). A straight path does not show how the ground
    slopes across it, so on sloped ground "line" and "point" labels can be well off.
    Returns (GroundCamera, kind, level-ground GroundCamera, frames left out as jumps)."""
    from .benchmark import path_camera

    pts = np.array([t.object_ground_point(i) for i in range(t.n)])
    keep = np.abs(pts[:, 2] - np.median(pts[:, 2])) <= JUMP_M
    pose = t.cam_pose(cam)
    level = G.GroundCamera.from_pose(t.intrinsics(cam), pose, float(np.median(pts[keep, 2])))
    P = T.CC.world_to_camera(pts[keep], pose)
    if depth is not None and np.isfinite(depth.h) and depth.h > 0.25:
        off = depth.ground_coords(P)[2]
        if float(np.abs(off).max()) <= ON_PLANE_M:
            return depth, "depth", level, int((~keep).sum())
    g, kind = path_camera(P, level)
    return g, kind, level, int((~keep).sum())


def cached_depth_labels():
    """{(take, camera): GroundCamera} from the plane fits the benchmark left behind
    (lossless takes only: elsewhere the stored ground tags are lossy and the fit is not
    to be trusted). Empty when the benchmark has not been run."""
    out = {}
    for p in glob.glob(os.path.join(T.DATA, "compositor_benchmark", "measure", "*.json")):
        with open(p) as f:
            meta = json.load(f)
        if meta.get("dataset") != "lossless":
            continue
        for cam, c in meta.get("cams", {}).items():
            if c.get("depth") and (c.get("depth_fit") or {}).get("inlier_share", 0.0) >= 0.5:
                out[(meta["take"], cam)] = G.GroundCamera(*c["depth"])
    return out


def take_dirs():
    return T.take_dirs()


def town(name):
    """A map's name without the suffix of its build ("Town10HD_Opt" and "Town10HD" are one town)."""
    return str(name).replace("_Opt", "")


def colour_problems(take_dir):
    """{camera: what the collection's own quality check said about its colours} for the
    cameras it found fault with (qc.json of a take; empty when there is none)."""
    try:
        with open(os.path.join(take_dir, "qc.json")) as f:
            qc = json.load(f)
    except (OSError, ValueError):
        return {}
    out = {}
    for cam, c in (qc.get("cameras") or {}).items():
        if isinstance(c, dict) and c.get("colour_problems"):
            out[cam] = str(c["colour_problems"][0])
    for p in qc.get("problems") or []:
        cam, _, what = str(p).partition(": ")
        if "colour check failed" in what:
            out.setdefault(cam, what)
    return out


# A background-only place counts as labelled when the collection's ground plane and the
# plane this code fits to the same depth picture agree this closely (camera tilt and
# tilt of the vanishing line in degrees, camera distance as a share). Where they do not,
# the ground under the camera is not one plane and the four numbers do not describe it.
AGREE = (0.5, 0.5, 0.03)


def place_views(dirs=None, threads=16, log=print):
    """The views of the background-only places (places.py) with their label numbers."""
    from concurrent.futures import ThreadPoolExecutor
    from . import places as PL

    def job(d):
        out = []
        try:
            p = PL.Place(d)
            with open(os.path.join(p.dir, "spec.json")) as f:
                anchor = json.load(f).get("anchor") or {}
        except Exception as e:
            return "%s: %s" % (os.path.basename(d), e)
        for cam in p.cams():
            flags, nums = [], None
            lab = p.label(cam)
            try:
                own = p.own_label(cam)[0]
            except Exception as e:
                own = None
                flags.append("depth not read: %s" % e)
            if lab is None or any(f in PL.REJECT for f in p.flags(cam)):
                flags.append("no label: too little ground in the picture")
            else:
                nums = [lab.v0, lab.r, lab.f, lab.h, lab.cx, lab.cy]
                if own is None:
                    flags.append("ground not one plane: no plane found in the depth picture")
                elif (
                    abs(math.degrees(own.tilt - lab.tilt)) > AGREE[0]
                    or abs(math.degrees(own.r - lab.r)) > AGREE[1]
                    or abs(own.h / lab.h - 1.0) > AGREE[2]
                ):
                    flags.append(
                        "ground not one plane: two fits differ by %.1f deg and %.0f %% of the camera distance"
                        % (abs(math.degrees(own.tilt - lab.tilt)), 100.0 * abs(own.h / lab.h - 1.0))
                    )
                if (
                    not all(np.isfinite(nums))
                    or lab.h < 0.25
                    or lab.v0 > 0.95 * p.H
                    or abs(lab.tilt) > math.radians(75.0)
                ):
                    flags.append("numbers out of range")
            out.append(
                dict(
                    id="%s/%s" % (p.id, cam),
                    take=p.id,
                    cam=cam,
                    role=None,
                    map=p.map,
                    town=town(p.map),
                    site=p.id,
                    source="place",
                    object=None,
                    lossless=False,
                    exact_depth=True,
                    video=p.path("bg", cam, "rgb"),
                    n=p.n,
                    fps=p.fps,
                    W=p.W,
                    H=p.H,
                    numbers=nums,
                    level=None,
                    kind="depth",
                    jump_frames=0,
                    xy=[anchor.get("x"), anchor.get("y")],
                    review=p.flags(cam),
                    flags=flags,
                )
            )
        return out

    views = []
    with ThreadPoolExecutor(threads) as pool:
        for got in pool.map(job, PL.place_dirs() if dirs is None else dirs):
            if isinstance(got, str):
                log("skipped place %s" % got)
            else:
                views += got
    return views


def build_manifest(dirs=None, depth_labels=None, log=print, places=True):
    """Every static pinhole camera view with its label numbers: the views of the stored
    takes (metadata only; depth_labels are the plane fits of cached_depth_labels,
    default whatever is cached), then those of the background-only places."""
    depth_labels = cached_depth_labels() if depth_labels is None else depth_labels
    views = []
    for d in take_dirs() if dirs is None else dirs:
        try:
            t = T.Take(d)
        except Exception as e:
            log("skipped %s: %s" % (os.path.basename(d), e))
            continue
        roles = {c["name"]: c.get("role") for c in t.spec.get("cameras", [])}
        ground0 = float(t.spec["anchor"]["z_ground"])
        bad_colour = colour_problems(t.dir)
        obj = t.spec.get("object") or {}
        for cam in t.cams():
            if not t.is_static(cam):
                continue
            flags = []
            if cam in bad_colour:
                flags.append("colour: %s" % bad_colour[cam][:80])
            try:
                g, kind, level, dropped = view_label(t, cam, depth_labels.get((t.id, cam)))
                nums, level_nums = (
                    [g.v0, g.r, g.f, g.h, g.cx, g.cy],
                    [level.v0, level.r, level.f, level.h, level.cx, level.cy],
                )
                if not all(np.isfinite(nums)) or g.h < 0.25 or g.v0 > 0.95 * t.H or abs(g.tilt) > math.radians(75.0):
                    flags.append("numbers out of range")
            except Exception as e:
                nums, level_nums, kind, dropped = None, None, None, 0
                flags.append("no label: %s" % e)
            if float(np.median([t.object_ground_point(i)[2] for i in range(0, t.n, 10)])) - ground0 > ELEVATED_M:
                flags.append("object not on the ground")
            views.append(
                dict(
                    id="%s/%s" % (t.id, cam),
                    take=t.id,
                    cam=cam,
                    role=roles.get(cam),
                    map=t.spec["map"],
                    town=town(t.spec["map"]),
                    site=str(t.spec.get("viewpoint_id")),
                    source="take",
                    object=obj.get("class_name") or obj.get("name"),
                    lossless=bool(t.lossless),
                    exact_depth=bool(t.lossless),
                    video=t.path("bg", cam, "rgb"),
                    n=t.n,
                    fps=t.fps,
                    W=t.W,
                    H=t.H,
                    numbers=nums,
                    level=level_nums,
                    kind=kind,
                    jump_frames=dropped,
                    xy=[t.spec["anchor"].get("x"), t.spec["anchor"].get("y")],
                    flags=flags,
                )
            )
    if places and dirs is None:
        views += place_views(log=log)
    return dict(views=views, made=time.strftime("%Y-%m-%d %H:%M:%S"))


def load_manifest(path=None):
    with open(path or os.path.join(OUT, "manifest.json")) as f:
        return json.load(f)


# ---------------------------------------------------------------- the split into training and evaluation

SPLIT_SEED = 20261115
EVAL_TOWNS = 2  # whole towns kept out of training (drawn among the towns that have no object takes)
EVAL_SHARE, VAL_SHARE = (
    0.20,
    0.10,
)  # of the places of every other town: one end for evaluation, the other for choosing the epoch
BUFFER_M = 20.0  # places this close to either end are used for nothing


def town_blocks(xy, eval_share=EVAL_SHARE, val_share=VAL_SHARE, buffer_m=BUFFER_M):
    """Cut one town's places into blocks along the direction in which they spread most:
    one end is "eval", the other "val", what lies within buffer_m of either is "buffer",
    the middle is "train". Places of a town lie metres apart and see the same things, so
    a place drawn at random would have a twin in training; a block at the end of the
    town does not. xy: positions [n, 2] in metres. Returns a list of n words."""
    P = np.asarray(xy, dtype=np.float64)
    if len(P) < 5:
        return ["train"] * len(P)
    axis = np.linalg.svd(P - P.mean(axis=0), full_matrices=False)[2][0]
    if axis[int(np.argmax(np.abs(axis)))] < 0:
        axis = -axis  # the same end every time
    s = (P - P.mean(axis=0)) @ axis
    hi, lo = np.quantile(s, 1.0 - eval_share), np.quantile(s, val_share)
    out = []
    for x in s:
        if x >= hi:
            out.append("eval")
        elif x <= lo:
            out.append("val")
        elif x > hi - buffer_m or x < lo + buffer_m:
            out.append("buffer")
        else:
            out.append("train")
    return out


def assign_split(views, towns=EVAL_TOWNS, seed=SPLIT_SEED):
    """Give every view its part in v["split"], whole places at a time:

        "eval_town"  a town no view of which is trained on (two of the towns that have
                     background-only places and no object takes, drawn with the seed)
        "eval"       the end of a town that is trained on (town_blocks)
        "val"        its other end: never trained on, used to choose the epoch
        "buffer"     next to either end: used for nothing
        "train"      the rest

    The same split serves both heads. Returns a summary."""
    rng = np.random.default_rng(seed)
    by_town = {}
    for v in views:
        by_town.setdefault(v["town"], {}).setdefault(v["site"], []).append(v)
    free = sorted(
        t for t, sites in by_town.items() if not any(v["source"] == "take" for vs in sites.values() for v in vs)
    )
    held = sorted(str(t) for t in rng.choice(free, size=min(towns, len(free)), replace=False)) if free else []
    summary = dict(seed=seed, eval_towns=held, eval_share=EVAL_SHARE, val_share=VAL_SHARE, buffer_m=BUFFER_M, towns={})
    for t, sites in sorted(by_town.items()):
        names = sorted(sites)
        if t in held:
            parts = ["eval_town"] * len(names)
        else:
            xy = [sites[n][0].get("xy") or [None, None] for n in names]
            if any(p[0] is None or p[1] is None for p in xy):
                raise ValueError("a place of %s has no position; the split is made by position" % t)
            parts = town_blocks(xy)
        for n, part in zip(names, parts):
            for v in sites[n]:
                v["split"] = part
        summary["towns"][t] = {
            k: parts.count(k) for k in ("train", "val", "eval", "eval_town", "buffer") if parts.count(k)
        }
    return summary


def split_of(views, part, usable=True):
    """Indices of the views of one part of the split (only unflagged ones by default)."""
    return {i for i, v in enumerate(views) if v.get("split") == part and not (usable and v["flags"])}


# ---------------------------------------------------------------- the encoder, in its own interpreter


def run_isolated(script, args, timeout=7200, echo=False):
    """Run one of the compositor/vjepa scripts with -I (they import downloaded code)."""
    cmd = [sys.executable, "-I", os.path.join(SCRIPTS, script)] + [str(a) for a in args]
    res = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=None if echo else subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )
    if res.returncode != 0:
        raise RuntimeError("%s failed: %s" % (script, (res.stderr or "").strip()[-1500:]))
    return res.stdout


def head_numbers(video, head=None, windows=2, encoder="real", cache=True):
    """GroundCamera of a background video from the trained head, at the video's own size.
    The video is the only input. Takes several seconds (the encoder is loaded in its own
    interpreter); the result is remembered per video file and head file."""
    head = head or HEAD
    if not os.path.isfile(head):
        raise FileNotFoundError("no trained head at %s; run python -m compositor.numbers train" % head)
    key = json.dumps(
        [
            os.path.abspath(video),
            os.path.getsize(video),
            os.path.getmtime(video),
            os.path.abspath(head),
            os.path.getmtime(head),
            windows,
            encoder,
        ]
    )
    store = os.path.join(OUT, "numbers_cache.json")
    known = {}
    if cache and os.path.isfile(store):
        with open(store) as f:
            known = json.load(f)
    if key not in known:
        clip_frames = _head_clip_frames(head)
        out = run_isolated(
            "vj_numbers.py",
            [REPO, CKPT, head, video, "--windows", windows, "--clip-frames", clip_frames, "--encoder", encoder],
            timeout=900,
        )
        known[key] = json.loads(out.strip().splitlines()[-1])
        if cache:
            os.makedirs(OUT, exist_ok=True)
            with open(store, "w") as f:
                json.dump(known, f)
    r = known[key]
    return CH.camera(r["y"], r["width"], r["height"])


def _head_clip_frames(head):
    """How many frames per clip the head was trained with (stored with it; 16 if not)."""
    try:
        return int(CH.load(head)[1].get("clip_frames", 16))
    except Exception:
        return 16


# ---------------------------------------------------------------- training


def load_features(folder=None):
    folder = folder or OUT
    with open(os.path.join(folder, "samples.json")) as f:
        info = json.load(f)
    feats = np.load(os.path.join(folder, "features.npy"), mmap_mode="r")
    return feats, info


def site_split(sites, share, seed):
    """A share of the sites, picked with a seeded shuffle (whole sites, never single views)."""
    names = sorted(set(sites))
    rng = np.random.default_rng(seed)
    rng.shuffle(names)
    return set(names[: max(1, int(round(share * len(names))))])


def place_parts(places, parts, seed):
    """{place: part number}: the places dealt into `parts` groups of about equal size, each
    map's places spread over all groups (a place is "map/viewpoint")."""
    rng = np.random.default_rng(seed)
    out, at = {}, 0
    for m in sorted({p.split("/")[0] for p in places}):
        names = sorted({p for p in places if p.split("/")[0] == m})
        rng.shuffle(names)
        for name in names:
            out[name] = at % parts
            at += 1
    return out


def fit(
    feats,
    samples,
    train_views,
    val_views,
    epochs=40,
    batch=64,
    lr=5e-4,
    weight_decay=0.05,
    device="cpu",
    seed=0,
    log=None,
    effect=1.0,
):
    """Train a head on the stored features of train_views (plain and augmented samples);
    the epoch that does best on the plain samples of val_views is kept. effect weighs the
    loss on what the numbers imply on screen against the loss on the numbers (0: numbers only)."""
    import torch

    torch.manual_seed(seed)
    ok = [i for i, s in enumerate(samples) if s.get("ok")]
    tr = np.array([i for i in ok if samples[i]["view"] in train_views])
    va = np.array([i for i in ok if samples[i]["view"] in val_views and samples[i]["plain"]])
    y_all = np.array(
        [samples[i]["y"] if samples[i].get("ok") else [0.0] * 4 for i in range(len(samples))], dtype=np.float32
    )
    xtr = torch.from_numpy(np.ascontiguousarray(feats[tr])).to(device)
    ytr = torch.from_numpy(y_all[tr]).to(device)
    xva = torch.from_numpy(np.ascontiguousarray(feats[va])).to(device)
    yva = torch.from_numpy(y_all[va]).to(device)
    head = CH.Head(dim_in=feats.shape[2], grid=CH.GRID).to(device)
    head.set_target_stats(ytr)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    steps = max(1, epochs * math.ceil(len(tr) / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    best, history, left_out = (float("inf"), None, -1), [], 0
    for ep in range(epochs):
        head.train()
        perm = torch.randperm(len(tr), device=device)
        total, counted = 0.0, 0
        for b in range(0, len(tr), batch):
            idx = perm[b : b + batch]
            l = CH.loss(head(xtr[idx].float()), ytr[idx], effect)
            opt.zero_grad()
            l.backward()
            # a step whose loss or gradient is not a number would write that into every weight, and
            # every epoch after it would be lost: such a step is left out, and counted
            if bool(torch.isfinite(l)) and all(
                bool(torch.isfinite(p.grad).all()) for p in head.parameters() if p.grad is not None
            ):
                opt.step()
                total += float(l.detach()) * len(idx)
                counted += len(idx)
            else:
                left_out += 1
            sched.step()
        head.eval()
        with torch.no_grad():
            lv = (
                float(CH.loss(torch.cat([head(xva[b : b + 256].float()) for b in range(0, len(va), 256)]), yva, effect))
                if len(va)
                else total / max(1, counted)
            )
        history.append((total / max(1, counted), lv))
        if lv < best[0]:
            best = (lv, {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}, ep)
        if log and ((ep + 1) % 5 == 0 or ep + 1 == epochs):
            log("    epoch %2d  train %.3f  held-back places %.3f" % (ep + 1, total / max(1, counted), lv))
    if left_out and log:
        log("    %d training steps left out: their loss or gradient was not a number" % left_out)
    head.load_state_dict(best[1])
    return head.eval(), dict(
        history=history,
        best_epoch=best[2] + 1,
        best_val=best[0],
        train_samples=int(len(tr)),
        val_samples=int(len(va)),
        steps_left_out=left_out,
    )


def predict_views(head, feats, samples, views, device="cpu"):
    """{view index: the four target values}, averaged over the view's plain samples."""
    import torch

    rows = {}
    for i, s in enumerate(samples):
        if s.get("ok") and s["plain"] and s["view"] in views:
            rows.setdefault(s["view"], []).append(i)
    out = {}
    with torch.no_grad():
        for v, idx in rows.items():
            x = torch.from_numpy(np.ascontiguousarray(feats[np.array(idx)])).to(device).float()
            out[v] = head(x).double().mean(dim=0).cpu().numpy()
    return out


def place(v):
    """The place a view was filmed at: town and viewpoint (several takes and cameras share one)."""
    return "%s/%s" % (v.get("town") or town(v["map"]), v["site"])


SPLIT_RUN = "training part of the split"
TESTED = ("eval_town", "eval", "val")  # the parts of the split a head trained on "train" is asked for numbers on


def train_split(folder=None, epochs=40, device=None, log=print, effect=1.0, before=None):
    """One head for a manifest with a split (assign_split): trained on the views of
    "train", the epoch chosen on "val", and asked for the numbers of every view of
    "eval_town", "eval" and "val". It is written as head.pt and is the head in use, so
    the figures of the evaluation are the figures of the head that runs.

    before  an earlier head file: its numbers for the same views are stored too, with
            whether it was trained on the view, to show what the larger set changed.
    Writes predictions.json (mode "split")."""
    import torch

    folder = folder or OUT
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    views = load_manifest(os.path.join(folder, "manifest.json"))["views"]
    feats, info = load_features(folder)
    samples = info["samples"]
    usable = {
        i
        for i, v in enumerate(views)
        if not v["flags"] and i < len(samples) // info["per_view"] and samples[i * info["per_view"]].get("ok")
    }
    part = {k: {i for i in usable if views[i].get("split") == k} for k in ("train", "val") + TESTED}
    test = set().union(*(part[k] for k in TESTED))
    log(
        "%s: %d views at %d places to train on, %d views held back for choosing the epoch, %d to predict (%s)"
        % (
            SPLIT_RUN,
            len(part["train"]),
            len({place(views[i]) for i in part["train"]}),
            len(part["val"]),
            len(test),
            ", ".join("%s %d" % (k, len(part[k])) for k in TESTED),
        )
    )
    head, rec = fit(feats, samples, part["train"], part["val"], epochs=epochs, device=device, log=log, effect=effect)
    CH.save(
        head,
        os.path.join(folder, "head.pt"),
        extra=dict(
            best_epoch=rec["best_epoch"],
            views=len(part["train"]),
            effect=effect,
            held_out="split",
            clip_frames=info.get("clip_frames", 16),
            encoder=info.get("encoder"),
        ),
    )
    log("  kept epoch %d of %d" % (rec["best_epoch"], epochs))
    ids = lambda idx: sorted(views[i]["id"] for i in idx)  # noqa: E731
    y_train = np.array([CH.targets(G.GroundCamera(*views[i]["numbers"])) for i in sorted(part["train"])])
    out = dict(
        mode="split",
        guess=[float(x) for x in y_train.mean(axis=0)],
        eval={
            views[i]["id"]: dict(y=[float(x) for x in y], part=views[i]["split"])
            for i, y in predict_views(head, feats, samples, test, device).items()
        },
        splits={
            SPLIT_RUN: dict(
                train=ids(part["train"]),
                val=ids(part["val"]),
                test=ids(test),
                history=rec["history"],
                best_epoch=rec["best_epoch"],
                steps_left_out=rec["steps_left_out"],
            )
        },
    )
    if before and os.path.isfile(before):
        old, _ = CH.load(before, device)
        seen = set()
        try:
            with open(os.path.join(os.path.dirname(os.path.abspath(before)), "predictions.json")) as f:
                for sp in json.load(f).get("splits", {}).values():
                    if not sp.get("test"):  # the run that made the head in use: trained on, or chose its epoch by
                        seen |= set(sp["train"]) | set(sp["val"])
        except (OSError, ValueError):
            pass
        out["before"] = dict(
            head=os.path.abspath(before),
            eval={
                views[i]["id"]: dict(y=[float(x) for x in y], part=views[i]["split"], saw=views[i]["id"] in seen)
                for i, y in predict_views(old, feats, samples, test, device).items()
            },
        )
    with open(os.path.join(folder, "predictions.json"), "w") as f:
        json.dump(out, f)
    lossplot.of_run(os.path.join(folder, "predictions.json"), *lossplot.STEP1, log=log)  # every run draws its own loss
    return out


def split_mode(folder=None):
    """Does the folder hold one head trained on the train part of a split (train_split),
    rather than the nine heads of the first runs (train_all)?"""
    try:
        with open(os.path.join(folder or OUT, "predictions.json")) as f:
            return json.load(f).get("mode") == "split"
    except (OSError, ValueError):
        return False


def train_all(folder=None, epochs=40, device=None, log=print, effect=1.0, parts=6, before=None):
    """Heads for testing and one for use. (For a manifest with a split: train_split.)

    map     one head per map, trained on the other maps and used on that map: numbers for
            views of a map the head never saw (head_without_<map>.pt)
    sites   the places are dealt into `parts` groups; one head per group, trained on all
            maps without that group's places and used on them: every view gets numbers
            from a head that never saw its place, on maps it knows (head_places_<n>.pt)
    use     one head trained on everything (head.pt)

    In every run a further share of the training places is held back to choose the epoch.
    Writes predictions.json: the predicted target values per view and who was in which set."""
    import torch

    folder = folder or OUT
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    views = load_manifest(os.path.join(folder, "manifest.json"))["views"]
    if any("split" in v for v in views):
        return train_split(folder, epochs=epochs, device=device, log=log, effect=effect, before=before)
    feats, info = load_features(folder)
    samples = info["samples"]
    usable = {
        i
        for i, v in enumerate(views)
        if not v["flags"] and i < len(samples) // info["per_view"] and samples[i * info["per_view"]].get("ok")
    }
    made_with = dict(clip_frames=info.get("clip_frames", 16), encoder=info.get("encoder"))
    out = dict(map={}, sites={}, splits={})

    def run(name, train, test, seed, file, extra):
        held_back = site_split([place(views[i]) for i in train], 0.15 if test else 0.10, seed)
        val = {i for i in train if place(views[i]) in held_back}
        log(
            "%s: %d views to train on, %d held back for choosing the epoch, %d to predict"
            % (name, len(train - val), len(val), len(test))
        )
        head, rec = fit(feats, samples, train - val, val, epochs=epochs, device=device, log=log, effect=effect)
        CH.save(
            head,
            os.path.join(folder, file),
            extra=dict(best_epoch=rec["best_epoch"], views=len(train - val), effect=effect, **extra, **made_with),
        )
        log("  kept epoch %d of %d" % (rec["best_epoch"], epochs))
        out["splits"][name] = dict(
            train=sorted(views[i]["id"] for i in train - val),
            val=sorted(views[i]["id"] for i in val),
            test=sorted(views[i]["id"] for i in test),
            history=rec["history"],
            best_epoch=rec["best_epoch"],
            steps_left_out=rec["steps_left_out"],
        )
        return {
            views[v]["id"]: [float(x) for x in y] for v, y in predict_views(head, feats, samples, test, device).items()
        }

    maps = sorted({views[i]["map"] for i in usable})
    if len(maps) > 1:
        for held in maps:
            test = {i for i in usable if views[i]["map"] == held}
            for vid, y in run(
                "without map %s" % held, usable - test, test, 1, "head_without_%s.pt" % held, dict(held_out=held)
            ).items():
                out["map"][vid] = dict(y=y, held_out=held)
    part_of = place_parts([place(views[i]) for i in usable], parts, seed=3)
    for k in range(parts):
        test = {i for i in usable if part_of[place(views[i])] == k}
        if not test or test == usable:
            continue
        for vid, y in run(
            "without places, part %d" % k,
            usable - test,
            test,
            4 + k,
            "head_places_%d.pt" % k,
            dict(held_out="places", part=k),
        ).items():
            out["sites"][vid] = dict(y=y, held_out="places", part=k)
    out["part_of_place"] = part_of
    run("everything", usable, set(), 2, "head.pt", dict(held_out=None))
    with open(os.path.join(folder, "predictions.json"), "w") as f:
        json.dump(out, f)
    lossplot.of_run(os.path.join(folder, "predictions.json"), *lossplot.STEP1, log=log)  # every run draws its own loss
    return out


# ---------------------------------------------------------------- evaluation


def down_tilt(y):
    """The camera's downward tilt against the ground (radians) from target values."""
    return math.atan(-float(y[0]) * math.cos(float(y[1])) / math.exp(float(y[2])))


def number_errors(y, y_true, height=720.0):
    """Errors of predicted target values in plain units: vanishing line in pixels at 720
    rows, tilt of that line in degrees, focal length and camera distance in per cent,
    and the camera's downward tilt in degrees (down_deg). The row of the vanishing line
    of a steep camera lies far above the picture and moves by many pixels per degree;
    the tilt says the same thing in a unit that does not."""
    d = np.asarray(y, dtype=np.float64) - np.asarray(y_true, dtype=np.float64)
    return dict(
        v0_px=abs(d[0]) * height,
        tilt_deg=abs(math.degrees(d[1])),
        f_pct=100.0 * abs(math.exp(d[2]) - 1.0),
        h_pct=100.0 * abs(math.exp(d[3]) - 1.0),
        units=float(np.mean(np.abs(d) / CH.SCALE)),
        down_deg=abs(math.degrees(down_tilt(y) - down_tilt(y_true))),
    )


def evaluate(folder=None, log=print, measure_dir=None):
    """Accuracy of the numbers the heads predict for views they were not trained on,
    next to a blind guess (the same numbers for every video), and the effect on path B
    where the benchmark has measured the stored masks. The rows per camera type and per
    label source only sort the results; neither is an input of the head or of the guess."""
    folder = folder or OUT
    measure_dir = measure_dir or os.path.join(T.DATA, "compositor_benchmark", "measure")
    views = load_manifest(os.path.join(folder, "manifest.json"))["views"]
    with open(os.path.join(folder, "predictions.json")) as f:
        preds = json.load(f)
    if preds.get("mode") == "split":
        return evaluate_split(folder, views, preds, measure_dir, log)
    by_id = {v["id"]: v for v in views}
    good = [v for v in views if not v["flags"]]
    y_of = {v["id"]: CH.targets(G.GroundCamera(*v["numbers"])) for v in good}
    part_of = preds.get("part_of_place", {})
    keys = ("v0_px", "tilt_deg", "f_pct", "h_pct", "units")
    result, guesses = {}, {}
    for kind, title in (
        ("map", "Views of a map the head never saw"),
        ("sites", "Places the head never saw, on maps it knows"),
    ):
        rows = []
        for vid, p in preds.get(kind, {}).items():
            v = by_id[vid]
            # the yardstick: one set of numbers for every video, the mean of the views the head was trained
            # on. It uses no input at all; the camera type is a label and is not known either.
            mine = v["map"] if kind == "map" else part_of.get(place(v))
            if (kind, mine) not in guesses:
                known = [w for w in good if (w["map"] if kind == "map" else part_of.get(place(w))) != mine]
                guesses[(kind, mine)] = np.mean([y_of[w["id"]] for w in known], axis=0)
            guess = guesses[(kind, mine)]
            rows.append(
                dict(
                    id=vid,
                    role=v["role"],
                    map=v["map"],
                    kind=v["kind"],
                    head=number_errors(p["y"], y_of[vid]),
                    guess=number_errors(guess, y_of[vid]),
                    y=p["y"],
                    guess_y=[float(x) for x in guess],
                )
            )
        if not rows:
            continue

        def line(name, sel):
            if sel:
                cells = [
                    " | ".join(
                        "%5.1f / %5.1f"
                        % (np.median([r[who][k] for r in sel]), np.percentile([r[who][k] for r in sel], 90))
                        for k in keys
                    )
                    for who in ("head", "guess")
                ]
                log("%-22s %4d | %s || %s" % (name, len(sel), cells[0], cells[1]))

        log("")
        log("%s. Each cell: median / 90th percentile over views." % title)
        log(
            "columns: vanishing line px | tilt deg | focal % | camera distance % | mean error in units worth about 5 % of travel"
        )
        log(
            "%-22s %4s | %s || %s"
            % (
                "group",
                "n",
                "from the head",
                "blind guess: the same numbers for every video (mean of the training views)",
            )
        )
        line("all", rows)
        for m in sorted({r["map"] for r in rows}):
            line("map " + m, [r for r in rows if r["map"] == m])
        for role in sorted({str(r["role"]) for r in rows}):
            line("camera " + role, [r for r in rows if str(r["role"]) == role])
        for k in sorted({str(r["kind"]) for r in rows}):
            line("label from " + k, [r for r in rows if str(r["kind"]) == k])
        result[kind] = dict(rows=rows)
        if os.path.isdir(measure_dir):
            result[kind]["replay"] = replay_effect(rows, by_id, measure_dir, log)
    if os.path.isdir(measure_dir) and os.path.abspath(measure_dir) == os.path.abspath(
        os.path.join(T.DATA, "compositor_benchmark", "measure")
    ):
        result["classes"] = class_table(result, log)
    with open(os.path.join(folder, "evaluation.json"), "w") as f:
        json.dump(result, f)
    return result


PARTS = (("eval_town", "Views of a town the head never saw"), ("eval", "Areas the head never saw, in towns it knows"))
STEEP = (
    (0.0, 10.0, "camera tilted down less than 10 deg"),
    (10.0, 25.0, "10 to 25 deg"),
    (25.0, 91.0, "more than 25 deg"),
)


def evaluate_split(folder, views, preds, measure_dir, log=print):
    """The tables for a head trained on the train part of a split (train_split): its
    numbers on the two parts it never saw, next to the blind guess (the mean of the
    training views, the same for every video) and, where an earlier head's numbers were
    stored, next to that head on the views it had not been trained on either. Then path
    B against the stored masks of the evaluation takes, as the benchmark's table."""
    by_id = {v["id"]: v for v in views}
    y_of = {v["id"]: CH.targets(G.GroundCamera(*v["numbers"])) for v in views if not v["flags"]}
    guess = [float(x) for x in preds["guess"]]
    before = (preds.get("before") or {}).get("eval", {})
    keys = ("down_deg", "v0_px", "tilt_deg", "f_pct", "h_pct", "units")
    result = {}
    for part, title in PARTS:
        rows = []
        for vid, p in preds["eval"].items():
            if p["part"] != part:
                continue
            v = by_id[vid]
            r = dict(
                id=vid,
                role=v["role"],
                map=v["map"],
                town=v.get("town"),
                source=v.get("source"),
                kind=v["kind"],
                object=v.get("object"),
                down=math.degrees(down_tilt(y_of[vid])),
                head=number_errors(p["y"], y_of[vid]),
                guess=number_errors(guess, y_of[vid]),
                y=p["y"],
                guess_y=guess,
            )
            b = before.get(vid)
            if b is not None and not b.get("saw"):
                r["before"], r["before_y"] = number_errors(b["y"], y_of[vid]), b["y"]
            rows.append(r)
        if not rows:
            continue
        who = ["head", "guess"] + (["before"] if any("before" in r for r in rows) else [])

        def line(name, sel):
            if not sel:
                return
            cells = []
            for w in who:
                has = [r for r in sel if w in r]
                cells.append(
                    " | ".join(
                        "%5.1f / %5.1f" % (np.median([r[w][k] for r in has]), np.percentile([r[w][k] for r in has], 90))
                        for k in keys
                    )
                    + (" (%d)" % len(has) if w == "before" else "")
                    if has
                    else "-"
                )
            log("%-38s %4d | %s" % (name, len(sel), " || ".join(cells)))

        log("")
        log("%s. Each cell: median / 90th percentile over views." % title)
        log(
            "columns: camera tilt deg | vanishing line px | tilt of the line deg | focal %% | camera distance %% | mean error in units worth about 5 %% of travel".replace(
                "%%", "%"
            )
        )
        log(
            "%-38s %4s | %s"
            % (
                "group",
                "n",
                " || ".join(
                    dict(
                        head="from the head",
                        guess="blind guess: the same numbers for every video (mean of the training views)",
                        before="the earlier head, on the views it was not trained on (their number)",
                    )[w]
                    for w in who
                ),
            )
        )
        line("all", rows)
        for t in sorted({str(r["town"]) for r in rows}):
            line("town " + t, [r for r in rows if str(r["town"]) == t])
        for src, name in (("take", "views of object takes"), ("place", "background-only places")):
            line(name, [r for r in rows if r["source"] == src])
        for lo, hi, name in STEEP:
            line(name, [r for r in rows if lo <= r["down"] < hi])
        for k in sorted({str(r["kind"]) for r in rows}):
            line("label from " + k, [r for r in rows if str(r["kind"]) == k])
        result[part] = dict(rows=rows)
        if os.path.isdir(measure_dir):
            result[part]["replay"] = replay_effect(rows, by_id, measure_dir, log)
    if os.path.isdir(measure_dir) and "eval" in result:
        takes = {by_id[r["id"]]["take"] for r in result["eval"]["rows"] if r["source"] == "take"}
        result["classes"] = class_table(
            result,
            log,
            kinds=("eval",),
            only=takes,
            same_views=True,
            objects={vid: v.get("object") for vid, v in by_id.items()},
        )
    with open(os.path.join(folder, "evaluation.json"), "w") as f:
        json.dump(result, f)
    return result


CLASS_SOURCES = (
    ("labels", "labels (level ground), as the benchmark"),
    ("sites", "end to end, head never saw the place"),
    ("map", "end to end, head never saw the map"),
    ("eval", "end to end, head never saw the area"),
    ("before", "end to end, the head of the first set"),
    ("guess", "blind guess, same numbers for every video"),
)
MAIN_OBJECTS = ("bin", "car", "pedestrian")  # the other props are few each and are shown as one group


def class_table(result, log=print, kinds=("sites", "map"), only=None, objects=None, same_views=False):
    """The replay table of the path B benchmark with the numbers taken end to end from
    the head instead of from labels.

    The benchmark's table A1 (compositor/benchmark.py): the clean take-cameras; path B
    started at the frame with the tallest mask and commanded the recorded metres to every
    other usable frame; per take-camera the mean error of the object's height, of the
    foot, and the foot error as a share of the on-screen travel; per object class the
    median, the 90th percentile and the worst of those. Here the same take-cameras, the
    same reference frame and the same commanded metres (those of the level-ground
    labels), with path B's camera replaced by the numbers a head read off the background
    video: once by a head that never saw the place, once by one that never saw the map.
    A set of numbers that puts the reference frame's foot above its vanishing line cannot
    drive path B: counted, and counted as the worst in the percentiles.

    kinds       which sets of head numbers of `result` to show ("eval" for a head trained
                on the train part of a split)
    only        measure only these takes
    objects     {view id: object class}; classes other than bin, car and pedestrian are
                shown as one group
    same_views  count every source on the views the first kind has numbers for"""
    from . import benchmark as B

    measures = B.load_measures(only=only)
    rows, _ = B.build_rows(measures)
    by_take = {meta["take"]: (meta, arr) for meta, arr in measures}
    kinds = tuple(k for k in kinds if k in result)
    pred = {kind: {r["id"]: r for r in result[kind].get("rows", [])} for kind in kinds}
    first = pred[kinds[0] if "sites" not in kinds else "sites"] if kinds else {}
    out = []
    for r in rows:
        if r["source"] != "level" or not r.get("clean") or r.get("status") != "ok":
            continue
        meta, arr = by_take[r["take"]]
        vid = "%s/%s" % (r["take"], r["cam"])
        cls = (objects or {}).get(vid) or r["object"]
        rec = dict(
            id=vid,
            object=cls if cls in MAIN_OBJECTS else "other prop",
            labels=dict(height=r["near_height_mean"], foot=r["near_foot_mean"], share=r["near_share"]),
        )
        m = B.frame_measures(arr[r["cam"] + "_stats"], meta["W"], meta["H"])
        level = B.camera_from(meta["cams"][r["cam"]]["level"])
        X, Y, _ = level.ground_coords(arr[r["cam"] + "_P"])
        idx = np.flatnonzero(m["usable"])
        for name in kinds + ("before", "guess"):
            src = (first if name in ("guess", "before") else pred[name]).get(vid)
            y = None if src is None else src.get(dict(guess="guess_y", before="before_y").get(name, "y"))
            if y is None:
                rec[name] = "no numbers"  # the view is not among those the head was tested on
                continue
            g = CH.camera(y, meta["W"], meta["H"])
            e = B.summary(B.pair_errors(g, X, Y, m, [r["near_ref"]], idx), "near")
            rec[name] = (
                dict(height=e["near_height_mean"], foot=e["near_foot_mean"], share=e["near_share"])
                if e["near_frames"]
                else None
            )
        out.append(rec)
    if not out:
        return out
    log("")
    log(
        "Path B on the benchmark's clean take-cameras (its table A1): reference = tallest mask, all frames, the recorded metres commanded."
    )
    log(
        "Each cell: median / 90th percentile / worst over the take-cameras. (A head of an earlier, smaller set is shown on the views "
        "it was not trained on.)"
        if any(o.get("before", "no numbers") != "no numbers" for o in out)
        else "Each cell: median / 90th percentile / worst over the take-cameras."
    )
    log(
        "%-44s %-11s %4s | %-20s | %-22s | %-22s | %s"
        % ("numbers from", "object", "n", "height error %", "foot error px", "foot error, % of travel", "cannot run")
    )
    if kinds and not any(any(o.get(k) != "no numbers" for k in kinds) for o in out):
        return []
    for name, title in CLASS_SOURCES:
        for obj in ["all"] + sorted({o["object"] for o in out}):
            sel = [
                o
                for o in out
                if (obj == "all" or o["object"] == obj)
                and o.get(name, "no numbers") != "no numbers"
                and not (same_views and kinds and o.get(kinds[0]) == "no numbers")
            ]
            if not sel:
                continue
            cells = []
            for k in ("height", "foot", "share"):
                col = np.array([o[name][k] if o[name] else np.inf for o in sel])
                ran = col[np.isfinite(col)]
                cells.append(
                    "%5.1f / %5.1f / %5.1f"
                    % (np.median(col), np.percentile(col, 90), ran.max() if len(ran) else np.inf)
                )
            log(
                "%-44s %-11s %4d | %-20s | %-22s | %-22s | %d"
                % (title, obj, len(sel), cells[0], cells[1], cells[2], sum(1 for o in sel if o[name] is None))
            )
    return out


def replay_effect(rows, by_id, measure_dir, log=print):
    """Path B against the stored masks, driven by the label numbers (the best it can do),
    by the head's numbers and by the blind guess. Uses the mask measurements the benchmark left
    behind. Two measurements per view:

    replay    path B started at the nearest frame and commanded the recorded metres: how
              far the foot lands from the stored mask and how far the height is off. All
              four numbers enter; the camera's distance to the ground and the focal
              length set how many pixels a metre is.
    size_at   the object taken to be where the stored mask stood (a user steers by sight):
              how far the size path B gives it there is off. Only the vanishing line and
              its tilt enter. `grow` is how much the stored object's height changes in
              the take; where it hardly changes any numbers will do.

    A set of numbers that puts the object's start above its own vanishing line cannot
    drive path B at all: such views are counted, and count as the worst in the percentiles."""
    from . import benchmark as B

    out = []
    for r in rows:
        v = by_id[r["id"]]
        mpath = os.path.join(measure_dir, v["take"] + ".npz")
        if not os.path.isfile(mpath):
            continue
        arr = np.load(mpath)
        if v["cam"] + "_stats" not in arr:
            continue
        with open(mpath[:-4] + ".json") as f:
            meta = json.load(f)
        if (meta.get("fg_pose_max_dev_m") or 0.0) > 0.01 or meta.get("fg_pose_frames_over_1cm"):
            continue  # the stored mask is displaced: no truth to compare with
        m = B.frame_measures(arr[v["cam"] + "_stats"], v["W"], v["H"])
        label = G.GroundCamera(*v["numbers"])
        X, Y, _ = label.ground_coords(arr[v["cam"] + "_P"])
        with np.errstate(invalid="ignore"):
            idx = np.flatnonzero(m["usable"] & (label.line_distance(m["u"], m["v"]) > 0))
        if len(idx) < 20:
            continue
        near = idx[int(np.argmax(m["height"][idx]))]
        hgt = m["height"]
        rec = dict(id=r["id"], role=r["role"], grow=float(hgt[idx].max() / hgt[idx].min()))
        for name, g in (
            ("label", label),
            ("head", CH.camera(r["y"], v["W"], v["H"])),
            ("guess", CH.camera(r["guess_y"], v["W"], v["H"])),
        ):
            s = B.summary(B.pair_errors(g, X, Y, m, [near], idx), "e")
            if not s["e_frames"]:
                rec[name] = None
                continue
            size = g.line_distance(m["u"][idx], m["v"][idx]) / g.line_distance(m["u"][near], m["v"][near])
            rec[name] = dict(
                height=s["e_height_mean"],
                share=s["e_share"],
                foot=s["e_foot_mean"],
                size_at=float(np.mean(100.0 * np.abs(size * hgt[near] / hgt[idx] - 1.0))),
            )
        if rec["label"] is not None:
            out.append(rec)
    if out:
        log("")
        log(
            "Path B against the stored masks on %d of those views (median / 90th percentile of the per-view mean):"
            % len(out)
        )
        for name, title in (
            ("label", "with label numbers (the best path B can do)"),
            ("head", "with the head's numbers"),
            ("guess", "with the blind guess (same numbers for every video)"),
        ):
            col = lambda k: [o[name][k] if o[name] else float("inf") for o in out]  # noqa: E731
            log(
                "  %-52s object height off %5.1f / %5.1f %% | foot off %5.1f / %6.1f px = %5.1f / %5.1f %% of travel | cannot run on %d views"
                % (
                    title,
                    np.median(col("height")),
                    np.percentile(col("height"), 90),
                    np.median(col("foot")),
                    np.percentile(col("foot"), 90),
                    np.median(col("share")),
                    np.percentile(col("share"), 90),
                    sum(1 for o in out if o[name] is None),
                )
            )
        log(
            "Size where the object actually stood (steering by sight; only the vanishing line and its tilt enter), off by:"
        )
        for lo, hi, what in (
            (1.0, 1.3, "its height changes less than 1.3 times in the take"),
            (1.3, 2.0, "1.3 to 2 times"),
            (2.0, 1e9, "more than 2 times"),
        ):
            sel = [o for o in out if lo <= o["grow"] < hi]
            if not sel:
                continue
            cells = []
            for name in ("label", "head", "guess"):
                col = [o[name]["size_at"] if o[name] else float("inf") for o in sel]
                cells.append("%5.1f / %5.1f %%" % (np.median(col), np.percentile(col, 90)))
            log(
                "  %-52s %4d views | labels %s | head %s | blind guess %s"
                % (what, len(sel), cells[0], cells[1], cells[2])
            )
    return out


# ---------------------------------------------------------------- the same run on both sets of numbers

SPLIT_OF = dict(map="without map %s", places="without places, part %d", use="everything")
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def part_of_place(where, folder=None):
    """The group of places the given place ("map/viewpoint") was dealt into for the places
    test (0 for a place the training never had, or when there is no record)."""
    try:
        with open(os.path.join(folder or OUT, "predictions.json")) as f:
            return int(json.load(f)["part_of_place"].get(where, 0))
    except (OSError, KeyError):
        return 0


def head_file(which, map_name, folder=None, where=None):
    """The head file to use on a background of the given map and place: "map" = the head
    that never saw that map, "places" = the head that never saw that place, "use" = the
    head trained on everything. Anything else is taken as a path."""
    if which in ("map", "places", "use") and split_mode(folder):
        return os.path.join(folder or OUT, "head.pt")  # one head: what it has seen is said by seen_by
    names = dict(
        map="head_without_%s.pt" % map_name, places="head_places_%d.pt" % part_of_place(where, folder), use="head.pt"
    )
    return os.path.join(folder or OUT, names[which]) if which in names else which


def seen_by(view_id, which, map_name, folder=None, where=None):
    """What the chosen head has seen of this view: "trained on it", "chose its epoch by
    it", "never saw it", or "unknown" (no record of the training sets)."""
    try:
        with open(os.path.join(folder or OUT, "predictions.json")) as f:
            preds = json.load(f)
            if preds.get("mode") == "split":
                name = SPLIT_RUN
            else:
                name = (
                    SPLIT_OF[which] % (map_name if which == "map" else part_of_place(where, folder))
                    if which != "use"
                    else SPLIT_OF[which]
                )
            sp = preds["splits"][name]
    except (OSError, KeyError):
        return "unknown"
    return (
        "trained on it"
        if view_id in sp["train"]
        else "chose its epoch by it"
        if view_id in sp["val"]
        else "never saw it"
    )


def compare(
    bg,
    obj,
    out,
    keys=None,
    path=None,
    cam="cam1",
    head="map",
    start=None,
    speed=1.5,
    device=None,
    folder=None,
    encoder="real",
    log=print,
):
    """The same scripted run twice: path B on the label numbers of the background view and
    on the numbers a head reads off the background video. Both start at the same pixel
    with the same size, so they differ only in where the keys take the object and how its
    size follows.

    Writes <out>_labels.mp4, <out>_head.mp4, their trail images (.png) and <out>_both.mp4
    (labels left, head right). Returns the two sets of numbers and how far apart the runs
    get: the foot in pixels and as a share of the furthest the foot travels, the size in
    per cent."""
    import torch
    from . import render as R

    folder = folder or OUT
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    t = T.Take(bg)
    vid = "%s/%s" % (t.id, cam)
    where = "%s/%s" % (t.spec["map"], t.spec.get("viewpoint_id"))
    file = head_file(head, t.spec["map"], folder, where)
    t0 = time.time()
    g = head_numbers(t.path("bg", cam, "rgb"), head=file, encoder=encoder, cache=encoder == "real")
    read_s = time.time() - t0
    label = None
    if os.path.isfile(os.path.join(folder, "manifest.json")):
        known = {v["id"]: v for v in load_manifest(os.path.join(folder, "manifest.json"))["views"]}
        if vid in known and known[vid]["numbers"]:
            label = G.GroundCamera(*known[vid]["numbers"])
    label = label or t.camera(cam, "level")
    quiet = lambda *a: None  # noqa: E731
    # step 3 is left out of both runs: this comparison is about where step 1 puts the object
    a = R.render(
        bg,
        obj,
        out + "_labels.mp4",
        keys,
        cam=cam,
        start=start,
        speed=speed,
        device=device,
        path=path,
        trail=out + "_labels.png",
        numbers=label,
        occlusion="off",
        log=quiet,
    )
    b = R.render(
        bg,
        obj,
        out + "_head.mp4",
        keys,
        cam=cam,
        start=a["start"],
        size=a["start_scale"],
        speed=speed,
        device=device,
        path=path,
        trail=out + "_head.png",
        numbers=g,
        occlusion="off",
        log=quiet,
    )

    def text(words):
        if not os.path.isfile(FONT):
            return "null"
        return (
            "drawtext=fontfile=%s:text='%s':x=24:y=24:fontsize=30:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=8"
            % (FONT, words)
        )

    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-y",
            "-i",
            out + "_labels.mp4",
            "-i",
            out + "_head.mp4",
            "-filter_complex",
            "[0:v]%s[a];[1:v]%s[b];[a][b]hstack=inputs=2" % (text("label numbers"), text("numbers from the head")),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            out + "_both.mp4",
        ],
        stdin=subprocess.DEVNULL,
        check=True,
    )
    ta, tb = np.array(a["track"]), np.array(b["track"])
    n = min(len(ta), len(tb))
    apart = np.hypot(ta[:n, 0] - tb[:n, 0], ta[:n, 1] - tb[:n, 1])
    travel = float(np.hypot(ta[:n, 0] - ta[0, 0], ta[:n, 1] - ta[0, 1]).max())
    size = 100.0 * np.abs(tb[:n, 2] / ta[:n, 2] - 1.0)
    e = number_errors(CH.targets(g), CH.targets(label), height=2.0 * label.cy)
    res = dict(
        view=vid,
        head=os.path.basename(file),
        seen=seen_by(vid, head, t.spec["map"], folder, where),
        read_s=read_s,
        label=[label.v0, label.r, label.f, label.h],
        predicted=[g.v0, g.r, g.f, g.h],
        errors=e,
        foot_mean_px=float(apart.mean()),
        foot_max_px=float(apart.max()),
        travel_px=travel,
        foot_share_pct=100.0 * float(apart.max()) / max(travel, 1e-9),
        size_mean_pct=float(size.mean()),
        size_max_pct=float(size.max()),
        frames=int(n),
        files=[out + "_both.mp4", out + "_labels.png", out + "_head.png"],
    )
    log("%s with %s (the head %s)" % (vid, res["head"], res["seen"]))
    log(
        "  labels: vanishing line row %.0f, tilt %.1f deg, focal length %.0f px, camera %.2f m from the ground"
        % (label.v0, math.degrees(label.r), label.f, label.h)
    )
    log(
        "  head:   vanishing line row %.0f, tilt %.1f deg, focal length %.0f px, camera %.2f m from the ground  (%.1f s to read them)"
        % (g.v0, math.degrees(g.r), g.f, g.h, read_s)
    )
    log("  off by: %.0f px, %.1f deg, %.0f %%, %.0f %%" % (e["v0_px"], e["tilt_deg"], e["f_pct"], e["h_pct"]))
    log(
        "  the two runs over %d frames: foot apart %.1f px on average, %.1f px at most (%.0f %% of the %.0f px it travels); "
        "size apart %.1f %% on average, %.1f %% at most"
        % (
            n,
            res["foot_mean_px"],
            res["foot_max_px"],
            res["foot_share_pct"],
            travel,
            res["size_mean_pct"],
            res["size_max_pct"],
        )
    )
    return res


# ---------------------------------------------------------------- command line


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=("manifest", "extract", "train", "eval", "compare"))
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--windows", type=int, default=4, help="extract: plain clips per view")
    ap.add_argument("--aug", type=int, default=8, help="extract: turned and zoomed clips per view")
    ap.add_argument(
        "--clip-frames", type=int, default=16, help="extract: frames per clip; 1 = single images, for comparison"
    )
    ap.add_argument("--limit", type=int, default=None, help="extract: only the first N views (for a trial)")
    ap.add_argument(
        "--encoder", default="real", choices=("real", "stub"), help="extract: stub = no encoder, plumbing test only"
    )
    ap.add_argument("--epochs", type=int, default=40, help="train")
    ap.add_argument(
        "--effect",
        type=float,
        default=1.0,
        help="train: weight of the loss on what the numbers imply on screen "
        "(size ratio and screen step); 0 = loss on the four numbers only",
    )
    ap.add_argument("--device", default=None)
    ap.add_argument(
        "--before",
        default=None,
        help="train (with a split): an earlier head file; its numbers on the same views are "
        "stored and shown next to the new head's",
    )
    ap.add_argument("--bg", help="compare: take whose background clip is used")
    ap.add_argument("--obj", help="compare: take whose object clip is inserted")
    ap.add_argument("--cam", default="cam1", help="compare")
    ap.add_argument("--keys", default=None, help='compare: key script, for example "idle:0.5,w:3,d:2,s:3,a:2"')
    ap.add_argument("--path", default=None, help='compare: smooth ground path, for example "circle:r=2,T=10"')
    ap.add_argument("--start", default=None, help="compare: u,v start pixel of the foot")
    ap.add_argument(
        "--head",
        default="map",
        help="compare: map = the head that never saw the background's map (default), "
        "places = the head that never saw the background's place, use = the head "
        "trained on everything, or a head file",
    )
    ap.add_argument(
        "--name", default=None, help="compare: output file stem (default: under data/compositor_demo/head/)"
    )
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    if a.command == "manifest":
        man = build_manifest()
        man["split"] = assign_split(man["views"])
        with open(os.path.join(a.out, "manifest.json"), "w") as f:
            json.dump(man, f)
        views = man["views"]
        flagged = [v for v in views if v["flags"]]
        print("%d static pinhole views, %d usable, %d flagged" % (len(views), len(views) - len(flagged), len(flagged)))
        print(
            "split (seed %d): towns kept out whole: %s" % (man["split"]["seed"], ", ".join(man["split"]["eval_towns"]))
        )
        for part in ("train", "val", "eval", "eval_town", "buffer"):
            sel = [v for v in views if v["split"] == part and not v["flags"]]
            print(
                "  %-9s %4d usable views at %3d places (%d from takes, %d background-only)"
                % (
                    part,
                    len(sel),
                    len({place(v) for v in sel}),
                    sum(v["source"] == "take" for v in sel),
                    sum(v["source"] == "place" for v in sel),
                )
            )
        for name in sorted({v["map"] for v in views}):
            print(
                "  map %s: %d usable views at %d sites"
                % (
                    name,
                    sum(1 for v in views if v["map"] == name and not v["flags"]),
                    len({v["site"] for v in views if v["map"] == name and not v["flags"]}),
                )
            )
        kinds = {}
        for v in views:
            if not v["flags"]:
                kinds[v["kind"]] = kinds.get(v["kind"], 0) + 1
        print("  ground label from: %s" % ", ".join("%s %d" % kv for kv in sorted(kinds.items())))
        for v in flagged:
            print("  flagged %s: %s" % (v["id"], "; ".join(v["flags"])))
    elif a.command == "extract":
        args = [
            REPO,
            CKPT,
            os.path.join(a.out, "manifest.json"),
            a.out,
            "--windows",
            a.windows,
            "--aug",
            a.aug,
            "--clip-frames",
            a.clip_frames,
            "--encoder",
            a.encoder,
        ]
        if a.limit:
            args += ["--limit", a.limit]
        if a.device:
            args += ["--device", a.device]
        run_isolated("vj_views.py", args, echo=True)
    elif a.command == "train":
        train_all(a.out, epochs=a.epochs, device=a.device, effect=a.effect, before=a.before)
        evaluate(a.out)
    elif a.command == "compare":
        if not a.bg or not a.obj or (a.keys is None) == (a.path is None):
            ap.error("compare needs --bg, --obj and either --keys or --path")
        stem = a.name or os.path.join(T.DATA, "compositor_demo", "head", "%s_%s_%s" % (a.bg, a.cam, a.obj))
        os.makedirs(os.path.dirname(os.path.abspath(stem)), exist_ok=True)
        compare(
            a.bg,
            a.obj,
            stem,
            keys=a.keys,
            path=a.path,
            cam=a.cam,
            head=a.head,
            device=a.device,
            folder=a.out,
            start=tuple(float(x) for x in a.start.split(",")) if a.start else None,
        )
    else:
        evaluate(a.out)


if __name__ == "__main__":
    with terminal_kept():
        main()
