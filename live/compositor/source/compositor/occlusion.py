"""Step 3, the occlusion mask: labels, training and scoring of the head (occhead.py).

The label is what the dataset stores for every take: the object's complete mask (from
the foreground run) against its visible mask in the composite. Where the two differ, the
background is in front. The head never sees the composite: its inputs are the background
video and the complete alpha, as at run time.

The stored objects only stand where their takes put them. For other spots of the ground
the label is generated from the stored background depth, on the lossless takes where it
is exact: a silhouette taken from another take is stood on the ground at a random spot,
and whatever the depth says is nearer than an upright card there hides it
(docs/compositor_plan.md, section 5).

    python -m compositor.occlusion survey     how much occlusion each stored view holds
                                              (reads masks only, two minutes)
    python -m compositor.occlusion extract    encoder features per 16 px block for every
                                              view (GPU, a few minutes)
    python -m compositor.occlusion samples    the training windows: background frame,
                                              complete alpha, visible alpha
    python -m compositor.occlusion train      train with whole places and whole maps left
                                              out, and once on everything for use
    python -m compositor.occlusion eval       the tables again
    python -m compositor.occlusion replay     the head on one stored take through the
                                              run-time path, against the stored visible mask
    python -m compositor.occlusion compare    one scripted run without and with step 3,
                                              side by side
    python -m compositor.occlusion consistency  how steady the head's answer is from frame
                                              to frame, on views it was not trained on

Everything is written under data/occlusion/ (not in git). The views are those of
data/camhead/manifest.json (python -m compositor.numbers manifest).
"""

import argparse
import json
import math
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import ground as G
from . import lossplot
from . import numbers as N
from . import occhead as OH
from . import takes as T
from .video import terminal_kept

OUT = os.path.join(T.DATA, "occlusion")
STEP = 3  # the survey looks at every 3rd frame
PRESENT_PX = 50  # a complete mask smaller than this is not used
CLEAR, HIDDEN = (
    0.05,
    0.95,
)  # hidden share of the complete mask: up to CLEAR nothing is in front, from HIDDEN the object is gone
KINDS = ("part", "clear", "hidden")
OBJECTS = (
    ("prop", "bin"),
    ("vehicle", "car"),
    ("walker", "pedestrian"),
)  # the kinds of object in the takes, and what the tables call them


# ---------------------------------------------------------------- which views, which frames


def displaced(t):
    """Is the take's standalone object render displaced from the composite? Then its
    complete mask is the two silhouettes side by side and says nothing about occlusion
    (docs/compositor_plan.md, section 7)."""
    fg = t.runs["fg"].get("fg") or {}
    return bool((fg.get("object_pose_max_dev_m") or 0.0) > 0.01 or (fg.get("object_pose_frames_over_1cm") or []))


def _mask_frames(path, w, h, step):
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-i",
        path,
        "-vf",
        "select=not(mod(n\\,%d))" % step,
        "-vsync",
        "0",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "-",
    ]
    buf = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True).stdout
    return np.frombuffer(buf, np.uint8).reshape(-1, h, w) > 127


def survey_view(v, step=STEP):
    """Per sampled frame of one view: pixels of the complete mask, how many of them are
    visible in the composite, and whether the mask is clear of the picture's border.
    A background-only place has no object: its record holds no frames."""
    if v.get("source") == "place":
        return dict(id=v["id"], step=step, displaced=False, object=None, full=[], visible=[], cut=[], height=[])
    t = T.Take(v["take"])
    rec = dict(id=v["id"], step=step, displaced=displaced(t), object=t.kind)
    try:
        full = _mask_frames(t.path("fg", v["cam"], "mask_full"), t.W, t.H, step)
        vis = _mask_frames(t.path("comp", v["cam"], "mask_visible"), t.W, t.H, step)
    except Exception as e:
        return dict(rec, error="%s: %s" % (type(e).__name__, e))
    n = min(len(full), len(vis))
    full, vis = full[:n], vis[:n]
    rows, cols = full.any(axis=2), full.any(axis=1)
    cut = rows[:, 0] | rows[:, -1] | cols[:, 0] | cols[:, -1]
    return dict(
        rec,
        full=full.reshape(n, -1).sum(axis=1).tolist(),
        visible=(vis & full).reshape(n, -1).sum(axis=1).tolist(),
        cut=cut.astype(int).tolist(),
        height=rows.sum(axis=1).tolist(),
    )


def survey(folder=None, manifest=None, threads=10, log=print):
    folder = folder or OUT
    views = N.load_manifest(manifest)["views"]
    t0 = time.time()

    def job(v):
        try:
            return survey_view(v)
        except Exception as e:  # one unreadable take must not end the run
            return dict(id=v["id"], step=STEP, displaced=False, object=None, error="%s: %s" % (type(e).__name__, e))

    with ThreadPoolExecutor(threads) as pool:
        out = list(pool.map(job, views))
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "survey.json"), "w") as f:
        json.dump(out, f)
    log(
        "%d views surveyed in %.0f s, %d could not be read"
        % (len(out), time.time() - t0, sum(1 for o in out if "error" in o))
    )
    return out


def hidden_share(o):
    """Per sampled frame of a surveyed view: the share of the complete mask that the
    composite hides (nan where the object is absent or cut by the picture's border)."""
    f, v = np.array(o["full"], dtype=np.float64), np.array(o["visible"], dtype=np.float64)
    ok = (f >= PRESENT_PX) & (np.array(o["cut"]) == 0)
    return np.where(ok, 1.0 - v / np.maximum(f, 1.0), np.nan)


def choose(o, caps=(60, 10, 6)):
    """The frames of a surveyed view to learn from: up to caps[0] partly hidden ones, caps[1]
    with nothing in front, caps[2] fully hidden, each spread evenly over those there are.
    Returns [(frame, kind, hidden share)]."""
    share = hidden_share(o)
    with np.errstate(invalid="ignore"):
        groups = dict(part=(share > CLEAR) & (share < HIDDEN), clear=share <= CLEAR, hidden=share >= HIDDEN)
    out = []
    for kind, cap in zip(KINDS, caps):
        idx = np.flatnonzero(groups[kind])
        if len(idx) > cap:
            idx = idx[np.round(np.linspace(0, len(idx) - 1, cap)).astype(int)]
        out += [(int(i) * o["step"], kind, float(share[i])) for i in idx]
    return sorted(out)


def usable(views, surveyed):
    """Indices of the views to learn from and to score on: label not flagged, video
    read, and the object's standalone render not displaced."""
    return [
        i for i, (v, o) in enumerate(zip(views, surveyed)) if not v["flags"] and "error" not in o and not o["displaced"]
    ]


# ---------------------------------------------------------------- the training windows


def view_samples(v, frames, size, rng):
    """The windows of one view: for each chosen frame the background window, the
    complete alpha and the visible alpha in it, and the placement."""
    import torch

    t = T.Take(v["take"])
    idx = [f for f, _, _ in frames]
    bg = t.rgb("bg", v["cam"], "rgb", idx)
    full = t.mask("fg", v["cam"], "mask_full", idx)
    vis = t.mask("comp", v["cam"], "mask_visible", idx)
    out = []
    for k, (f, kind, share) in enumerate(frames):
        p = OH.placement(full[k])
        if p is None:
            continue
        box, foot = p
        win = OH.window(
            box, foot, OH.SIDE * rng.uniform(0.9, 1.3), (rng.uniform(-0.06, 0.06), rng.uniform(-0.05, 0.05))
        )
        fr = OH.crop(torch.from_numpy(bg[k].copy()).permute(2, 0, 1), win, size)
        both = torch.from_numpy(np.stack([full[k], vis[k] & full[k]]).astype(np.uint8) * 255)
        am = OH.crop(both, win, size)
        out.append(
            dict(
                frame=fr.round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0).numpy(),
                alpha=am[0].round().clamp(0, 255).to(torch.uint8).numpy(),
                target=am[1].round().clamp(0, 255).to(torch.uint8).numpy(),
                geom=OH.geometry(win, box, foot, (t.H, t.W)),
                win=OH.window_in_picture(win, (t.H, t.W)),
                meta=dict(frame=int(f), kind=kind, share=share, side=int(win[2]), height=int(box[3] - box[1])),
            )
        )
    return out


def build_samples(
    folder=None,
    caps=(60, 10, 6),
    size=OH.SIZE,
    seed=0,
    threads=10,
    limit=None,
    log=print,
    manifest=None,
    made_caps=(24, 5, 2),
):
    """Cut the training windows of every usable view and store them: frames.npy, alpha.npy,
    target.npy (uint8), geom.npy, win.npy (float32) and samples.json. First the windows
    of the stored objects (label: stored visible mask), then on the lossless views the
    generated ones (label: stored depth; made_caps=None leaves them out). Each window's
    record names the kind of object it shows ("object": the take's own, or for a
    generated window that of the silhouette stood there)."""
    folder = folder or OUT
    views = N.load_manifest(manifest)["views"]
    with open(os.path.join(folder, "survey.json")) as f:
        surveyed = json.load(f)
    of_use = [
        i for i in usable(views, surveyed) if views[i].get("split") != "buffer"
    ]  # the unused strip of the split gets no windows
    todo = [(i, choose(surveyed[i], caps)) for i in of_use]
    todo = [(i, fr) for i, fr in todo if fr][:limit]
    # generated windows wherever depth and ground tags are exact: lossless takes and the background-only places
    lossless = [i for i in of_use if views[i].get("exact_depth", views[i]["lossless"])][:limit] if made_caps else []
    total = sum(len(fr) for _, fr in todo) + len(lossless) * (sum(made_caps) if made_caps else 0)
    arr = dict(
        frames=np.lib.format.open_memmap(
            os.path.join(folder, "frames.npy"), mode="w+", dtype=np.uint8, shape=(total, size, size, 3)
        ),
        alpha=np.lib.format.open_memmap(
            os.path.join(folder, "alpha.npy"), mode="w+", dtype=np.uint8, shape=(total, size, size)
        ),
        target=np.lib.format.open_memmap(
            os.path.join(folder, "target.npy"), mode="w+", dtype=np.uint8, shape=(total, size, size)
        ),
    )
    geom, win, meta, failed, t0 = [], [], [], [], time.time()

    def job(item):
        i, frames = item
        try:
            return i, view_samples(views[i], frames, size, np.random.default_rng([seed, i]))
        except Exception as e:  # one unreadable view must not end the run
            return i, "%s: %s" % (type(e).__name__, e)

    with ThreadPoolExecutor(threads) as pool:
        for k, (i, got) in enumerate(pool.map(job, todo)):
            if isinstance(got, str):
                failed.append([views[i]["id"], got])
                continue
            for s in got:
                row = len(meta)
                arr["frames"][row], arr["alpha"][row], arr["target"][row] = s["frame"], s["alpha"], s["target"]
                geom.append(s["geom"])
                win.append(s["win"])
                meta.append(dict(s["meta"], view=i, object=surveyed[i].get("object")))
            if k % 100 == 0:
                log("  view %d of %d  (%.0f s)" % (k, len(todo), time.time() - t0))
    stored = len(meta)
    if lossless:
        # silhouettes of objects from the training part only: no object of an evaluation take is stood anywhere
        bank = silhouettes(
            arr,
            geom,
            [m if views[m["view"]].get("split", "train") == "train" else dict(m, kind="not used") for m in meta],
            views,
            surveyed,
            seed=seed,
        )

        def made_job(i):
            try:
                return i, made_view_samples(views[i], bank, size, np.random.default_rng([seed, 1, i]), made_caps)
            except Exception as e:
                return i, "%s: %s" % (type(e).__name__, e)

        with ThreadPoolExecutor(threads) as pool:
            for i, got in pool.map(made_job, lossless):
                if isinstance(got, str):
                    failed.append([views[i]["id"], "generated: " + got])
                    continue
                for s in got:
                    row = len(meta)
                    arr["frames"][row], arr["alpha"][row], arr["target"][row] = s["frame"], s["alpha"], s["target"]
                    geom.append(s["geom"])
                    win.append(s["win"])
                    meta.append(dict(s["meta"], view=i))
        log(
            "  %d generated windows on %d lossless views from %d silhouettes  (%.0f s)"
            % (len(meta) - stored, len(lossless), len(bank), time.time() - t0)
        )
    for a in arr.values():
        a.flush()
    np.save(os.path.join(folder, "geom.npy"), np.array(geom, dtype=np.float32).reshape(-1, 6))
    np.save(os.path.join(folder, "win.npy"), np.array(win, dtype=np.float32).reshape(-1, 4))
    with open(os.path.join(folder, "samples.json"), "w") as f:
        json.dump(dict(samples=meta, n=len(meta), size=size, caps=list(caps), failed=failed), f)
    for name, sel in (("stored objects", meta[:stored]), ("generated", meta[stored:])):
        kinds = {k: sum(1 for m in sel if m["kind"] == k) for k in KINDS}
        log(
            "%s: %d windows from %d views (%s)"
            % (name, len(sel), len({m["view"] for m in sel}), ", ".join("%s %d" % kv for kv in kinds.items()))
        )
    log("%d views failed, %.0f s" % (len(failed), time.time() - t0))
    return len(meta)


# ---------------------------------------------------------------- labels generated from stored depth


def ground_point(depth, ground, g, foot, reach=(24, 48)):
    """Where something stands whose foot is drawn at the foot pixel: the point of the
    ground on that pixel's ray, in camera coordinates (right, down, forward).

    The ground is the plane of the label camera g, moved up or down to the height the
    stored depth gives the ground pixels around the foot (`ground`: bool [H, W], the
    pixels tagged as ground; within reach rows and columns). The plane alone is not
    exact enough: a camera that looks along the ground turns a few centimetres of error
    in the ground's height into a metre of depth. The depth at the foot pixel alone would
    be wrong whenever something stands in front of the foot: the object is on the ground
    behind it, not on it."""
    n = g.basis()[0]
    H, W = depth.shape
    r, c = int(min(H - 1, max(0, math.floor(foot[1])))), int(min(W - 1, max(0, math.floor(foot[0]))))
    ys, xs = slice(max(0, r - reach[0]), min(H, r + reach[0])), slice(max(0, c - reach[1]), min(W, c + reach[1]))
    ray = np.array([(foot[0] - g.cx) / g.f, (foot[1] - g.cy) / g.f, 1.0])
    off = 0.0
    if int(ground[ys, xs].sum()) >= 30:
        u = (np.arange(xs.start, xs.stop) + 0.5 - g.cx) / g.f
        v = (np.arange(ys.start, ys.stop) + 0.5 - g.cy) / g.f
        down = u[None, :] * n[0] + v[:, None] * n[1] + n[2]
        off = float(np.median((depth[ys, xs] * down - g.h)[ground[ys, xs]]))
    return ray * ((g.h + off) / float(ray @ n))


def on_plane(g, foot):
    """The same from the ground plane of the label camera alone (no depth needed)."""
    n, ex, ey = g.basis()
    X, Y = g.to_ground(foot[0], foot[1])
    return g.h * n + float(X) * ex + float(Y) * ey


def pixels_tall(g, P, metres):
    """Height on screen, in pixels, of something `metres` tall standing upright at the
    point P (nan if it is not in front of the camera)."""
    Q = P - metres * g.basis()[0]
    if not (np.all(np.isfinite(P)) and P[2] > 1e-6 and Q[2] > 1e-6):
        return float("nan")
    return float(np.hypot(g.f * (P[0] / P[2] - Q[0] / Q[2]), g.f * (P[1] / P[2] - Q[1] / Q[2])))


def metres_tall(g, P, pixels):
    """The inverse of pixels_tall: how tall something is that stands at P and is `pixels`
    high on screen."""
    m = pixels / pixels_tall(g, P, 1.0)
    for _ in range(3):
        m *= pixels / pixels_tall(g, P, m)
    return float(m)


def card_visibility(depth, g, P, margin=0.05):
    """Where the background does not hide an upright flat card that stands at the point P
    and faces the camera: bool [H, W], from the stored planar depth [H, W] in metres.
    This is the generated label. It is the object's true visibility as far as the object
    is flat: within a per cent of the pixels for the stored bins and pedestrians
    checked, not for cars. P comes from ground_point()."""
    ey = g.basis()[2]
    H, W = depth.shape
    u = (np.arange(W) + 0.5 - g.cx) / g.f
    v = (np.arange(H) + 0.5 - g.cy) / g.f
    along = u[None, :] * ey[0] + v[:, None] * ey[1] + ey[2]  # how fast each pixel's ray approaches the card's plane
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(along > 1e-9, float(P @ ey) / along, np.inf)
    return depth >= z - margin


def silhouettes(arr, geom, meta, views, surveyed, count=600, seed=0):
    """Silhouettes to stand elsewhere: complete alphas of stored bins and pedestrians
    with nothing in front, each with its window geometry, its real height in metres
    (from its own view's label camera) and the kind of its object. Cars are left out:
    a flat card does not describe them."""
    rng = np.random.default_rng(seed)
    rows = [
        k
        for k, m in enumerate(meta)
        if m["kind"] == "clear" and surveyed[m["view"]].get("object") in ("prop", "walker")
    ]
    rng.shuffle(rows)
    bank = []
    for k in rows:
        v = views[meta[k]["view"]]
        g = G.GroundCamera(*v["numbers"])
        foot = (float(geom[k][3]) * v["W"], float(geom[k][4]) * v["H"])
        metres = metres_tall(g, on_plane(g, foot), math.exp(float(geom[k][5])) * v["H"])
        a = np.array(arr["alpha"][k])
        ys, xs = np.nonzero(a > 127)
        if not (0.3 < metres < 3.0) or len(ys) == 0:
            continue
        S = a.shape[0]
        bank.append(
            dict(
                alpha=a,
                geom=np.array(geom[k][:3], dtype=np.float64),
                metres=metres,
                object=surveyed[meta[k]["view"]]["object"],
                box=(xs.min() / S, ys.min() / S, (xs.max() + 1) / S, (ys.max() + 1) / S),
            )
        )
        if len(bank) >= count:
            break
    return bank


def opened(v):
    """The stored take or the background-only place a view of the manifest belongs to."""
    if v.get("source") == "place":
        from . import places

        return places.Place(v["take"])
    return T.Take(v["take"])


def made_view_samples(v, bank, size, rng, caps=(24, 5, 2), tries=400):
    """Generated windows of one lossless view: silhouettes from the bank stood at random
    spots of the ground, labelled by card_visibility. Up to caps partly hidden, clear
    and fully hidden ones."""
    import torch

    t = opened(v)
    g = G.GroundCamera(*v["numbers"])
    i0 = getattr(t, "reference", t.n // 2)  # a background-only place has depth for one frame only
    depth = t.depth("bg", v["cam"], [i0])[0].astype(np.float64)
    ground = t.ground_pixels(v["cam"], i0) & (depth < 60.0)
    bg = torch.from_numpy(t.rgb("bg", v["cam"], "rgb", [i0])[0].copy()).permute(2, 0, 1)
    H, W = depth.shape
    ys, xs = np.nonzero(ground[::4, ::4])  # feet are put where the picture shows the ground, or right next to it
    got = {k: [] for k in KINDS}
    if len(ys) == 0:
        return []
    for _ in range(tries):
        if all(len(got[k]) >= c for k, c in zip(KINDS, caps)):
            break
        j = int(rng.integers(len(ys)))
        foot = (
            min(W - 1.0, max(0.0, xs[j] * 4 + 2.0 + rng.uniform(-30.0, 30.0))),
            min(H - 1.0, ys[j] * 4 + 3.0 + rng.uniform(-10.0, 10.0)),
        )
        b = bank[int(rng.integers(len(bank)))]
        P = ground_point(depth, ground, g, foot)
        if not (np.all(np.isfinite(P)) and P[2] > 0.5):
            continue
        tall = pixels_tall(g, P, b["metres"])
        if not (40.0 <= tall <= 0.8 * H):
            continue
        fu, fv, hh = b["geom"]
        side = int(round(tall / hh))
        win = (int(round(foot[0] - fu * side)), int(round(foot[1] - fv * side)), side)
        box = (
            win[0] + b["box"][0] * side,
            win[1] + b["box"][1] * side,
            win[0] + b["box"][2] * side,
            win[1] + b["box"][3] * side,
        )
        if box[0] < 1 or box[1] < 1 or box[2] > W - 1 or box[3] > H - 1:
            continue  # the whole object must be in the picture, as in the stored takes
        vis = OH.crop(torch.from_numpy(card_visibility(depth, g, P).astype(np.uint8) * 255), win, size) / 255.0
        alpha = torch.from_numpy(b["alpha"]).float() / 255.0
        target = alpha * vis
        share = 1.0 - float(target.sum() / alpha.sum().clamp_min(1.0))
        kind = "clear" if share <= CLEAR else ("hidden" if share >= HIDDEN else "part")
        if len(got[kind]) >= caps[KINDS.index(kind)]:
            continue
        geom = np.array(
            [
                (foot[0] - win[0]) / side,
                (foot[1] - win[1]) / side,
                tall / side,
                foot[0] / W,
                foot[1] / H,
                math.log(tall / H),
            ],
            dtype=np.float32,
        )
        got[kind].append(
            dict(
                frame=OH.crop(bg, win, size).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0).numpy(),
                alpha=b["alpha"],
                target=(target * 255.0).round().clamp(0, 255).to(torch.uint8).numpy(),
                geom=geom,
                win=OH.window_in_picture(win, (H, W)),
                meta=dict(
                    frame=int(i0),
                    kind=kind,
                    share=share,
                    side=side,
                    height=int(round(tall)),
                    made=True,
                    object=b.get("object"),
                ),
            )
        )
    return [s for k in KINDS for s in got[k]]


def load_samples(folder=None, device="cpu", lazy=False):
    """The stored windows as tensors (uint8 and float32), with their records.

    device  where a batch of windows is worked on (data["to"])
    lazy    False: every window is put on `device` at once (fast; the first sets fitted
            on the GPU). True: the windows stay in their files and are read as batches
            ask for them, for a set that does not fit in memory at once."""
    import torch

    folder = folder or OUT
    with open(os.path.join(folder, "samples.json")) as f:
        info = json.load(f)
    n = info["n"]
    if lazy:
        # "c": pages are read from the file as they are touched; nothing is ever written back
        data = {
            k: torch.from_numpy(np.load(os.path.join(folder, k + ".npy"), mmap_mode="c")[:n])
            for k in ("frames", "alpha", "target")
        }
        data.update(
            {k: torch.from_numpy(np.array(np.load(os.path.join(folder, k + ".npy"))[:n])) for k in ("geom", "win")}
        )
        data["view"] = torch.tensor([m["view"] for m in info["samples"]], dtype=torch.long)
    else:
        data = {
            k: torch.from_numpy(np.array(np.load(os.path.join(folder, k + ".npy"), mmap_mode="r")[:n])).to(device)
            for k in ("frames", "alpha", "target", "geom", "win")
        }
        data["view"] = torch.tensor([m["view"] for m in info["samples"]], dtype=torch.long, device=device)
    known_path = os.path.join(folder, "known.npy")
    if os.path.isfile(known_path):
        known = torch.from_numpy(np.load(known_path, mmap_mode="c")[:n])
        data["known"] = known if lazy else known.to(device)
    data["to"] = torch.device(device)
    return data, info


def load_tokens(folder=None, device="cpu"):
    """Encoder features per view [views, cells, 768] (float16) and which views have them."""
    import torch

    folder = folder or OUT
    with open(os.path.join(folder, "tokens.json")) as f:
        info = json.load(f)
    return torch.from_numpy(np.array(np.load(os.path.join(folder, "tokens.npy"), mmap_mode="r"))).to(device), info


# ---------------------------------------------------------------- training


def batch_of(data, tokens, idx, train=False, gen=None):
    """Head inputs and labels for the samples idx (a LongTensor where the windows are
    kept), on the device the head works on (data["to"]; default: where the windows are)."""
    import torch

    to = data.get("to") or data["frames"].device
    frame = data["frames"][idx].to(to).permute(0, 3, 1, 2).float() / 255.0
    alpha = data["alpha"][idx].to(to)[:, None].float() / 255.0
    target = data["target"][idx].to(to)[:, None].float() / 255.0
    weight = (alpha > 0.5).float()
    if "known" in data:
        weight = weight * (data["known"][idx].to(to)[:, None].float() / 255.0)
    if train:  # the light of the picture must not matter
        B = frame.shape[0]
        gain = torch.exp(torch.empty(B, 1, 1, 1, device=frame.device).uniform_(-0.25, 0.25, generator=gen))
        tint = torch.exp(torch.empty(B, 3, 1, 1, device=frame.device).uniform_(-0.06, 0.06, generator=gen))
        gamma = torch.exp(torch.empty(B, 1, 1, 1, device=frame.device).uniform_(-0.2, 0.2, generator=gen))
        frame = (frame.clamp_min(1e-4) ** gamma * gain * tint).clamp(0.0, 1.0)
    return dict(
        tokens=tokens[data["view"][idx].to(tokens.device)].to(to),
        frame=frame,
        alpha=alpha,
        geom=data["geom"][idx].to(to),
        win=data["win"][idx].to(to),
        target=target,
        weight=weight,
    )


def run_head(head, b):
    return head(head.context(b["tokens"]), b["frame"], b["alpha"], b["geom"], b["win"])


def fit(
    data,
    tokens,
    train_idx,
    val_idx,
    epochs=12,
    batch=48,
    lr=1e-3,
    weight_decay=0.02,
    seed=0,
    log=None,
    head_config=None,
):
    """Train a head on the samples train_idx; the epoch that does best on val_idx is kept.
    head_config overrides the head's sizes (tests use a small one)."""
    import torch

    kept = data["frames"].device  # where the windows are kept
    device = data.get("to") or kept  # where the head works
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    order = torch.Generator(device=kept).manual_seed(seed)
    tr = torch.as_tensor(train_idx, dtype=torch.long, device=kept)
    va = torch.as_tensor(val_idx, dtype=torch.long, device=kept)
    head = OH.OccHead(**dict(dict(dim_in=tokens.shape[2], size=data["frames"].shape[1]), **(head_config or {})))
    head = head.to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    steps = max(1, epochs * math.ceil(len(tr) / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    best, history = (float("inf"), None, -1), []
    for ep in range(epochs):
        head.train()
        perm = tr[torch.randperm(len(tr), device=kept, generator=order)]
        total = 0.0
        for s in range(0, len(perm), batch):
            b = batch_of(data, tokens, perm[s : s + batch], train=True, gen=gen)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                logits = run_head(head, b)
            l = OH.loss(logits.float(), b["target"], b["weight"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(l).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += float(l.detach()) * len(b["target"])
        lv = validation_loss(head, data, tokens, va) if len(va) else total / max(1, len(tr))
        history.append((total / max(1, len(tr)), lv))
        if lv < best[0]:
            best = (lv, {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}, ep)
        if log:
            log("    epoch %2d  train %.4f  held-back places %.4f" % (ep + 1, total / max(1, len(tr)), lv))
    head.load_state_dict(best[1])
    return head.eval(), dict(
        history=history, best_epoch=best[2] + 1, train_samples=int(len(tr)), val_samples=int(len(va))
    )


def validation_loss(head, data, tokens, idx, batch=96):
    import torch

    head.eval()
    total = 0.0
    device = data.get("to") or data["frames"].device
    amp = device.type == "cuda"
    with torch.no_grad():
        for s in range(0, len(idx), batch):
            b = batch_of(data, tokens, idx[s : s + batch])
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                logits = run_head(head, b)
            total += float(OH.loss(logits.float(), b["target"], b["weight"])) * len(b["target"])
    return total / max(1, len(idx))


def score(head, data, tokens, idx, batch=96):
    """Per sample, inside the object's complete alpha: the share of pixels the head gets
    wrong, split into wrongly hidden and wrongly shown, and the overlap (IoU) of the
    predicted with the stored visible part. Returns {sample index: record}."""
    import torch

    device = data.get("to") or data["frames"].device
    idx = torch.as_tensor(idx, dtype=torch.long, device=data["frames"].device)
    out = {}
    amp = device.type == "cuda"
    with torch.no_grad():
        for s in range(0, len(idx), batch):
            b = batch_of(data, tokens, idx[s : s + batch])
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                logits = run_head(head, b)
            pred = logits.float() > 0.0
            inside = (b["alpha"] > 0.5) & (b["weight"] > 0)
            truth = b["target"] > 0.5
            area = inside.flatten(1).sum(dim=1).clamp_min(1).float()
            hid = (inside & ~pred & truth).flatten(1).sum(dim=1).float() / area
            shown = (inside & pred & ~truth).flatten(1).sum(dim=1).float() / area
            inter = (inside & pred & truth).flatten(1).sum(dim=1).float()
            union = (inside & (pred | truth)).flatten(1).sum(dim=1).float()
            gone = 1.0 - (inside & truth).flatten(1).sum(dim=1).float() / area
            for k, i in enumerate(idx[s : s + batch].tolist()):
                out[i] = dict(
                    wrongly_hidden=float(hid[k]),
                    wrongly_shown=float(shown[k]),
                    wrong=float(hid[k] + shown[k]),
                    iou=float(inter[k] / union[k]) if union[k] > 0 else 1.0,
                    hidden=float(gone[k]),
                )
    return out


def split_mode(folder=None):
    """Does the folder hold one head trained on the train part of a split (train_split)?"""
    try:
        with open(os.path.join(folder or OUT, "scores.json")) as f:
            return json.load(f).get("mode") == "split"
    except (OSError, ValueError):
        return False


def train_split(
    folder=None, epochs=12, device=None, log=print, manifest=None, head_config=None, made=True, before=None, lazy=True
):
    """One head for a manifest with a split (numbers.assign_split): trained on the windows
    of the views of "train", the epoch chosen on those of "val", and scored on every
    window of "eval_town", "eval" and "val". It is written as occ.pt and is the head in
    use, so the scores are those of the head that runs.

    made    train on the generated windows too (they are scored either way)
    before  an earlier head file, scored on the same windows, with the views it was
            trained on, to show what the larger set changed
    lazy    leave the windows on disk (a large set does not fit in memory at once)
    Writes scores.json (mode "split")."""
    import torch

    folder = folder or OUT
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    views = N.load_manifest(manifest)["views"]
    data, info = load_samples(folder, device, lazy=lazy)
    tokens, tinfo = load_tokens(folder, device)
    samples = info["samples"]
    part = lambda m: views[m["view"]].get("split") if tinfo["ok"][m["view"]] else None  # noqa: E731
    train = [k for k, m in enumerate(samples) if part(m) == "train" and (made or not m.get("made"))]
    val = [k for k, m in enumerate(samples) if part(m) == "val" and (made or not m.get("made"))]
    test = [k for k, m in enumerate(samples) if part(m) in N.TESTED]
    ids = lambda rows: sorted({views[samples[k]["view"]]["id"] for k in rows})  # noqa: E731
    log(
        "%s: %d views (%d windows) to train on, %d views (%d windows) held back for choosing the epoch, %d views (%d windows) to score"
        % (N.SPLIT_RUN, len(ids(train)), len(train), len(ids(val)), len(val), len(ids(test)), len(test))
    )
    t0 = time.time()
    head, rec = fit(data, tokens, train, val, epochs=epochs, log=log, head_config=head_config)
    OH.save(
        head,
        os.path.join(folder, "occ.pt"),
        extra=dict(best_epoch=rec["best_epoch"], views=len(ids(train)), made=made, held_out="split"),
    )
    log("  kept epoch %d of %d, %.0f s" % (rec["best_epoch"], epochs, time.time() - t0))
    out = dict(
        mode="split",
        n=info["n"],
        scores={str(k): r for k, r in score(head, data, tokens, test).items()},
        splits={
            N.SPLIT_RUN: dict(
                train=ids(train), val=ids(val), test=ids(test), history=rec["history"], best_epoch=rec["best_epoch"]
            )
        },
    )
    if before and os.path.isfile(before):
        old, _ = OH.load(before, device)
        seen = set()
        try:
            with open(os.path.join(os.path.dirname(os.path.abspath(before)), "scores.json")) as f:
                for sp in json.load(f).get("splits", {}).values():
                    if not sp.get("test"):  # the run that made the head in use
                        seen |= set(sp["train"]) | set(sp["val"])
        except (OSError, ValueError):
            pass
        out["before"] = dict(
            head=os.path.abspath(before),
            saw=sorted(seen),
            scores={str(k): r for k, r in score(old, data, tokens, test).items()},
        )
    with open(os.path.join(folder, "scores.json"), "w") as f:
        json.dump(out, f)
    lossplot.of_run(os.path.join(folder, "scores.json"), *lossplot.STEP3, log=log)  # every run draws its own loss
    return out


def train_all(
    folder=None,
    epochs=12,
    parts=6,
    only_parts=None,
    runs=("map", "places", "use"),
    device=None,
    log=print,
    manifest=None,
    head_config=None,
    made=True,
    before=None,
):
    """Heads for testing and one for use, as for step 1 (numbers.train_all): one per map
    (trained on the other map), one per part of the places (trained without it), one on
    everything. Whole places are held out, never single frames or views.

    runs        which of the three to do: "map", "places", "use"
    only_parts  run the places test on these parts only (None: all of them)
    made        train on the windows generated from stored depth too (they are scored
                either way)
    Writes the heads, and scores.json: the score of every sample by a head that never saw
    its place, and by one that never saw its map."""
    import torch

    folder = folder or OUT
    views = N.load_manifest(manifest)["views"]
    if any("split" in v for v in views):
        return train_split(
            folder,
            epochs=epochs,
            device=device,
            log=log,
            manifest=manifest,
            head_config=head_config,
            made=made,
            before=before,
        )
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    data, info = load_samples(folder, device)
    tokens, tinfo = load_tokens(folder, device)
    samples = info["samples"]
    have = sorted({m["view"] for m in samples if tinfo["ok"][m["view"]]})
    by_view = {}
    for k, m in enumerate(samples):
        by_view.setdefault(m["view"], []).append(k)
    rows = lambda vs, all_of_them=True: [
        k
        for v in sorted(vs)
        for k in by_view.get(v, [])  # noqa: E731
        if all_of_them or not samples[k].get("made")
    ]
    place = lambda i: N.place(views[i])  # noqa: E731
    # scores of runs not repeated in this call are kept, as long as they are of the same windows
    prev = {}
    if os.path.isfile(os.path.join(folder, "scores.json")):
        with open(os.path.join(folder, "scores.json")) as f:
            prev = json.load(f)
        if prev.get("n") != info["n"]:
            prev = {}
    out = dict(
        map=dict(prev.get("map", {})),
        sites=dict(prev.get("sites", {})),
        splits=dict(prev.get("splits", {})),
        n=info["n"],
    )

    def run(name, train, test, seed, file, extra):
        held_back = N.site_split([place(i) for i in train], 0.15 if test else 0.10, seed)
        val = {i for i in train if place(i) in held_back}
        log(
            "%s: %d views (%d windows) to train on, %d views held back for choosing the epoch, %d views to score"
            % (name, len(train - val), len(rows(train - val, made)), len(val), len(test))
        )
        t0 = time.time()
        head, rec = fit(
            data, tokens, rows(train - val, made), rows(val, made), epochs=epochs, log=log, head_config=head_config
        )
        OH.save(
            head,
            os.path.join(folder, file),
            extra=dict(best_epoch=rec["best_epoch"], views=len(train - val), made=made, **extra),
        )
        log("  kept epoch %d of %d, %.0f s" % (rec["best_epoch"], epochs, time.time() - t0))
        out["splits"][name] = dict(
            train=sorted(views[i]["id"] for i in train - val),
            val=sorted(views[i]["id"] for i in val),
            test=sorted(views[i]["id"] for i in test),
            history=rec["history"],
            best_epoch=rec["best_epoch"],
        )
        return score(head, data, tokens, rows(test)) if test else {}

    everything = set(have)
    maps = sorted({views[i]["map"] for i in have})
    if len(maps) > 1 and "map" in runs:
        for held in maps:
            test = {i for i in have if views[i]["map"] == held}
            for k, r in run(
                "without map %s" % held, everything - test, test, 1, "occ_without_%s.pt" % held, dict(held_out=held)
            ).items():
                out["map"][str(k)] = r
    part_of = N.place_parts([place(i) for i in have], parts, seed=3)
    for p in range(parts):
        if "places" not in runs or (only_parts is not None and p not in only_parts):
            continue
        test = {i for i in have if part_of[place(i)] == p}
        if not test or test == everything:
            continue
        for k, r in run(
            "without places, part %d" % p,
            everything - test,
            test,
            4 + p,
            "occ_places_%d.pt" % p,
            dict(held_out="places", part=p),
        ).items():
            out["sites"][str(k)] = r
    out["part_of_place"] = part_of
    if "use" in runs:
        run("everything", everything, set(), 2, "occ.pt", dict(held_out=None))
    with open(os.path.join(folder, "scores.json"), "w") as f:
        json.dump(out, f)
    lossplot.of_run(os.path.join(folder, "scores.json"), *lossplot.STEP3, log=log)  # every run draws its own loss
    return out


# ---------------------------------------------------------------- tables


def evaluate(folder=None, log=print, manifest=None):
    """How well the stored visible mask is reproduced on views the head was not trained
    on, next to doing nothing (the object always in front, as without step 3), by how
    much is hidden and by the kind of object. Then, if they have been measured
    (consistency), the tables of how steady the answer is over time."""
    folder = folder or OUT
    views = N.load_manifest(manifest)["views"]
    with open(os.path.join(folder, "samples.json")) as f:
        samples = json.load(f)["samples"]
    with open(os.path.join(folder, "scores.json")) as f:
        scores = json.load(f)
    if scores.get("mode") == "split":
        return evaluate_split(folder, views, samples, scores, log)
    result = {}
    for test, title in (
        ("sites", "Places the head never saw, on maps it knows"),
        ("map", "Views of a map the head never saw"),
    ):
        both = [(samples[int(k)], r) for k, r in scores.get(test, {}).items()]
        if not both:
            continue
        log("")
        log("%s." % title)
        log(
            "Share of the object's pixels shown or hidden wrongly, mean over the windows (median in brackets); "
            "overlap of the predicted with the true visible part."
        )
        result[test] = {}
        for made, what in (
            (False, "Stored objects, against their stored visible mask"),
            (
                True,
                "Silhouettes (of bins and pedestrians, no cars) stood at other spots of the ground, against the label "
                "made from stored depth",
            ),
        ):
            got = [g for g in both if bool(g[0].get("made")) == made]
            if not got:
                continue
            log("%s: %d windows from %d views." % (what, len(got), len({m["view"] for m, _ in got})))
            log(HEADING)
            _table(got, views, log)
            result[test]["made" if made else "stored"] = dict(windows=len(got))
    objects = {views[m["view"]]["id"]: m.get("object") for m in samples if not m.get("made")}
    for test in ("sites", "map"):
        path = os.path.join(folder, "consistency_%s.json" % test)
        if os.path.isfile(path):
            with open(path) as f:
                consistency_table(json.load(f), test, log, objects)
    return result


CLASSES = ("bin", "car", "pedestrian", "other prop")


def class_of(m, views):
    """What the tables call the object of a window: for a stored object the class of its
    take (bin, car, pedestrian; the other props are few each and form one group), for a
    generated window the kind of the silhouette stood there (bin stands for any prop)."""
    if m.get("made"):
        return dict(OBJECTS).get(m.get("object"))
    cls = views[m["view"]].get("object")
    if cls is None:
        return dict(OBJECTS).get(m.get("object"))
    return cls if cls in CLASSES else "other prop"


def evaluate_split(folder, views, samples, scores, log=print):
    """The tables for a head trained on the train part of a split (train_split): its
    scores on the windows of the two parts it never saw, stored and generated apart, by
    how much is hidden, by class of object and by town; then the same windows scored by
    an earlier head where that was stored (only views it was not trained on); then the
    consistency tables if they have been measured."""
    saw = set((scores.get("before") or {}).get("saw", []))
    result = {}
    for part, title in N.PARTS:
        both = [
            (samples[int(k)], r)
            for k, r in scores["scores"].items()
            if views[samples[int(k)]["view"]].get("split") == part
        ]
        if not both:
            continue
        log("")
        log("%s." % title)
        log(
            "Share of the object's pixels shown or hidden wrongly, mean over the windows (median in brackets); "
            "overlap of the predicted with the true visible part."
        )
        result[part] = {}
        for made, what in (
            (False, "Stored objects, against their stored visible mask"),
            (
                True,
                "Silhouettes (of props and pedestrians, no cars) stood at other spots of the ground, against the label "
                "made from stored depth",
            ),
        ):
            got = [g for g in both if bool(g[0].get("made")) == made]
            if not got:
                continue
            log("%s: %d windows from %d views." % (what, len(got), len({m["view"] for m, _ in got})))
            log(HEADING)
            _table(got, views, log, classes=True)
            result[part]["made" if made else "stored"] = dict(windows=len(got))
            if scores.get("before"):
                old = [
                    (samples[int(k)], r)
                    for k, r in scores["before"]["scores"].items()
                    if views[samples[int(k)]["view"]].get("split") == part
                    and bool(samples[int(k)].get("made")) == made
                    and views[samples[int(k)]["view"]]["id"] not in saw
                ]
                if old:
                    new = {id(m): r for m, r in got}
                    log(
                        "  The earlier head on the %d of these windows whose views it was not trained on, and the new head on the same:"
                        % len(old)
                    )
                    _table(old, views, log, brief="  earlier head, ")
                    _table([(m, new[id(m)]) for m, _ in old if id(m) in new], views, log, brief="  new head, ")
    objects = {views[m["view"]]["id"]: m.get("object") for m in samples if not m.get("made")}
    path = os.path.join(folder, "consistency_eval.json")
    if os.path.isfile(path):
        with open(path) as f:
            consistency_table(json.load(f), "eval", log, objects)
    return result


def score_with_clip(
    folder=None,
    clip=(2, 1),
    parts=("eval_town", "eval"),
    device=None,
    log=print,
    manifest=None,
    encoder="real",
    group=40,
):
    """The evaluation windows of a split scored again with the scene map a stream has
    when the encoder reads `clip` = (frames, step) up to the window's own frame (the
    loop's default is the two newest frames), instead of the whole clip the head was
    trained on. The head is the one in use; nothing is trained. Writes
    scores_clip_<frames>x<step>.json ({window: record}, as scores.json) as it goes and
    prints clip_table."""
    import torch
    from . import sliding as SL

    folder = folder or OUT
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    views = N.load_manifest(manifest)["views"]
    data, info = load_samples(folder, device, lazy=True)
    samples = info["samples"]
    with open(os.path.join(folder, "scores.json")) as f:
        base = json.load(f)["scores"]
    head, _ = OH.load(os.path.join(folder, "occ.pt"), device)
    frames, step = clip
    span = (frames - 1) * step + 1
    by_view = {}
    for k in sorted(int(k) for k in base):
        if views[samples[k]["view"]].get("split") in parts:
            by_view.setdefault(samples[k]["view"], []).append(k)
    out_path = os.path.join(folder, "scores_clip_%dx%d.json" % (frames, step))
    out, t0, got, failed = {}, time.time(), {}, []
    sizes = sorted({(int(views[v]["W"]), int(views[v]["H"])) for v in by_view})

    def clip_frames_of(v, f):
        """The frames of the window that ends at frame f (a window cannot start before the video does)."""
        end = max(int(f), span - 1)
        return [end - step * j for j in range(frames - 1, -1, -1)]

    def read(v):
        ends = sorted({samples[k]["frame"] for k in by_view[v]})
        need = sorted({n for f in ends for n in clip_frames_of(v, f)})
        try:
            pictures = T.read_frames(views[v]["video"], need, int(views[v]["W"]), int(views[v]["H"]))
            return v, ends, dict(zip(need, pictures))
        except Exception as e:
            return v, ends, "%s: %s" % (type(e).__name__, e)

    for size in sizes:
        todo = [v for v in by_view if (int(views[v]["W"]), int(views[v]["H"])) == size]
        every = frames + 1  # each clip is fed as `frames` consecutive numbers that end at a multiple of this
        process = SL.Sliding(
            size[0],
            size[1],
            lambda r: got.__setitem__(r["frame"], r["tokens"]),
            each=every,
            encoder=encoder,
            clip_frames=frames,
            step=1,
        ).start()
        try:
            process.wait_ready()
            with ThreadPoolExecutor(4) as pool:
                number = 0  # runs on through the groups: the process wants rising numbers
                for g in range(0, len(todo), group):
                    rows = {}  # (view, frame) -> the number its window ends at
                    for v, ends, pictures in pool.map(read, todo[g : g + group]):
                        if isinstance(pictures, str):
                            failed.append([views[v]["id"], pictures])
                            continue
                        for f in ends:
                            for j, n in enumerate(clip_frames_of(v, f)):
                                if not process.feed(number + 2 + j, pictures[n], wait=True):
                                    raise process.error or RuntimeError("the encoder process ended")
                            number += every
                            rows[(v, f)] = number
                    last, waited = number, time.time()
                    while rows and last not in got:
                        if process.error is not None:
                            raise process.error
                        if time.time() - waited > 600:
                            raise TimeoutError("no result from the encoder")
                        time.sleep(0.005)
                    keys = sorted(rows)
                    if keys:
                        tokens = torch.from_numpy(np.stack([got[rows[key]] for key in keys]))
                        at = {key: i for i, key in enumerate(keys)}
                        row = torch.zeros(len(samples), dtype=torch.long)
                        idx = [k for v in {key[0] for key in keys} for k in by_view[v]]
                        for k in idx:
                            row[k] = at[(samples[k]["view"], samples[k]["frame"])]
                        out.update(score(head, dict(data, view=row), tokens, idx))
                    got.clear()
                    with open(out_path, "w") as f:
                        json.dump(
                            dict(
                                clip=list(clip),
                                parts=list(parts),
                                of=sum(len(x) for x in by_view.values()),
                                failed=failed,
                                scores={str(k): r for k, r in out.items()},
                            ),
                            f,
                        )
                    log("  %d of %d views  (%.0f s)" % (min(g + group, len(todo)), len(todo), time.time() - t0))
        finally:
            process.stop()
    clip_table(folder, clip, log, manifest)
    return out


def clip_table(folder=None, clip=(2, 1), log=print, manifest=None):
    """The windows scored by score_with_clip, beside the same windows with the scene map
    of the whole clip (scores.json): pixels wrong, by part of the split, kind of label
    and how much is hidden."""
    folder = folder or OUT
    views = N.load_manifest(manifest)["views"]
    with open(os.path.join(folder, "samples.json")) as f:
        samples = json.load(f)["samples"]
    with open(os.path.join(folder, "scores.json")) as f:
        base = json.load(f)["scores"]
    with open(os.path.join(folder, "scores_clip_%dx%d.json" % tuple(clip))) as f:
        new = json.load(f)
    both = [(samples[int(k)], base[k], r) for k, r in new["scores"].items() if k in base]
    pc = lambda x: 100.0 * float(np.mean(x)) if len(x) else float("nan")  # noqa: E731
    name = "the %d newest frames" % clip[0] if clip[1] == 1 else "%d frames, one every %d" % tuple(clip)
    log("")
    log(
        "Step 3 with the scene map of %s instead of the whole clip: %d of %d evaluation windows, the head as trained."
        % (name, len(both), new["of"])
    )
    log("Share of the object's pixels shown or hidden wrongly, mean over the windows.")
    log("%-58s %6s %5s | %-10s | %-12s | %-14s" % ("windows", "n", "views", "whole clip", name[:12], "without step 3"))
    for part, title in N.PARTS:
        for made, what in ((False, "stored objects"), (True, "silhouettes at other spots")):
            for kind, called in (("part", "partly hidden"), ("clear", "nothing in front"), ("hidden", "fully hidden")):
                sel = [
                    g
                    for g in both
                    if views[g[0]["view"]].get("split") == part
                    and bool(g[0].get("made")) == made
                    and g[0]["kind"] == kind
                ]
                if sel:
                    log(
                        "%-58s %6d %5d | %7.2f %%  | %7.2f %%    | %7.2f %%"
                        % (
                            "%s, %s, %s"
                            % ("town never seen" if part == "eval_town" else "area never seen", what, called),
                            len(sel),
                            len({g[0]["view"] for g in sel}),
                            pc([g[1]["wrong"] for g in sel]),
                            pc([g[2]["wrong"] for g in sel]),
                            pc([g[1]["hidden"] for g in sel]),
                        )
                    )
    if new.get("failed"):
        log("%d views could not be read" % len(new["failed"]))


HEADING = "%-34s %6s %5s | %-22s | %-15s | %-15s | %-13s | %-22s" % (
    "windows",
    "n",
    "views",
    "wrong, with the head",
    "wrongly hidden",
    "wrongly shown",
    "overlap (IoU)",
    "wrong without step 3",
)


def _table(got, views, log, classes=False, brief=None):
    """The lines of one table: by how much is hidden, each split by the kind of object
    (a kind without windows is listed too: it is what the figures do not cover), and
    the partly hidden ones by map.

    classes  split by class of object (class_of) instead of by kind
    brief    only the three lines by how much is hidden, each named with this prefix"""

    def line(name, sel):
        if not sel:
            log("%-34s %6d %5d |" % (name, 0, 0))
            return
        col = lambda k: np.array([r[k] for _, r in sel])  # noqa: E731
        log(
            "%-34s %6d %5d | %6.2f %% (%5.2f %%)     | %6.2f %%        | %6.2f %%        | %.3f         | %6.2f %% (%5.2f %%)"
            % (
                name,
                len(sel),
                len({m["view"] for m, _ in sel}),
                100 * col("wrong").mean(),
                100 * np.median(col("wrong")),
                100 * col("wrongly_hidden").mean(),
                100 * col("wrongly_shown").mean(),
                col("iou").mean(),
                100 * col("hidden").mean(),
                100 * np.median(col("hidden")),
            )
        )

    named = any(g[0].get("object") for g in got)
    for kind, name in (("part", "partly hidden"), ("clear", "nothing in front"), ("hidden", "fully hidden")):
        sel = [g for g in got if g[0]["kind"] == kind]
        if not sel:
            continue
        line((brief or "") + name, sel)
        if brief:
            continue
        if classes:
            for called in CLASSES:
                line("  " + called, [g for g in sel if class_of(g[0], views) == called])
            continue
        for obj, called in OBJECTS if named else ():
            line("  " + called, [g for g in sel if g[0].get("object") == obj])
    if brief:
        return
    part = [g for g in got if g[0]["kind"] == "part"]
    where = lambda g: views[g[0]["view"]].get("town") or views[g[0]["view"]]["map"]  # noqa: E731
    for m in sorted({where(g) for g in part}):
        line("partly hidden, %s %s" % ("town" if classes else "map", m), [g for g in part if where(g) == m])


# ---------------------------------------------------------------- at run time

HEAD = os.path.join(OUT, "occ.pt")
SURE = (0.3, 0.7)  # the head's "visible" below the first counts as hidden, above the second as visible, a ramp between


def video_tokens(video, windows=2, encoder="real", cache=True, folder=None):
    """Encoder features of a background video, one per 16 px block: float16 [cells, 768].
    The video is the only input. Takes several seconds (the encoder runs in its own
    interpreter); the result is kept per video file under data/occlusion/video_tokens/."""
    folder = os.path.join(folder or OUT, "video_tokens")
    key = json.dumps([os.path.abspath(video), os.path.getsize(video), os.path.getmtime(video), windows, encoder])
    index = os.path.join(folder, "index.json")
    known = {}
    if cache and os.path.isfile(index):
        with open(index) as f:
            known = json.load(f)
    if key in known and os.path.isfile(os.path.join(folder, known[key])):
        return np.load(os.path.join(folder, known[key]))
    os.makedirs(folder, exist_ok=True)
    name = "tokens_%04d.npy" % len(known) if cache else "tokens_once.npy"
    N.run_isolated(
        "vj_tokens.py",
        [
            N.REPO,
            N.CKPT,
            "--video",
            video,
            "--out",
            os.path.join(folder, name),
            "--windows",
            windows,
            "--encoder",
            encoder,
        ],
        timeout=900,
    )
    out = np.load(os.path.join(folder, name))
    if cache:
        known[key] = name
        with open(index, "w") as f:
            json.dump(known, f)
    else:
        os.remove(os.path.join(folder, name))
    return out


def head_file(which, map_name, where, folder=None):
    """The head file to use on a background of the given map and place ("map/viewpoint"):
    "map" = the head that never saw that map, "places" = the head that never saw that
    place, "use" = the head trained on everything. Anything else is taken as a path."""
    folder = folder or OUT
    part = 0
    try:
        with open(os.path.join(folder, "scores.json")) as f:
            got = json.load(f)
            if got.get("mode") == "split" and which in ("map", "places", "use"):
                return os.path.join(folder, "occ.pt")  # one head; the manifest says which views it was trained on
            part = int(got["part_of_place"].get(where, 0))
    except (OSError, KeyError):
        pass
    names = dict(map="occ_without_%s.pt" % map_name, places="occ_places_%d.pt" % part, use="occ.pt")
    return os.path.join(folder, names[which]) if which in names else which


def _screen_edges(visibility, firm):
    """Keep confident interiors and reconstruct a short ramp on opposing mask edges."""
    import torch
    from torch.nn.functional import max_pool2d

    # The 192-pixel window can span hundreds of screen pixels. Normalize the
    # interpolated ramp by its local two-pixel range around the same 0.5 contour.
    field = visibility[None, None]
    width = max_pool2d(field, 3, stride=1, padding=1) + max_pool2d(-field, 3, stride=1, padding=1)
    width = width[0, 0]
    sharp = (0.5 + (visibility - 0.5) / width.clamp_min(0.12)).clamp(0, 1)
    # A flat or entirely one-sided prediction carries confidence, with no
    # opposing edge to sharpen. Fade the correction in as a boundary appears.
    low, high = torch.aminmax(firm)
    boundary = (8 * torch.minimum(0.5 - low, high - 0.5)).clamp(0, 1)
    return visibility.lerp(sharp, boundary * (16 * width).clamp(0, 1))


def screen_visibility(probability, win, hw, region=None, *, calibration=None, alpha=None, rgb=None):
    """Reconstruct the visibility on screen and optionally calibrate it against the plate."""
    if calibration is not None:
        y0, y1, x0, x1 = region
        source = OH.paste(probability, win, hw)[y0:y1, x0:x1]
        corrected = calibration.correct(source, alpha, rgb)
        firm = ((corrected - SURE[0]) / (SURE[1] - SURE[0])).clamp(0, 1)
        return _screen_edges(firm, firm)
    firm = ((probability.float() - SURE[0]) / (SURE[1] - SURE[0])).clamp(0, 1)
    visibility = OH.paste(firm, win, hw)
    if region is not None:
        y0, y1, x0, x1 = region
        visibility = visibility[y0:y1, x0:x1]
    return _screen_edges(visibility, firm)


def placed_visibility(head, scene, frame_u8, alpha, region, box, foot, calibration=None):
    """Run the occlusion crop and return its logits and visibility over the object region."""
    import torch

    y0, y1, x0, x1 = region
    hw = frame_u8.shape[:2]
    win = OH.window(box, foot)
    whole = torch.zeros(hw, dtype=torch.float32, device=alpha.device)
    whole[y0:y1, x0:x1] = alpha
    device = scene.device
    matte = OH.crop(whole, win, head.size)[None, None].to(device)
    rgb = None
    if not getattr(head, "feature_only", False):
        rgb = (OH.crop(frame_u8.permute(2, 0, 1), win, head.size)[None] / 255.0).to(device)
    geom = torch.from_numpy(OH.geometry(win, box, foot, hw))[None].to(device)
    where = torch.from_numpy(OH.window_in_picture(win, hw))[None].to(device)
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        logits = head(scene, rgb, matte, geom, where)
    probability = logits[0, 0].float().sigmoid()
    if calibration is None:
        visibility = screen_visibility(probability, win, hw, region)
    else:
        with torch.no_grad():
            visibility = screen_visibility(
                probability,
                win,
                hw,
                region,
                calibration=calibration,
                alpha=alpha.to(device),
                rgb=frame_u8[y0:y1, x0:x1].to(device),
            )
    out = visibility.to(device=alpha.device, dtype=alpha.dtype)
    return logits, out


class Occluder:
    """Step 3 at run time for one background video. Calling it with the current
    background frame and the placed object's alpha returns how visible the object is,
    pixel by pixel. Its inputs are the background video and that alpha, nothing else.

    The scene map is made from the encoder's features of the background: of a video
    file (video), or handed in (tokens). On a stream the features of the newest window
    are handed in again and again (update): the scene map then follows the stream."""

    def __init__(self, video=None, head=None, device="cpu", encoder="real", tokens=None):
        import torch

        self.device = torch.device(device)
        head = head or HEAD
        if not os.path.isfile(head):
            raise FileNotFoundError("no trained occlusion head at %s; run python -m compositor.occlusion train" % head)
        self.head, self.extra = OH.load(head, self.device)
        self.update(video_tokens(video, encoder=encoder, cache=encoder == "real") if tokens is None else tokens)
        self.keep_shares = True  # a loop that never reads them switches this off
        self._shares = []  # per call: the share of the object's alpha it hid (kept on the device)

    def update(self, tokens):
        """Newer encoder features of the background, float [cells, 768] (a later window
        of a stream): the scene map is made anew. Calls that are under way keep the map
        they started with; the next one uses this."""
        import torch

        with torch.no_grad():
            self.scene = self.head.context(torch.as_tensor(np.asarray(tokens, dtype=np.float32))[None].to(self.device))

    def hidden_shares(self):
        """Per call so far: the share of the object's alpha that was hidden."""
        return [float(x) for x in self._shares]

    def __call__(self, frame_u8, alpha, region, box=None, foot=None):
        """frame_u8  uint8 [H, W, 3], the current background frame at the output size
        alpha     float [rh, rw], the placed object's complete alpha on the region
        region    (y0, y1, x0, x1) of the output frame
        box, foot the placed object's box (x0, y0, x1, y1) and foot (u, v) in output
                  pixels, when the caller knows them from step 1; otherwise they are
                  read off the alpha, which costs a round trip to the device
        Returns float [rh, rw], 1 where the object is visible."""
        import torch

        y0, y1, x0, x1 = region
        if box is None or foot is None:
            solid = alpha > 0.5
            if not bool(solid.any()):
                return torch.ones_like(alpha)
            rows = torch.nonzero(solid.any(dim=1)).flatten()
            per_col = solid.sum(dim=0).to(torch.float32)
            cols = torch.nonzero(per_col).flatten()
            box = (x0 + int(cols[0]), y0 + int(rows[0]), x0 + int(cols[-1]) + 1, y0 + int(rows[-1]) + 1)
            idx = torch.arange(solid.shape[1], device=alpha.device, dtype=torch.float32)
            foot = (x0 + float((per_col * idx).sum() / per_col.sum()) + 0.5, float(box[3]))
        _, out = placed_visibility(self.head, self.scene, frame_u8, alpha, region, box, foot)
        if self.keep_shares:
            self._shares.append(1.0 - (alpha * out).sum() / alpha.sum().clamp_min(1e-6))
        return out


def replay(take, cam="cam1", head="places", step=10, device=None, folder=None, log=print):
    """Step 3 on a stored take through the run-time path: for every step-th frame the
    take's own complete mask is handed to the Occluder with the background frame, and
    what comes back is held against the stored visible mask at full resolution. Returns
    per frame the hidden share and the share of the object's pixels shown or hidden
    wrongly, with the head and without step 3."""
    import torch

    folder = folder or OUT
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    t = T.Take(take)
    where = "%s/%s" % (t.spec["map"], t.spec.get("viewpoint_id"))
    file = head_file(head, t.spec["map"], where, folder)
    occ = Occluder(t.path("bg", cam, "rgb"), head=file, device=device)
    idx = list(range(0, t.n, step))
    full = t.mask("fg", cam, "mask_full", idx)
    vis = t.mask("comp", cam, "mask_visible", idx)
    bg = t.rgb("bg", cam, "rgb", idx)
    rows = []
    for k, i in enumerate(idx):
        if int(full[k].sum()) < PRESENT_PX:
            continue
        ys, xs = np.nonzero(full[k])
        region = (int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1)
        alpha = torch.from_numpy(full[k][region[0] : region[1], region[2] : region[3]].astype(np.float32)).to(device)
        got = occ(torch.from_numpy(bg[k].copy()).to(device), alpha, region).cpu().numpy() > 0.5
        inside = full[k][region[0] : region[1], region[2] : region[3]]
        truth = (vis[k] & full[k])[region[0] : region[1], region[2] : region[3]]
        area = float(inside.sum())
        rows.append(
            dict(
                frame=i,
                hidden=1.0 - truth.sum() / area,
                wrong=float(((got != truth) & inside).sum()) / area,
                wrongly_hidden=float((~got & truth & inside).sum()) / area,
                wrongly_shown=float((got & ~truth & inside).sum()) / area,
            )
        )
    part = [r for r in rows if CLEAR < r["hidden"] < HIDDEN]
    clear = [r for r in rows if r["hidden"] <= CLEAR]
    log("%s %s with %s: %d frames" % (t.id, cam, os.path.basename(file), len(rows)))
    for name, sel in (("partly hidden", part), ("nothing in front", clear)):
        if sel:
            log(
                "  %-17s %3d frames | wrong with the head %5.2f %% (hidden wrongly %5.2f %%, shown wrongly %5.2f %%) | wrong without step 3 %5.2f %%"
                % (
                    name,
                    len(sel),
                    100 * np.mean([r["wrong"] for r in sel]),
                    100 * np.mean([r["wrongly_hidden"] for r in sel]),
                    100 * np.mean([r["wrongly_shown"] for r in sel]),
                    100 * np.mean([r["hidden"] for r in sel]),
                )
            )
    return rows


# ---------------------------------------------------------------- consistency over time


def stretch(o, length=60):
    """Where to look at a surveyed view frame by frame: the first frame of the run of
    `length` consecutive frames in which the hidden share changes most, among the runs
    where the object is present and clear of the border throughout. None if there is no
    such run."""
    share = hidden_share(o)
    step = o["step"]
    n = max(2, length // step + 1)
    best = None
    for a in range(0, len(share) - n + 1):
        w = share[a : a + n]
        if np.isnan(w).any():
            continue
        change = float(np.abs(np.diff(w)).sum())
        if best is None or change > best[0]:
            best = (change, a * step)
    return None if best is None else best[1]


def flips(a, b, inside):
    """Share of the pixels `inside` (bool [n, S, S]) at which two boolean stacks differ,
    per frame."""
    return ((a ^ b) & inside).reshape(len(a), -1).sum(axis=1) / np.maximum(1, inside.reshape(len(a), -1).sum(axis=1))


def consistency_view(v, start, length, head, scene, device, size=None):
    """Step 3 frame by frame on one stored view, as at run time (window from the
    object's complete mask, no jitter), over `length` consecutive frames from `start`.
    scene: the scene map [1, ...], or one per frame of the run [length, ...] (the map in
    use at that frame, where it changes as on a stream).

    moving  the object as it moves in the take: per pair of consecutive frames, in
            window coordinates (which follow the object), how much of the object changes
            between visible and hidden in the head's answer, how much in the stored
            masks, and how much the head changes where the stored masks do not
    still   the object held where it is in the middle frame while the background video
            plays on: any change in the head's answer is flicker
    Returns the per-pair figures, or None if the object is not there throughout."""
    import torch

    t = T.Take(v["take"])
    idx = list(range(start, min(t.n, start + length)))
    bg = t.rgb("bg", v["cam"], "rgb", idx)
    full = t.mask("fg", v["cam"], "mask_full", idx)
    vis = t.mask("comp", v["cam"], "mask_visible", idx) & full
    size = size or head.size
    wins, boxes = [], []
    for k in range(len(idx)):
        p = OH.placement(full[k])
        if p is None or int(full[k].sum()) < PRESENT_PX:
            return None
        wins.append(OH.window(*p))
        boxes.append(p)

    def run(frames, k_of):
        """Head on frames (list of indices into bg) with the placement of frame k_of(i)."""
        fr, al, ge, wi = [], [], [], []
        for i in frames:
            k = k_of(i)
            fr.append(OH.crop(torch.from_numpy(bg[i].copy()).permute(2, 0, 1), wins[k], size) / 255.0)
            al.append(OH.crop(torch.from_numpy(full[k].astype(np.uint8) * 255), wins[k], size) / 255.0)
            ge.append(OH.geometry(wins[k], boxes[k][0], boxes[k][1], (t.H, t.W)))
            wi.append(OH.window_in_picture(wins[k], (t.H, t.W)))
        fr, al = torch.stack(fr), torch.stack(al)[:, None]
        ge, wi = torch.from_numpy(np.stack(ge)), torch.from_numpy(np.stack(wi))
        got = []
        for b in range(0, len(frames), 12):  # a few at a time: the GPU may be shared
            part = [x[b : b + 12].to(device) for x in (fr, al, ge, wi)]
            maps = (
                scene.expand(len(part[0]), -1, -1, -1)
                if scene.shape[0] == 1
                else scene[list(frames[b : b + 12])].to(device)
            )
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                got.append((head(maps, *part).float() > 0.0)[:, 0].cpu())
        return torch.cat(got).numpy(), (al[:, 0] > 0.5).numpy()

    every = list(range(len(idx)))
    pred, inside = run(every, lambda i: i)
    truth = np.stack(
        [
            (OH.crop(torch.from_numpy((vis[k]).astype(np.uint8) * 255), wins[k], size) / 255.0 > 0.5).numpy()
            for k in every
        ]
    )
    both = inside[1:] & inside[:-1]
    wrong = ((pred != truth) & inside).reshape(len(every), -1).sum(axis=1) / np.maximum(
        1, inside.reshape(len(every), -1).sum(axis=1)
    )
    hidden = 1.0 - (truth & inside).reshape(len(every), -1).sum(axis=1) / np.maximum(
        1, inside.reshape(len(every), -1).sum(axis=1)
    )
    head_flips, true_flips = pred[1:] ^ pred[:-1], truth[1:] ^ truth[:-1]
    mid = len(every) // 2
    held, held_in = run(every, lambda i: mid)
    still = flips(held[1:], held[:-1], held_in[1:])
    held_share = 1.0 - (held & held_in).reshape(len(every), -1).sum(axis=1) / np.maximum(
        1, held_in.reshape(len(every), -1).sum(axis=1)
    )
    return dict(
        start=int(start),
        frames=len(every),
        hidden=hidden.tolist(),
        wrong=wrong.tolist(),
        head_flips=flips(pred[1:], pred[:-1], both).tolist(),
        true_flips=flips(truth[1:], truth[:-1], both).tolist(),
        spurious=flips(head_flips, head_flips & true_flips, both).tolist(),
        still_flips=still.tolist(),
        still_range=float(held_share.max() - held_share.min()),
        still_hidden=float(held_share[mid]),
    )


def consistency(folder=None, test="sites", length=60, threads=8, limit=None, device=None, log=print, manifest=None):
    """How steady the head's answer is over time on views it was not trained on
    (test="sites": a head that never saw the place; "map": one that never saw the map).
    Per usable view one run of `length` consecutive frames, chosen where the occlusion
    changes most. Writes consistency_<test>.json and prints a table."""
    import torch

    folder = folder or OUT
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    views = N.load_manifest(manifest)["views"]
    with open(os.path.join(folder, "survey.json")) as f:
        surveyed = json.load(f)
    tokens, tinfo = load_tokens(folder, "cpu")
    todo = [
        (i, stretch(surveyed[i], length))
        for i in usable(views, surveyed)
        if tinfo["ok"][i] and (test != "eval" or views[i].get("split") == "eval") and surveyed[i].get("full")
    ]
    todo = [(i, a) for i, a in todo if a is not None][:limit]
    by_head = {}
    for i, a in todo:
        by_head.setdefault(
            head_file("places" if test == "sites" else "map", views[i]["map"], N.place(views[i]), folder), []
        ).append((i, a))
    out, failed, t0 = {}, [], time.time()
    for file, items in sorted(by_head.items()):
        if not os.path.isfile(file):
            log("  no head %s: %d views left out" % (os.path.basename(file), len(items)))
            continue
        head, _ = OH.load(file, device)

        def job(item):
            i, a = item
            try:
                with torch.no_grad():
                    scene = head.context(tokens[i][None].to(device).float())
                return i, consistency_view(views[i], a, length, head, scene, device)
            except Exception as e:  # one unreadable view must not end the run
                return i, "%s: %s" % (type(e).__name__, e)

        with ThreadPoolExecutor(threads) as pool:
            for i, got in pool.map(job, items):
                if isinstance(got, dict):
                    out[views[i]["id"]] = got
                elif got is not None:
                    failed.append([views[i]["id"], got])
        log("  %s: %d views  (%.0f s)" % (os.path.basename(file), len(items), time.time() - t0))
    for vid, why in failed[:5]:
        log("  failed %s: %s" % (vid, why[:200]))
    if failed:
        log("  %d views failed" % len(failed))
    with open(os.path.join(folder, "consistency_%s.json" % test), "w") as f:
        json.dump(out, f)
    consistency_table(out, test, log, {o["id"]: o.get("object") for o in surveyed})
    return out


SLIDING = (("clip", "of the whole clip (the evaluation tables)"), ("once", "read once, off the first four seconds"))


def map_in_use(frame, every):
    """On a stream a pass of the encoder that takes `every` frames starts at every
    such frame with the window that ends there; its scene map is in use from `every`
    frames later until the next one comes. The end of the window whose map is in use
    at `frame`."""
    return every * (frame // every) - every


def consistency_sliding(
    folder=None,
    length=60,
    passes=(4, 8),
    limit=None,
    device=None,
    log=print,
    manifest=None,
    encoder="real",
    clip_frames=None,
    step=None,
    only=None,
    once=True,
    name="consistency_sliding",
):
    """The consistency run on the evaluation views with the scene map a stream has.

    On a stream the encoder reads the newest four seconds again and again and each
    result replaces the scene map (stream.py, sliding.py). Here that is replayed on
    stored takes, for passes that take `passes` frames each (map_in_use), and held
    against the map read once off the first four seconds (what the stream loop did
    before) and the map of the whole clip (what the evaluation tables use). Only views
    whose run has four seconds of video and two passes before it. Writes
    consistency_sliding.json and prints a table.

    clip_frames, step  another window for the encoder than the one the head was trained
                       with (16 frames at every 8th): an ablation
    only               the view ids to run on; once=False leaves the map read once out;
                       name: the file written (in folder)"""
    import torch
    from . import sliding as SL

    folder = folder or OUT
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    views = N.load_manifest(manifest)["views"]
    with open(os.path.join(folder, "survey.json")) as f:
        surveyed = json.load(f)
    with open(os.path.join(folder, "tokens.json")) as f:
        tinfo = json.load(f)
    stored = np.load(os.path.join(folder, "tokens.npy"), mmap_mode="r")
    clip_frames, step = clip_frames or SL.CLIP_FRAMES, step or SL.STEP
    span, each, lead = (clip_frames - 1) * step + 1, int(np.gcd.reduce(passes)), 2 * max(passes)
    need = (SL.CLIP_FRAMES - 1) * SL.STEP + lead  # the same views whatever the window
    todo = [
        (i, stretch(surveyed[i], length))
        for i in usable(views, surveyed)
        if tinfo["ok"][i] and views[i].get("split") == "eval" and surveyed[i].get("full")
    ]
    todo = [
        (i, a)
        for i, a in todo
        if a is not None and a >= max(need, span - 1 + lead) and (only is None or views[i]["id"] in only)
    ][:limit]
    if not todo:
        log("no view to measure")
        return {}
    file = head_file("places", views[todo[0][0]]["map"], N.place(views[todo[0][0]]), folder)
    head, _ = OH.load(file, device)
    got, took = {}, []
    size = (int(views[todo[0][0]]["W"]), int(views[todo[0][0]]["H"]))

    def keep(r):
        got[r["frame"]] = r["tokens"]
        took.append(r["pass_ms"])

    process = SL.Sliding(size[0], size[1], keep, each=each, encoder=encoder, clip_frames=clip_frames, step=step).start()
    out, failed, t0 = {}, [], time.time()

    def windows(t, cam, indices, last):
        """Feed these frames of the background as one clip; the features of its windows, by the frame they end at."""
        got.clear()
        frames = t.rgb("bg", cam, "rgb", indices)
        for n, frame in zip(indices, frames):
            if not process.feed(n, frame, wait=True):
                raise process.error or RuntimeError("the encoder process ended")
        process.forget()
        waited = time.time()
        while last not in got:
            if process.error is not None:
                raise process.error
            if time.time() - waited > 300:
                raise TimeoutError("no result for the window that ends at frame %d" % last)
            time.sleep(0.005)
        return dict(got)

    def scene_of(tokens):
        with torch.no_grad():
            return head.context(torch.as_tensor(np.asarray(tokens, dtype=np.float32))[None].to(device))

    def write():
        with open(os.path.join(folder, name + ".json"), "w") as f:
            json.dump(
                dict(
                    passes=list(passes),
                    length=length,
                    of=len(todo),
                    clip_frames=clip_frames,
                    step=step,
                    pass_ms=float(np.median(took)) if took else None,
                    views=out,
                ),
                f,
            )

    try:
        process.wait_ready()
        for k, (i, a) in enumerate(todo):
            v = views[i]
            try:
                if (int(v["W"]), int(v["H"])) != size:
                    raise ValueError("another picture size")
                t = T.Take(v["take"])
                run = list(range(a, min(t.n, a + length)))
                ends = {p: [map_in_use(f, p) for f in run] for p in passes}
                scenes = dict(clip=scene_of(stored[i]))
                if once:
                    scenes["once"] = scene_of(windows(t, v["cam"], list(range(span)), span - 1)[span - 1])
                later = windows(
                    t, v["cam"], list(range(a - lead - (span - 1), run[-1] + 1)), max(max(e) for e in ends.values())
                )
                maps = {e: scene_of(later[e]).cpu() for e in sorted(set(e for es in ends.values() for e in es))}
                for p in passes:
                    scenes["every%d" % p] = torch.cat([maps[e] for e in ends[p]])
                res = {name: consistency_view(v, a, length, head, scene, device) for name, scene in scenes.items()}
                if all(r is not None for r in res.values()):
                    out[v["id"]] = res
            except Exception as e:  # one unreadable view must not end the run
                failed.append([v["id"], "%s: %s" % (type(e).__name__, e)])
                if process.error is not None:
                    raise
            if (k + 1) % 20 == 0:
                log("  %d of %d views  (%.0f s)" % (k + 1, len(todo), time.time() - t0))
                write()  # a run that is stopped keeps what it has
    finally:
        process.stop()
    for vid, why in failed[:5]:
        log("  failed %s: %s" % (vid, why[:200]))
    if failed:
        log("  %d views failed" % len(failed))
    write()
    if once:
        consistency_sliding_table(out, passes, log)
    return out


def consistency_sliding_table(out, passes=(4, 8), log=print):
    """The table of consistency_sliding (out: {view id: {scene map: figures of consistency_view}})."""
    if not out:
        return
    names = list(SLIDING) + [("every%d" % p, "sliding, a new one every %d frames" % p) for p in passes]
    pc = lambda x: 100.0 * float(np.mean(x)) if len(x) else float("nan")  # noqa: E731
    any_run = next(iter(out.values()))["clip"]
    log("")
    log(
        "Consistency over time with the scene map a stream has, on areas the head never saw, in towns it knows: %d views, %d consecutive "
        "frames each, each run with four seconds of video before it." % (len(out), any_run["frames"])
    )
    log(
        "Share of the object's pixels that change between visible and hidden from one frame to the next (mean over frame pairs), and the "
        "share shown or hidden wrongly."
    )
    groups = (
        ("nothing in front throughout", [vid for vid, r in out.items() if max(r["clip"]["hidden"]) <= CLEAR]),
        ("partly hidden at some point", [vid for vid, r in out.items() if max(r["clip"]["hidden"]) > CLEAR]),
    )
    for title, ids in groups:
        if not ids:
            continue
        log("%s, %d views" % (title, len(ids)))
        log(
            "  %-42s | %-13s | %-24s | %-15s | %-12s"
            % ("scene map", "head, moving", "head where stored do not", "head, held still", "pixels wrong")
        )
        for key, name in names:
            sel = [out[vid][key] for vid in ids]
            log(
                "  %-42s | %8.3f %%    | %8.3f %%               | %8.3f %%      | %7.2f %%"
                % (
                    name,
                    pc([x for r in sel for x in r["head_flips"]]),
                    pc([x for r in sel for x in r["spurious"]]),
                    pc([x for r in sel for x in r["still_flips"]]),
                    pc([x for r in sel for x in r["wrong"]]),
                )
            )
        sel = [out[vid]["clip"] for vid in ids]
        log(
            "  %-42s | %8.3f %%    |                          |                 | %7.2f %% without step 3"
            % (
                "(the stored masks themselves)",
                pc([x for r in sel for x in r["true_flips"]]),
                pc([x for r in sel for x in r["hidden"]]),
            )
        )


def consistency_table(out, test="sites", log=print, objects=None):
    """The table of a consistency run (out: {view id: figures of consistency_view}).
    objects  {view id: kind of its object}: the lines are then split by it too"""
    title = dict(
        sites="places the head never saw",
        map="a map the head never saw",
        eval="areas the head never saw, in towns it knows",
    ).get(test, test)
    runs = [dict(r, object=(objects or {}).get(vid)) for vid, r in out.items()]
    if not runs:
        return
    pc = lambda x: 100.0 * float(np.mean(x)) if len(x) else float("nan")  # noqa: E731
    log("")
    log(
        "Consistency over time on %s: %d views, %d consecutive frames each."
        % (title, len(runs), int(np.median([r["frames"] for r in runs])))
    )
    log(
        "Share of the object's pixels that change between visible and hidden from one frame to the next (mean over frame pairs)."
    )
    log(
        "%-44s %5s | %-16s | %-16s | %-26s | %-18s"
        % ("runs", "views", "head, moving", "stored masks", "head where stored do not", "head, held still")
    )

    def line(name, sel):
        if not sel:
            log("%-44s %5d |" % (name, 0))
            return
        log(
            "%-44s %5d | %7.3f %%        | %7.3f %%        | %7.3f %%                  | %7.3f %%"
            % (
                name,
                len(sel),
                pc([x for r in sel for x in r["head_flips"]]),
                pc([x for r in sel for x in r["true_flips"]]),
                pc([x for r in sel for x in r["spurious"]]),
                pc([x for r in sel for x in r["still_flips"]]),
            )
        )

    groups = (
        ("nothing in front throughout", [r for r in runs if max(r["hidden"]) <= CLEAR]),
        ("partly hidden at some point", [r for r in runs if max(r["hidden"]) > CLEAR]),
    )
    for name, sel in groups:
        if sel:
            line(name, sel)
            for obj, called in OBJECTS if any(r["object"] for r in runs) else ():
                line("  " + called, [r for r in sel if r["object"] == obj])
    log(
        "Held still for the whole run, the hidden share of the object moves by %.2f %% of the object at the median view, %.2f %% at the "
        "90th percentile."
        % (100 * np.median([r["still_range"] for r in runs]), 100 * np.percentile([r["still_range"] for r in runs], 90))
    )
    log(
        "Wrong pixels over these runs: %.2f %% with the head, %.2f %% without step 3."
        % (pc([x for r in runs for x in r["wrong"]]), pc([x for r in runs for x in r["hidden"]]))
    )


def compare(
    bg,
    obj,
    out,
    keys=None,
    path=None,
    cam="cam1",
    head="places",
    start=None,
    speed=1.5,
    device=None,
    folder=None,
    log=print,
):
    """The same scripted run twice: without step 3 (the object always in front) and with
    the head's occlusion mask. Writes <out>_without.mp4, <out>_with.mp4, their trail
    images (.png) and <out>_both.mp4 (without left, with right). Returns, frame by
    frame, the share of the object the head hid. The four numbers of step 1 are those of
    the step 1 head chosen the same way (head="places": the one that never saw the
    background's place), the same in both runs."""
    import torch
    from . import render as R

    folder = folder or OUT
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    t = T.Take(bg)
    where = "%s/%s" % (t.spec["map"], t.spec.get("viewpoint_id"))
    file = head_file(head, t.spec["map"], where, folder)
    which = head if head in ("places", "map", "use") else "use"
    g = N.head_numbers(t.path("bg", cam, "rgb"), head=N.head_file(which, t.spec["map"], N.OUT, where))
    quiet = lambda *a: None  # noqa: E731
    a = R.render(
        bg,
        obj,
        out + "_without.mp4",
        keys,
        cam=cam,
        start=start,
        speed=speed,
        device=device,
        path=path,
        trail=out + "_without.png",
        numbers=g,
        occlusion="off",
        log=quiet,
    )
    b = R.render(
        bg,
        obj,
        out + "_with.mp4",
        keys,
        cam=cam,
        start=a["start"],
        size=a["start_scale"],
        speed=speed,
        device=device,
        path=path,
        trail=out + "_with.png",
        numbers=g,
        occlusion=file,
        log=quiet,
    )

    def text(words):
        if not os.path.isfile(N.FONT):
            return "null"
        return (
            "drawtext=fontfile=%s:text='%s':x=24:y=24:fontsize=30:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=8"
            % (N.FONT, words)
        )

    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-y",
            "-i",
            out + "_without.mp4",
            "-i",
            out + "_with.mp4",
            "-filter_complex",
            "[0:v]%s[a];[1:v]%s[b];[a][b]hstack=inputs=2" % (text("without step 3"), text("with the occlusion head")),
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
    hid = np.array(b.get("hidden") or [0.0])
    res = dict(
        view="%s/%s" % (t.id, cam),
        head=os.path.basename(file),
        frames=int(b["frames"]),
        hidden=hid.tolist(),
        hidden_frames=int((hid > CLEAR).sum()),
        hidden_most=float(hid.max()),
        ms_without=a["frame_ms"][0],
        ms_with=b["frame_ms"][0],
        occlusion_ms=b["stages"]["occlusion"],
        files=[out + "_both.mp4", out + "_without.png", out + "_with.png"],
    )
    log(
        "%s with %s: %d frames; the head hid more than %.0f %% of the object in %d of them, at most %.0f %%"
        % (res["view"], res["head"], res["frames"], 100 * CLEAR, res["hidden_frames"], 100 * res["hidden_most"])
    )
    log(
        "  step 3 takes %.2f ms per frame (median; 95th percentile %.2f); whole frame %.2f ms without it, %.2f ms with it"
        % (res["occlusion_ms"][0], res["occlusion_ms"][1], res["ms_without"], res["ms_with"])
    )
    return res


# ---------------------------------------------------------------- command line


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "command", choices=("survey", "extract", "samples", "train", "eval", "replay", "compare", "consistency")
    )
    ap.add_argument("--out", default=OUT)
    ap.add_argument(
        "--manifest", default=None, help="the views and their split (default: the manifest of the step 1 head)"
    )
    ap.add_argument("--threads", type=int, default=10, help="survey, samples: readers at a time")
    ap.add_argument("--limit", type=int, default=None, help="samples: only the first N views with frames (for a trial)")
    ap.add_argument(
        "--caps",
        default="60,10,6",
        help="samples: most windows per view of a stored object that is partly hidden, "
        "has nothing in front, is fully hidden",
    )
    ap.add_argument(
        "--made-caps", default="24,5,2", help="samples: the same for the windows generated from stored depth"
    )
    ap.add_argument(
        "--encoder", default="real", choices=("real", "stub"), help="extract: stub = no encoder, plumbing test only"
    )
    ap.add_argument("--epochs", type=int, default=12, help="train")
    ap.add_argument("--parts", type=int, default=6, help="train: the places are dealt into this many parts")
    ap.add_argument(
        "--only-parts", default=None, help="train: run the places test on these parts only, for example 0 or 0,3"
    )
    ap.add_argument(
        "--runs",
        default="map,places,use",
        help="train: which heads to train: map (one per map, trained on the other), "
        "places (one per part of the places), use (on everything)",
    )
    ap.add_argument(
        "--made",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="train: also learn from the windows generated from stored depth (default: yes)",
    )
    ap.add_argument("--device", default=None)
    ap.add_argument(
        "--before",
        default=None,
        help="train (with a split): an earlier head file, scored on the same windows for comparison",
    )
    ap.add_argument("--take", default=None, help="replay: the stored take")
    ap.add_argument("--cam", default="cam1", help="replay, compare")
    ap.add_argument(
        "--head",
        default="places",
        help="replay, compare: places = the head that never saw the place (default), "
        "map = the head that never saw the map, use = the head trained on everything, "
        "or a head file",
    )
    ap.add_argument(
        "--clip",
        default=None,
        help="eval: FRAMESxSTEP, score the evaluation windows again with the scene map a stream has "
        "when the encoder reads that much up to the window's own frame (for example 2x1)",
    )
    ap.add_argument(
        "--sliding",
        action="store_true",
        help="consistency: with the scene map a stream has (read anew every few frames), against the map read once",
    )
    ap.add_argument("--bg", help="compare: take whose background clip is used")
    ap.add_argument("--obj", help="compare: take whose object clip is inserted")
    ap.add_argument("--keys", default=None, help='compare: key script, for example "idle:0.5,w:3,d:2"')
    ap.add_argument("--path", default=None, help='compare: smooth ground path, for example "circle:r=2,T=10"')
    ap.add_argument("--start", default=None, help="compare: u,v start pixel of the foot")
    ap.add_argument(
        "--name", default=None, help="compare: output file stem (default: under data/compositor_demo/occlusion/)"
    )
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    if a.command == "eval" and a.clip:
        score_with_clip(
            a.out, clip=tuple(int(x) for x in a.clip.lower().split("x")), device=a.device, manifest=a.manifest
        )
    elif a.command == "replay":
        if not a.take:
            ap.error("replay needs --take")
        replay(a.take, a.cam, a.head, device=a.device, folder=a.out)
    elif a.command == "consistency":
        if a.sliding:
            consistency_sliding(a.out, limit=a.limit, device=a.device, manifest=a.manifest)
        else:
            for test in ("eval",) if split_mode(a.out) else ("sites", "map"):
                consistency(a.out, test=test, limit=a.limit, device=a.device, manifest=a.manifest)
    elif a.command == "compare":
        if not a.bg or not a.obj or (a.keys is None) == (a.path is None):
            ap.error("compare needs --bg, --obj and either --keys or --path")
        stem = a.name or os.path.join(T.DATA, "compositor_demo", "occlusion", "%s_%s_%s" % (a.bg, a.cam, a.obj))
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
    elif a.command == "survey":
        survey(a.out, manifest=a.manifest, threads=a.threads)
    elif a.command == "extract":
        N.run_isolated(
            "vj_tokens.py",
            [
                N.REPO,
                N.CKPT,
                "--manifest",
                a.manifest or os.path.join(N.OUT, "manifest.json"),
                "--out",
                a.out,
                "--encoder",
                a.encoder,
            ],
            echo=True,
        )
    elif a.command == "samples":
        numbers = lambda text: tuple(int(x) for x in text.split(","))  # noqa: E731
        build_samples(
            a.out,
            limit=a.limit,
            manifest=a.manifest,
            threads=a.threads,
            caps=numbers(a.caps),
            made_caps=numbers(a.made_caps),
        )
    elif a.command == "train":
        only = None if a.only_parts is None else {int(x) for x in a.only_parts.split(",")}
        train_all(
            a.out,
            epochs=a.epochs,
            parts=a.parts,
            only_parts=only,
            runs=tuple(a.runs.split(",")),
            device=a.device,
            made=a.made,
            manifest=a.manifest,
            before=a.before,
        )
        evaluate(a.out, manifest=a.manifest)
    else:
        evaluate(a.out, manifest=a.manifest)


if __name__ == "__main__":
    with terminal_kept():
        main()
