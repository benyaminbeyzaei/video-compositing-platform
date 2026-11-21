# The depth bake-off of plan 021: depth candidates on the test stills in data/clips/depth-test-v1/, scored against the
# exact depth. Only for our rendered scenes (prep/README.md, Depth for occlusion).
# Run: prep/.venv/bin/python prep/score_depth.py --run <model>     one model on every still, raw output cached in
#                                                                   data/prepared/p021-depth-test/<scene>/<model>.npz
#      prep/.venv/bin/python prep/score_depth.py --table models|align|layer|edge|band|final|rows [--models a,b,c]
#                                       the tables of prep/README.md (--models: the best models, best first)
# stage_scores(method) returns the depth and ground-row numbers per scene (tools/evaluate.py).
import argparse, json, os, resource, sys, time

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, distance_transform_edt, label, median, uniform_filter

from gbuffer.from_depth import normals
from metric_depth import GROUND_TOL, fit, ground_mask, ground_zc, monotone
from models import ROOT  # also points HF_HOME at data/weights/hf
from rows.depth_models import rows_from_models

sys.path.insert(0, os.path.join(ROOT, "tools"))
from make_depth_png import read_exr

TESTS = os.path.join(ROOT, "data", "clips", "depth-test-v1")
CACHE = os.path.join(ROOT, "data", "prepared", "p021-depth-test")
THREADS = 6
# name -> (weights, what the output is: "inv" grows with inverse depth (relative models), "depth" grows with depth)
MODELS = {
    "dav2-small": ("depth-anything/Depth-Anything-V2-Small-hf", "inv"),
    "dav2-base": ("depth-anything/Depth-Anything-V2-Base-hf", "inv"),
    "dav2-large": ("depth-anything/Depth-Anything-V2-Large-hf", "inv"),
    "dav2-metric-base": ("depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf", "depth"),
    "dav2-metric-large": ("depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf", "depth"),
    "depthpro": ("apple/DepthPro-hf", "depth"),
    "zoedepth": ("Intel/zoedepth-nyu-kitti", "depth"),
    "dpt-large": ("Intel/dpt-large", "inv"),
    "marigold": ("prs-eth/marigold-depth-v1-1", "depth"),  # affine-invariant depth, 0 near, 1 far
}


def scenes(with_truth=True):
    return sorted(s for s in os.listdir(TESTS) if not with_truth or os.path.exists(f"{TESTS}/{s}/depth/0000.exr"))


def load_scene(s):
    d = f"{TESTS}/{s}"
    rgb = np.asarray(Image.open(f"{d}/background/0000.png").convert("RGB"))
    cam = json.load(open(f"{d}/clip.json"))["camera"]
    if not os.path.exists(f"{d}/depth/0000.exr"):
        return rgb, cam, None, None
    occ = np.asarray(Image.open(f"{d}/occluders/0000.png")) > 127
    return rgb, cam, read_exr(f"{d}/depth/0000.exr"), occ


def run(name):
    """One model on every still (the garden too), each output cached; prints and stores the time and peak memory."""
    import torch
    torch.set_num_threads(THREADS)
    repo, _ = MODELS[name]
    t0 = time.time()
    if name == "marigold":
        from diffusers import MarigoldDepthPipeline
        pipe = MarigoldDepthPipeline.from_pretrained(repo)
        infer = lambda rgb: pipe(Image.fromarray(rgb), num_inference_steps=1, ensemble_size=1).prediction[0, ..., 0]
    else:
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        proc, model = AutoImageProcessor.from_pretrained(repo), AutoModelForDepthEstimation.from_pretrained(repo).eval()

        def infer(rgb):
            with torch.no_grad():
                out = model(**proc(images=Image.fromarray(rgb), return_tensors="pt"))
            size = [rgb.shape[:2]]
            kw = {"source_sizes": size} if name == "zoedepth" else {"target_sizes": size}
            return proc.post_process_depth_estimation(out, **kw)[0]["predicted_depth"].numpy()
    load_s, times = time.time() - t0, []
    for s in scenes(with_truth=False):
        rgb = load_scene(s)[0]
        t = time.time()
        d = np.asarray(infer(rgb), np.float32)
        times.append(time.time() - t)
        assert d.shape == rgb.shape[:2], d.shape
        os.makedirs(f"{CACHE}/{s}", exist_ok=True)
        np.savez_compressed(f"{CACHE}/{s}/{name}.npz", d=d)
        print(f"{name} {s}: {times[-1]:.1f} s, output {d.min():.4g} to {d.max():.4g}", flush=True)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20  # kB -> GB
    info_path = f"{CACHE}/models.json"
    info = json.load(open(info_path)) if os.path.exists(info_path) else {}
    info[name] = {"load_s": load_s, "image_s": float(np.median(times)), "peak_gb": peak}
    json.dump(info, open(info_path, "w"), indent=1)
    print(f"{name}: load {load_s:.0f} s, {np.median(times):.1f} s per picture, peak memory {peak:.1f} GB")


def raw(s, name):
    return np.load(f"{CACHE}/{s}/{name}.npz")["d"].astype(np.float64)


def model_inv(s, name):
    """The model's output turned into something positive that grows with inverse depth (relative models give negative
    values in the sky; a shift is absorbed by the alignment's offset)."""
    d = raw(s, name)
    return d - d.min() + 1e-3 * np.ptp(d) if MODELS[name][1] == "inv" else 1 / np.maximum(d, 1e-6)


# ---- the measures ----
DEPTHS = np.arange(3, 15.001, 0.25)  # object depths (zc, metres) the ordering and edge measures sample
BAND = 0.06                          # the page's ground band for estimated depth (prep/README.md), both sides
EDGE_CAP = 50                        # px: an edge further off than this, or missing, counts as this far


def hides(z, zg, d, band):
    """Where a background of depth z hides an object at depth d on the page (web/main.js, Occlusion), as a hard mask at
    visibility 0.5: nearer than d, and more than 1.5 x band (the middle of the page's fade) off the ground's depth zg."""
    return (z < d) & (np.abs(z - zg) > 1.5 * band * zg)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def visible(z, zg, zo, band):
    """The page's visibility of an object at depth zo per background pixel (web/main.js); band may be per pixel."""
    return np.maximum(smoothstep(-band * zo, band * zo, z - zo), 1 - smoothstep(band, 2 * band, np.abs(z - zg) / zg))


def card_box(cam, x, zw, shape, size=(0.4, 0.6)):
    """Rows r0:r1, columns c0:c1 and foot row of an upright card size[0] wide and size[1] tall standing at ground point
    (x, zw), or None when it is not wholly in the picture. Projection as render/common.py's Clip.project."""
    t = np.radians(cam["theta_deg"])
    proj = lambda px, y: (cam["cx"] + cam["f"] * px / ((cam["h"] - y) * np.sin(t) + zw * np.cos(t)),
                          cam["cy"] + cam["f"] * ((cam["h"] - y) * np.cos(t) - zw * np.sin(t)) / ((cam["h"] - y) * np.sin(t) + zw * np.cos(t)))
    (u0, vb), (u1, vt) = proj(x - size[0] / 2, 0), proj(x + size[0] / 2, size[1])
    r0, r1, c0, c1 = int(round(vt)), int(round(vb)), int(round(u0)), int(round(u1))
    if r0 < 0 or c0 < 0 or r1 > shape[0] or c1 > shape[1] or r1 <= r0 or c1 <= c0:
        return None
    return r0, r1, c0, c1, vb


def card_share(z, zg, cam, x, zw, band):
    """Visible share of the card of card_box with the page's metric test, or None when it is not wholly in the picture."""
    box = card_box(cam, x, zw, z.shape)
    if box is None:
        return None
    r0, r1, c0, c1, _ = box
    t = np.radians(cam["theta_deg"])
    zo = cam["h"] * np.sin(t) + zw * np.cos(t)
    b = band[r0:r1, c0:c1] if np.ndim(band) else band
    return float(visible(z[r0:r1, c0:c1], zg[r0:r1, c0:c1], zo, b).mean())


def flip_count(shares):
    """As tools/occlusion_pass.mjs: the times the share starts to fall or to rise by more than 0.002."""
    flips, direction, last = 0, 0, shares[0]
    for v in shares[1:]:
        if abs(v - last) <= 0.002:
            continue
        if np.sign(v - last) != direction:
            flips, direction = flips + 1, np.sign(v - last)
        last = v
    return flips


def passes(s):
    """Scripted passes per occluder of scene s: 0.6 m behind it and 0.6 m in front, from 1.5 m left to 1.5 m right."""
    occ = json.load(open(f"{TESTS}/{s}/clip.json"))["occluders"]
    spots = occ.values() if isinstance(occ, dict) else [o[1:3] for o in occ]
    return [[(x + dx, zo + dz) for dx in np.arange(-1.5, 1.501, 0.1)] for x, zo in spots for dz in (0.6, -0.6)]


def pass_scores(z, zt, cam, s, band=BAND, band_true=0.015):
    """Over the scripted passes: flips (estimate, truth with the page's default band) and the mean visible share error."""
    zg = ground_zc(cam, *z.shape)
    fe = ft = 0
    err = []
    for line in passes(s):
        pe = [card_share(z, zg, cam, x, zw, band) for x, zw in line]
        pt = [card_share(zt, zg, cam, x, zw, band_true) for x, zw in line]
        keep = [i for i, v in enumerate(pt) if v is not None]
        pe, pt = [pe[i] for i in keep], [pt[i] for i in keep]
        if len(pt) > 1:
            fe, ft = fe + flip_count(pe), ft + flip_count(pt)
            err += [abs(a - b) for a, b in zip(pe, pt)]
    return fe, ft, float(np.mean(err))


def boundary(m):
    return m & ~binary_erosion(m, border_value=1)  # the picture's border is not an edge


def edge_distance(est, true):
    """Mean distance in px between the two masks' boundaries, both ways, each capped at EDGE_CAP; None if both empty."""
    be, bt = boundary(est), boundary(true)
    if not be.any() and not bt.any():
        return None
    if not be.any() or not bt.any():
        return float(EDGE_CAP)
    d = np.concatenate([distance_transform_edt(~bt)[be], distance_transform_edt(~be)[bt]])
    return float(np.minimum(d, EDGE_CAP).mean())


def score(z, zt, occ, cam, with_normals=True):
    """The measures of plan 021 for an estimated depth z against the exact zt; occ: the occluder mask."""
    zg = ground_zc(cam, *z.shape)
    ground = ~occ & np.isfinite(zg) & (np.abs(zt / zg - 1) < 0.01)  # true ground, without the grass tufts
    rel = np.abs(z - zt) / zt
    # the true mask: occluders only (the grass tufts near the camera would dominate it, and no model sees them)
    edges = [edge_distance(hides(z, zg, d, BAND), occ & hides(zt, zg, d, BAND)) for d in DEPTHS]
    r = {"occ_med": np.median(rel[occ]), "occ_p90": np.percentile(rel[occ], 90),
         "gnd_med": np.median(rel[ground]), "gnd_p90": np.percentile(rel[ground], 90),
         "order": np.mean([np.mean((z[occ] < d) == (zt[occ] < d)) for d in DEPTHS]),
         "edge": np.mean([e for e in edges if e is not None]), "normal": np.nan}
    if with_normals:
        n, nt = normals(z, cam, ground_mask(z, cam)), normals(zt, cam, ground_mask(zt, cam))
        ok = occ & np.any(n != 0, -1) & np.any(nt != 0, -1)
        r["normal"] = np.degrees(np.arccos(np.clip(np.sum(n[ok] * nt[ok], -1), -1, 1))).mean()
    return {k: float(v) for k, v in r.items()}


# ---- alignment to the ground we know ----
def align_fit(x, cam):
    """(i) plan 012's fit: 1/zc = a x + b over the lower ground (prep/metric_depth.py)."""
    a, b, _, _ = fit(x, 1 / ground_zc(cam, *x.shape))
    return 1 / np.maximum(a * x + b, 1e-10)


def column_trend(z, cam):
    """Median relative depth error on the found ground in the right third of the picture minus the left third."""
    zg = ground_zc(cam, *z.shape)
    g = ground_mask(z, cam) & np.isfinite(zg)
    e = np.where(g, z / zg - 1, np.nan)
    w = z.shape[1]
    return float(np.nanmedian(e[:, 2 * w // 3:]) - np.nanmedian(e[:, :w // 3]))


ALIGN = {"fit": align_fit, "monotone": monotone}  # (ii) is prep/metric_depth.py's monotone remap


# ---- layering by ground contact ----
STAND = 0.05   # a pixel stands out of the ground when its 1/zc is this share above the flat ground's there
JUMP = 0.1     # neighbours whose 1/zc differ by more than this share belong to different things
FAR = 100      # metres: further away is sky or backdrop, never a thing standing on our ground
TRUST = 1.15   # a contact depth further than this factor from the model's depth is not believed (1.1, 1.25 tried)
WALK = 150     # px: how far a thing's foot may be found below the lowest pixel that clearly stands out


def regions(z, cam):
    """Things standing out of the ground: labels (0: none) of connected pixels nearer than the ground would be there,
    cut at depth jumps, and per label and column the foot row: the lowest such pixel, moved down while the pixel below
    looks more like the thing (its depth) than like the ground (the ground's depth there)."""
    h, w = z.shape
    zg = ground_zc(cam, h, w)
    inv = 1 / z
    stand = (inv > (1 + STAND) / zg) & (z < FAR)
    jump = np.zeros((h, w), bool)
    for ax in (0, 1):
        d = np.abs(np.diff(np.log(inv), axis=ax)) > np.log(1 + JUMP)
        jump |= np.pad(d, [(0, 1), (0, 0)] if ax == 0 else [(0, 0), (0, 1)])
    lab, n = label(stand & ~jump)
    _, (iy, ix) = distance_transform_edt(lab == 0, return_indices=True)  # jump pixels join the nearest thing
    lab = np.where(stand, lab[iy, ix], 0)
    foot = np.full((n + 1, w), -1)
    rows = np.broadcast_to(np.arange(h)[:, None], (h, w))
    np.maximum.at(foot, (lab.ravel(), np.broadcast_to(np.arange(w), (h, w)).ravel()), rows.ravel())
    foot[0] = -1
    ref = np.log(z[np.maximum(foot, 0), np.arange(w)])
    start = foot.copy()
    for _ in range(WALK):
        r = foot + 1
        ok = (foot >= 0) & (r < h)
        rr = np.minimum(r, h - 1)
        lz, lg = np.log(z[rr, np.arange(w)]), np.log(zg[rr, np.arange(w)])
        step = ok & (np.abs(lz - ref) < np.abs(lz - lg))
        if not step.any():
            break
        foot = np.where(step, r, foot)
    for l, c in zip(*np.nonzero(foot > start)):  # the pixels walked over belong to the thing
        lab[start[l, c] + 1:foot[l, c] + 1, c] = l
    return lab, foot


def layer(z, cam, mode):
    """Each standing thing gets the flat ground's depth where it touches the ground: one depth per thing ("region") or
    per column of it ("column"); "-min" keeps the model's depth where that is nearer. Guards: a foot counts only where
    the pixel below it looks like ground (within GROUND_TOL of the flat ground's depth); a thing keeps the model's depth
    when its contact depth is more than TRUST times off its median model depth (it floats, or is sky between leaves);
    and only its pixels within TRUST of the contact depth take it."""
    h, w = z.shape
    zg = ground_zc(cam, h, w)
    lab, foot = regions(z, cam)
    cols = np.broadcast_to(np.arange(w), foot.shape)
    below = np.clip(foot + 1, 0, h - 1)
    touch = (foot >= 0) & (foot < h - 1) & (np.abs(z[below, cols] / zg[below, cols] - 1) < GROUND_TOL)
    contact = np.where(touch, zg[np.clip(foot, 0, h - 1), 0], np.inf)  # per label and column
    if mode.startswith("region"):
        contact = np.broadcast_to(contact.min(1, keepdims=True), contact.shape)  # the lowest foot: the nearest contact
    med = np.zeros(len(foot))
    if len(foot) > 1:
        med[1:] = median(z, lab, np.arange(1, len(foot)))
    ok = np.isfinite(contact) & (np.abs(np.log(contact / med[:, None])) < np.log(TRUST))
    new = np.where(ok, contact, np.inf)[lab, np.broadcast_to(np.arange(w), (h, w))]
    new = np.where((lab > 0) & (np.abs(np.log(new / z)) < np.log(TRUST)), new, z)
    return np.minimum(new, z) if mode.endswith("-min") else new


LAYER = ["region", "column", "region-min", "column-min"]


# ---- edges ----
def guided(p, guide, r, eps):
    """He et al.'s guided filter (box filters): p smoothed, but its edges follow the guide's."""
    mean = lambda x: uniform_filter(x, 2 * r + 1)
    mi, mp = mean(guide), mean(p)
    a = (mean(guide * p) - mi * mp) / (mean(guide * guide) - mi * mi + eps)
    b = mp - a * mi
    return mean(a) * guide + mean(b)


def snap(z, rgb, r=4, eps=1e-3):
    """The depth's edges snapped to the picture's: the guided filter on 1/zc with the grey picture as the guide."""
    g = (rgb / 255.0).mean(-1)
    return 1 / np.maximum(guided(1 / z, g, r, eps), 1e-10)


# ---- ordering by ground row (plan 024) ----
WRONG = [(1.8, 15), (1.8, -15)]  # a wrong camera: focal length times this, horizon moved by this many rows


def wrong_camera(cam, k, dv):
    """cam with f times k and the horizon row cy - f tan(theta) moved by dv rows."""
    horizon = cam["cy"] - cam["f"] * np.tan(np.radians(cam["theta_deg"])) + dv
    return {**cam, "f": k * cam["f"], "theta_deg": float(np.degrees(np.arctan((cam["cy"] - horizon) / (k * cam["f"]))))}


def foot_row(cam, d):
    """Row (pixel centres at + 0.5, as ground_zc) where the flat ground is d metres away (zc)."""
    t = np.radians(cam["theta_deg"])
    return cam["cy"] + cam["f"] * (cam["h"] / d - np.sin(t)) / np.cos(t)


def order_rows(g, zt, occ, cam):
    """The ordering measure for the ground-row test: an object at depth d stands on row foot_row (the true camera puts it
    there); an occluder pixel is nearer when its ground row is below that (larger). nan (beyond the ground): farther."""
    return float(np.mean([np.mean((g[occ] > foot_row(cam, d)) == (zt[occ] < d)) for d in DEPTHS]))


def order_metric(z, zt, occ, cam, page_cam):
    """The ordering measure for the metric test when the page's camera is page_cam: the object stands on the same screen
    row as with the true camera, and page_cam turns that row into its depth (beyond page_cam's horizon: infinitely far)."""
    zo = [ground_zc(page_cam, int(np.ceil(foot_row(cam, d))) + 1, 1)[-1, 0] for d in DEPTHS]  # the row's own zc
    return float(np.mean([np.mean((z[occ] < o) == (zt[occ] < d)) for d, o in zip(DEPTHS, zo)]))


def band_rows(v, horizon, near, share):
    """The page's band in rows (web/main.js): near rows, or share of the distance to the horizon, whichever is larger."""
    return np.maximum(near, share * (v - horizon))


def visible_rows(g, rows, vo, horizon, near, share):
    """The page's visibility (web/main.js, ground-row test) of an object whose foot is on row vo, per background pixel."""
    bo, bg = band_rows(vo, horizon, near, share), band_rows(rows, horizon, near, share)
    beyond = np.isnan(g)
    g = np.where(beyond, -1e6, g)
    return np.maximum(smoothstep(-bo, bo, vo - g), 1 - smoothstep(bg, 2 * bg, np.abs(g - rows)))


def pass_scores_rows(g, zt, cam, s, near, share, band_true=0.015):
    """pass_scores for the ground-row test; the horizon (for the band only) is the true camera's."""
    zg = ground_zc(cam, *zt.shape)
    horizon = cam["cy"] - cam["f"] * np.tan(np.radians(cam["theta_deg"]))
    rows = np.arange(zt.shape[0])[:, None] + 0.5
    fe = ft = 0
    err = []
    for line in passes(s):
        pe, pt = [], []
        for x, zw in line:
            box = card_box(cam, x, zw, zt.shape)
            if box is None:
                continue
            r0, r1, c0, c1, vb = box
            pe.append(float(visible_rows(g[r0:r1, c0:c1], rows[r0:r1], vb, horizon, near, share).mean()))
            pt.append(card_share(zt, zg, cam, x, zw, band_true))
        if len(pt) > 1:
            fe, ft = fe + flip_count(pe), ft + flip_count(pt)
            err += [abs(a - b) for a, b in zip(pe, pt)]
    return fe, ft, float(np.mean(err))


ROWS_MODELS = ["depthpro", "dav2-large"]


def rows_table():
    """Leftover fit error per scene (garden too), the ordering table, and the band's tuning on the simulated passes."""
    print("| scene | leftover rows: DepthPro, DAV2 Large | ground % | usable | ordering %: ground row | metric, true camera | "
          + " | ".join(f"metric, f x {k:g}, horizon {dv:+d} px | the same, corrected on the page" for k, dv in WRONG) + " |")
    print("|---|---|---|---|---|---|" + "---|---|" * len(WRONG))
    res, gs = [], {}
    for s in scenes(with_truth=False):
        rgb, cam, zt, occ = load_scene(s)
        g, rec = rows_from_models(*[model_inv(s, m) for m in ROWS_MODELS])
        gs[s] = g
        head = f"| {s} | {rec['leftover_rows'][0]}, {rec['leftover_rows'][1]} | {100 * rec['ground_share']:.1f} | {rec['rows_ok']} |"
        if zt is None:
            print(head + " no truth |" + " |" * (1 + 2 * len(WRONG)))
            continue
        r = [order_rows(g, zt, occ, cam), order_metric(agree(s, ROWS_MODELS, cam), zt, occ, cam, cam)]
        for k, dv in WRONG:  # the depth made with the wrong camera, the page with it too, then corrected on the page
            w = wrong_camera(cam, k, dv)
            zw = agree(s, ROWS_MODELS, w)
            r += [order_metric(zw, zt, occ, cam, w), order_metric(zw, zt, occ, cam, cam)]
        res.append(r)
        print(head + " " + " | ".join(f"{100 * v:.1f}" for v in r) + " |", flush=True)
    print("| **average** | | | | " + " | ".join(f"**{100 * v:.1f}**" for v in np.mean(res, 0)) + " |")
    print("\nthe band in rows: near rows, share of the distance to the horizon -> flips off (summed), pass share error (mean)")
    for near in (1, 2, 3, 5, 8):  # the page uses 3 rows and 0.01 (web/main.js)
        for share in (0.005, 0.01, 0.02, 0.03):
            fo, e = 0, []
            for s in scenes():
                rgb, cam, zt, occ = load_scene(s)
                fe, ft, err = pass_scores_rows(gs[s], zt, cam, s, near, share)
                fo, e = fo + abs(fe - ft), e + [err]
            print(f"near {near} rows, share {share:g}: flips off {fo}, share error {np.mean(e):.3f}", flush=True)


# ---- the tables ----
KEYS = ["order", "edge", "occ_med", "occ_p90", "gnd_med", "gnd_p90", "normal", "share", "flips"]
HEAD = ("| candidate | ordering % | edge px | occluder med % | occluder p90 % | ground med % | ground p90 % | normal ° | "
        "pass share error | flips off |")
LINE = "|---|---|---|---|---|---|---|---|---|---|"


def fmt(r):
    return (f"{100 * r['order']:.1f} | {r['edge']:.2f} | {100 * r['occ_med']:.1f} | {100 * r['occ_p90']:.1f} | "
            f"{100 * r['gnd_med']:.1f} | {100 * r['gnd_p90']:.1f} | {r['normal']:.1f} | {r['share']:.3f} | {r['flips']:.1f}")


def table(cands, with_normals=True, extra=None):
    """cands: name -> function(scene name, rgb, cam) -> zc. Prints one table per scene and the average."""
    res = {}
    for s in scenes():
        rgb, cam, zt, occ = load_scene(s)
        print(f"\n{s}\n\n{HEAD}\n{LINE}")
        for name, f in cands.items():
            z = f(s, rgb, cam)
            res[name, s] = score(z, zt, occ, cam, with_normals)
            fe, ft, res[name, s]["share"] = pass_scores(z, zt, cam, s)
            res[name, s]["flips"] = abs(fe - ft)
            print(f"| {name} | {fmt(res[name, s])} |", flush=True)
    print(f"\naverage over {len(scenes())} scenes\n\n{HEAD}{extra[0] if extra else ''}\n{LINE}"
          f"{extra[1] if extra else ''}")
    for name in cands:
        avg = {k: np.mean([res[name, s][k] for s in scenes()]) for k in KEYS}
        print(f"| {name} | {fmt(avg)} |{extra[2](name) if extra else ''}")
    return res


def aligned(s, m, cam):
    return monotone(model_inv(s, m), cam)


def agree(s, models, cam):
    """Per-pixel median of the models' aligned 1/zc."""
    return 1 / np.maximum(np.median([1 / aligned(s, m, cam) for m in models], 0), 1e-10)


WIDE = 0.15  # the band where the models disagree


def spread(s, models, cam):
    """How far the models' aligned depths disagree per pixel: largest over smallest zc, minus 1."""
    z = [aligned(s, m, cam) for m in models]
    return np.max(z, 0) / np.min(z, 0) - 1


# The depth stage's methods (prep/depth/) as the --table final computes them on the stills' cached model outputs.
METHOD_ON_STILLS = {"agree": lambda s, cam: agree(s, ["depthpro", "dav2-large"], cam),
                    "fit": lambda s, cam: align_fit(model_inv(s, "dav2-metric-base"), cam)}


def stage_scores(depth_method):
    """Per test scene: ordering (share) and edge (px) of the depth method, and ordering of the ground rows (the rows
    stage, depth_models); for tools/evaluate.py. None for a method with no recipe on the stills here."""
    if depth_method not in METHOD_ON_STILLS:
        return None
    out = {}
    for s in scenes():
        rgb, cam, zt, occ = load_scene(s)
        r = score(METHOD_ON_STILLS[depth_method](s, cam), zt, occ, cam, with_normals=False)
        g, _ = rows_from_models(*[model_inv(s, m) for m in ROWS_MODELS])
        out[s] = {"order": r["order"], "edge": r["edge"], "rows_order": order_rows(g, zt, occ, cam)}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", choices=list(MODELS))
    p.add_argument("--table", choices=["models", "align", "layer", "edge", "band", "final", "rows"])
    p.add_argument("--models", default="", help="comma-separated models for the later tables, best first")
    a = p.parse_args()
    if a.run:
        return run(a.run)
    have = [m for m in MODELS if all(os.path.exists(f"{CACHE}/{s}/{m}.npz") for s in scenes())]
    best = a.models.split(",") if a.models else have
    if a.table == "models":
        info = json.load(open(f"{CACHE}/models.json"))
        extra = (" s per picture | peak GB |", "---|---|",
                 lambda m: f" {info[m]['image_s']:.1f} | {info[m]['peak_gb']:.1f} |")
        table({m: lambda s, rgb, cam, m=m: align_fit(model_inv(s, m), cam) for m in have}, extra=extra)
    if a.table == "align":
        table({f"{m} {k}": lambda s, rgb, cam, m=m, f=f: f(model_inv(s, m), cam) for m in best for k, f in ALIGN.items()})
        print("\nground's depth error, right third minus left third, after the monotone remap (%):")
        for m in best:
            print(m, " ".join(f"{s} {100 * column_trend(monotone(model_inv(s, m), load_scene(s)[1]), load_scene(s)[1]):+.1f}"
                              for s in scenes()))

    if a.table == "layer":
        cands = {}
        for m in best:
            cands[f"{m} monotone"] = lambda s, rgb, cam, m=m: aligned(s, m, cam)
            for mode in LAYER:
                cands[f"{m} monotone, layer {mode}"] = lambda s, rgb, cam, m=m, mode=mode: layer(aligned(s, m, cam), cam, mode)
        table(cands)
    if a.table == "edge":  # edge snapping and model agreement, on top of the best model's monotone remap
        m = best[0]
        cands = {f"{m} monotone": lambda s, rgb, cam: aligned(s, m, cam)}
        for r, eps in ((2, 1e-4), (4, 1e-3)):
            cands[f"{m} monotone, snap r{r} eps {eps:g}"] = lambda s, rgb, cam, r=r, eps=eps: snap(aligned(s, m, cam), rgb, r, eps)
            cands[f"{m} monotone, snap r{r} eps {eps:g}, layer region"] = \
                lambda s, rgb, cam, r=r, eps=eps: layer(snap(aligned(s, m, cam), rgb, r, eps), cam, "region")
        for k in (2, 3):
            cands[f"median of {', '.join(best[:k])}, monotone"] = lambda s, rgb, cam, k=k: agree(s, best[:k], cam)
        table(cands)
    if a.table == "rows":
        rows_table()
    if a.table == "final":  # the depth stage's two methods
        table({"old: dav2-metric-base fit (--method fit)": lambda s, rgb, cam: align_fit(model_inv(s, "dav2-metric-base"), cam),
               "new: mean 1/zc of depthpro, dav2-large, monotone (--method agree)":
                   lambda s, rgb, cam: agree(s, ["depthpro", "dav2-large"], cam)})
    if a.table == "band":  # the recipe (the best two models' median), a wider band where they disagree, simulated passes
        print("| scene | flips: truth, one band, wider band where models disagree | pass share error: one band, wider band |")
        print("|---|---|---|")
        for s in scenes():
            rgb, cam, zt, occ = load_scene(s)
            z = agree(s, best[:2], cam)
            band = np.where(spread(s, best[:2], cam) > BAND, WIDE, BAND)
            fe, ft, e = pass_scores(z, zt, cam, s)
            fw, _, ew = pass_scores(z, zt, cam, s, band=band)
            print(f"| {s} | {ft}, {fe}, {fw} | {e:.3f}, {ew:.3f} |")


if __name__ == "__main__":
    main()

