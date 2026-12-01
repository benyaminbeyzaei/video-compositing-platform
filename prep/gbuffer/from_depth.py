# The background's surface data (G-buffer) for relighting it on the page (web/README.md, The user's light): per pixel how
# far away it is and which way it faces, estimated once from the colour picture and frozen.
# G-buffer stage, from_depth method.
# inputs: {"plate": <folder with plate.png, or a rendered clip with background/0000.png>, "camera": <folder with
#          camera.json, or a rendered clip's clip.json>}
# params: {"depth_method": "agree" | "fit" (metric_depth.estimate's), "exact": false (true: a rendered clip's exact
#          depth, <plate folder>/depth/0000.exr, for comparison), "page": <page name for a saved set-up's f and theta_deg,
#          default the out folder's name>, "setup": <{f, theta_deg} given by prep/run.py; then page is not read>,
#          "cache": <default out/cache>}
#   -> out/gbuffer/depth.png, normal.png (alpha: how dark the picture is, write_normals) and gbuffer.json (with the
#      camera and recipe it was made with; exact: depth_exact.png, normal_exact.png) (docs/CONTRACTS.md)
# Depth: metric_depth's estimate, written in the depth PNG format (tools/make_depth_png.py). Normals: world space (X right, Y up, Z forward) as n * 0.5 + 0.5, from
# the depth's slope after a 5 px median (keeps edges). Ground pixels are exactly (0, 1, 0) and their depth is the flat
# ground's where metric_depth.ground_mask finds the ground. Sky and anything else beyond FAR have alpha 0, "do not relight",
# and an infinite depth, so they cast no shadow.
import json, os, sys

import numpy as np
from PIL import Image
from scipy.ndimage import median_filter

from metric_depth import METHOD, camera, estimate, ground_mask, ground_zc, made_with, recipe, world_points
from models import ROOT

sys.path.insert(0, os.path.join(ROOT, "tools"))
from make_depth_png import depth_png, read_exr

VERSION = 1
PARAMS = {"depth_method": METHOD, "exact": False}  # the settings a config may give, with their defaults (prep/run.py)
FAR = 12.0  # metres: beyond, monocular depth is too squeezed to light from (park-v1's backdrop comes out at 13 m)


def one_sided(p, axis):
    """Slope along axis from the neighbour on the side with the smaller step, so it never reaches across a depth edge."""
    fwd = np.roll(p, -1, axis) - p
    back = p - np.roll(p, 1, axis)
    use_fwd = np.linalg.norm(fwd, axis=-1, keepdims=True) < np.linalg.norm(back, axis=-1, keepdims=True)
    return np.where(use_fwd, fwd, back)


def normals(zc, cam, ground):
    """Unit world normals facing the camera, (0, 1, 0) on the ground; zero where there is no surface to light."""
    zs = 1 / median_filter(1 / zc, size=5)
    p = world_points(zs, cam)
    n = np.cross(one_sided(p, 0), one_sided(p, 1))  # down the rows x along the columns
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    n *= np.where(np.sum(n * (p - [0, cam["h"], 0]), -1, keepdims=True) > 0, -1, 1)  # face the camera
    n[zc > FAR] = 0
    n[ground] = [0, 1, 0]
    return n


def brightness(rgb, ground):
    """Each ground pixel's brightness over the lit ground's at its row (the 75th percentile there, rows smoothed), linear,
    at most 1; 1 off the ground. The page believes a shadow found in the depth only where this is dark."""
    lum = median_filter(((rgb / 255) ** 2.2).mean(-1), size=9)  # small dark gaps (grass blades) are not shadows
    rows = np.array([np.percentile(r[g], 75) if g.sum() >= 20 else np.nan for r, g in zip(lum, ground)])
    ok = ~np.isnan(rows)
    if not ok.any():
        return np.ones(lum.shape)
    rows = median_filter(np.interp(np.arange(len(rows)), np.nonzero(ok)[0], rows[ok]), size=15)
    return np.where(ground, np.minimum(lum / np.maximum(rows[:, None], 1e-6), 1), 1)


def write_normals(n, bright, path):
    """RGB: n * 0.5 + 0.5. Alpha: 0 = no surface to light; else 1 + 254 x the picture's brightness (brightness())."""
    rgb = np.round((n * 0.5 + 0.5) * 255)
    alpha = np.where(np.any(n != 0, -1), 1 + np.round(254 * bright), 0)
    Image.fromarray(np.dstack([rgb, alpha]).astype(np.uint8)).save(path)


def run(inputs, out, params):
    method, exact = params.get("depth_method", METHOD), params.get("exact", False)
    folder = inputs["plate"]
    cam = camera(inputs["camera"], params.get("page") or os.path.basename(os.path.abspath(out)), params.get("setup"))
    picture = f"{folder}/plate.png" if os.path.exists(f"{folder}/plate.png") else f"{folder}/background/0000.png"
    rgb = np.asarray(Image.open(picture).convert("RGB"))
    if exact:
        zc, kind = read_exr(f"{folder}/depth/0000.exr"), "exact"
    else:
        zc, kind = estimate(rgb, cam, params.get("cache") or f"{out}/cache", method), "estimated"
    ground = ground_mask(zc, cam)
    n = normals(zc, cam, ground)
    zc = np.where(ground, ground_zc(cam, *zc.shape), zc)
    zc[~np.any(n != 0, -1)] = 1e10  # no surface to light casts no shadow either (estimated sky is not far enough)
    suffix = "_exact" if exact else ""
    out = os.path.join(out, "gbuffer")
    os.makedirs(out, exist_ok=True)
    inv_max = depth_png(zc, f"{out}/depth{suffix}.png")
    write_normals(n, brightness(rgb, ground), f"{out}/normal{suffix}.png")
    info_path = f"{out}/gbuffer.json"
    info = json.load(open(info_path)) if os.path.exists(info_path) else {}
    info[kind] = {
        "inv_zc_max": inv_max,
        "depth": f"depth{suffix}.png",
        "normal": f"normal{suffix}.png",
        "camera": made_with(cam),
        **({} if exact else {"recipe": recipe(method)}),
    }
    json.dump(info, open(info_path, "w"), indent=1)
    ground = np.all(n == [0, 1, 0], -1).mean()
    print(
        f"{out}: {kind}; ground {100 * ground:.1f} %, no normal {100 * (~np.any(n != 0, -1)).mean():.1f} %, "
        f"other {100 * (np.any(n != 0, -1).mean() - ground):.1f} % of the picture"
    )
