# The background's surface data (G-buffer) for relighting it on the page (web/README.md, The user's light): per pixel how
# far away it is and which way it faces, estimated once from the colour picture and frozen.
# Run: prep/.venv/bin/python prep/gbuffer.py <clip or prepared name> [--exact] [--method agree|fit]
#   -> <folder>/gbuffer/depth.png, normal.png (alpha: how dark the picture is, write_normals) and gbuffer.json (with the
#      camera and recipe it was made with; with --exact: depth_exact.png, normal_exact.png from the
#      rendered clip's depth/0000.exr instead, for comparison)
# <folder> is data/clips/<name>/ if it exists, else data/prepared/<name>/. Depth: prep/depth.py's estimate (same method
# choice) on plate.png (a prepared background) or background/0000.png (a rendered clip), written in the depth PNG format
# (tools/make_depth_png.py). Normals: world space (X right, Y up, Z forward) as n * 0.5 + 0.5, from
# the depth's slope after a 5 px median (keeps edges). Ground pixels are exactly (0, 1, 0) and their depth is the flat
# ground's where prep/depth.py's ground_mask finds the ground. Sky and anything else beyond FAR have alpha 0, "do not relight",
# and an infinite depth, so they cast no shadow.
import argparse, json, os, sys

import numpy as np
from PIL import Image
from scipy.ndimage import median_filter

from background import ROOT
from depth import METHOD, camera, estimate, ground_mask, ground_zc, made_with, recipe

sys.path.insert(0, os.path.join(ROOT, "tools"))
from make_depth_png import depth_png, read_exr

FAR = 12.0          # metres: beyond, monocular depth is too squeezed to light from (park-v1's backdrop comes out at 13 m)


def world_points(zc, cam):
    """Each pixel centre's world point (X right, Y up, Z forward; camera at (0, h, 0) tilted down by theta)."""
    h, w = zc.shape
    v, u = np.mgrid[:h, :w] + 0.5
    x, y = (u - cam["cx"]) * zc / cam["f"], (cam["cy"] - v) * zc / cam["f"]  # camera space, y up
    t = np.radians(cam["theta_deg"])
    return np.stack([x, cam["h"] + y * np.cos(t) - zc * np.sin(t), y * np.sin(t) + zc * np.cos(t)], -1)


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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name", help="a folder in data/clips/ or data/prepared/")
    p.add_argument("--exact", action="store_true", help="the rendered clip's exact depth (depth/0000.exr), for comparison")
    p.add_argument("--method", choices=["agree", "fit"], default=METHOD, help="the estimate's (prep/depth.py)")
    a = p.parse_args()
    folder = os.path.join(ROOT, "data", "clips", a.name)
    if not os.path.isdir(folder):
        folder = os.path.join(ROOT, "data", "prepared", a.name)
    cam = camera(folder, a.name)
    picture = f"{folder}/plate.png" if os.path.exists(f"{folder}/plate.png") else f"{folder}/background/0000.png"
    rgb = np.asarray(Image.open(picture).convert("RGB"))
    if a.exact:
        zc, kind = read_exr(f"{folder}/depth/0000.exr"), "exact"
    else:
        zc, kind = estimate(rgb, cam, f"{folder}/cache", a.method), "estimated"
    ground = ground_mask(zc, cam)
    n = normals(zc, cam, ground)
    zc = np.where(ground, ground_zc(cam, *zc.shape), zc)
    zc[~np.any(n != 0, -1)] = 1e10  # no surface to light casts no shadow either (estimated sky is not far enough)
    suffix = "_exact" if a.exact else ""
    out = os.path.join(folder, "gbuffer")
    os.makedirs(out, exist_ok=True)
    inv_max = depth_png(zc, f"{out}/depth{suffix}.png")
    write_normals(n, brightness(rgb, ground), f"{out}/normal{suffix}.png")
    info_path = f"{out}/gbuffer.json"
    info = json.load(open(info_path)) if os.path.exists(info_path) else {}
    info[kind] = {"inv_zc_max": inv_max, "depth": f"depth{suffix}.png", "normal": f"normal{suffix}.png",
                  "camera": made_with(cam), **({} if a.exact else {"recipe": recipe(a.method)})}  # prep/pair.py makes it again when either changes
    json.dump(info, open(info_path, "w"), indent=1)
    ground = np.all(n == [0, 1, 0], -1).mean()
    print(f"{out}: {kind}; ground {100 * ground:.1f} %, no normal {100 * (~np.any(n != 0, -1)).mean():.1f} %, "
          f"other {100 * (np.any(n != 0, -1).mean() - ground):.1f} % of the picture")


if __name__ == "__main__":
    main()
