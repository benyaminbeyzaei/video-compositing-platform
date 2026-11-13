# The background's surface data (G-buffer) for relighting it on the page (web/README.md, The user's light): per pixel how
# far away it is and which way it faces, estimated once from the colour picture and frozen.
# Run: prep/.venv/bin/python prep/gbuffer.py <clip or prepared name> [--exact]
#   -> <folder>/gbuffer/depth.png, normal.png (alpha: how dark the picture is, write_normals) and gbuffer.json (with --exact: depth_exact.png, normal_exact.png from the
#      rendered clip's depth/0000.exr instead, for comparison)
# <folder> is data/clips/<name>/ if it exists, else data/prepared/<name>/. Depth: Depth Anything V2 on plate.png (a
# prepared background) or background/0000.png (a rendered clip), fitted to the ground as prep/depth.py does, written in
# the depth PNG format (tools/make_depth_png.py). Normals: world space (X right, Y up, Z forward) as n * 0.5 + 0.5, from
# the depth's slope after a 5 px median (keeps edges). Ground pixels are exactly (0, 1, 0) and their depth is the flat
# ground's: below the horizon, and zc within GROUND_TOL of the flat ground's (the page's occlusion rule) or 1/zc rising
# up the picture at least GROUND_SLOPE times as fast as the flat ground's (monocular depth squeezes far ground nearer,
# but it still recedes; a standing thing does not). Sky and anything else beyond FAR have alpha 0, "do not relight",
# and an infinite depth, so they cast no shadow.
import argparse, json, os, sys

import numpy as np
from PIL import Image
from scipy.ndimage import median_filter

from background import ROOT, dav2
from depth import fit, ground_zc

sys.path.insert(0, os.path.join(ROOT, "tools"))
from make_depth_png import depth_png, read_exr

GROUND_TOL = 0.05   # share of zc: wider than the page's occlusion band, monocular depth is soft
GROUND_SLOPE = 0.35  # tuned on park-v1 against the exact depth's ground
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


def ground_mask(zc, cam):
    zg = ground_zc(cam, *zc.shape)
    inv = median_filter(1 / zc, size=5)  # median of 1/zc: sky (1/zc = 0) stays sky
    slope = median_filter(np.gradient(inv, axis=0), size=5) * cam["f"] * cam["h"] / np.cos(np.radians(cam["theta_deg"]))
    return np.isfinite(zg) & ((np.abs(zc - zg) < GROUND_TOL * zg) | (slope > GROUND_SLOPE))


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
    a = p.parse_args()
    folder = os.path.join(ROOT, "data", "clips", a.name)
    if not os.path.isdir(folder):
        folder = os.path.join(ROOT, "data", "prepared", a.name)
    cam = json.load(open(f"{folder}/clip.json"))["camera"]
    settings = os.path.join(ROOT, "web", "clips", f"{a.name}.json")  # the camera as corrected on the page wins
    if os.path.exists(settings):
        cam.update({k: v for k, v in json.load(open(settings)).get("setup", {}).items() if k in ("f", "theta_deg")})
    picture = f"{folder}/plate.png" if os.path.exists(f"{folder}/plate.png") else f"{folder}/background/0000.png"
    rgb = np.asarray(Image.open(picture).convert("RGB"))
    if a.exact:
        zc, kind = read_exr(f"{folder}/depth/0000.exr"), "exact"
    else:
        inv_model = 1 / np.maximum(dav2(rgb), 1e-6)
        ka, kb, err, share = fit(inv_model, 1 / ground_zc(cam, *rgb.shape[:2]))
        print(f"fit on {100 * share:.1f} % of the picture; ground zc median error after the fit {100 * err:.2f} %")
        zc, kind = 1 / np.maximum(ka * inv_model + kb, 1e-10), "estimated"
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
    info[kind] = {"inv_zc_max": inv_max, "depth": f"depth{suffix}.png", "normal": f"normal{suffix}.png"}
    json.dump(info, open(info_path, "w"), indent=1)
    ground = np.all(n == [0, 1, 0], -1).mean()
    print(f"{out}: {kind}; ground {100 * ground:.1f} %, no normal {100 * (~np.any(n != 0, -1)).mean():.1f} %, "
          f"other {100 * (np.any(n != 0, -1).mean() - ground):.1f} % of the picture")


if __name__ == "__main__":
    main()
