# Depth of a prepared background for occlusion on the page: Depth Anything V2 on plate.png, mapped onto the flat ground
# the camera sees, written as the depth PNG of tools/make_depth_png.py.
# Run: prep/.venv/bin/python prep/depth.py <prepared name> <page name> [--method agree|fit]
#   -> data/prepared/<prepared name>/depth/0000.png, depth/0000.json (the camera and recipe it was made with) and
#      {"depth": ...} in web/clips/<page name>.json
# Monocular depth has an unknown scale and offset (and squeezes far things nearer), so it is tied to the ground the camera
# predicts, zc_ground = h / (q cos theta + sin theta) (render/README.md). Method "agree" (the default, chosen by
# prep/score_depth.py, prep/README.md): Apple DepthPro (background.py has already run it on the plate) and Depth Anything
# V2 Large (relative), each mapped to 1/zc by a monotone curve through the ground's rows, then their mean 1/zc. Method
# "fit" (plan 012): Depth Anything V2 Metric Outdoor Base, 1/zc = a / d + b over the lower 40 % of the picture. The camera is clip.json's, with f and theta_deg from "setup" in web/clips/<page name>.json.
import argparse, hashlib, json, os, sys, warnings

import numpy as np
from PIL import Image
from scipy.ndimage import label, median_filter
from scipy.optimize import isotonic_regression

from background import GROUND, ROOT, cached, dav2_cached, depthpro

sys.path.insert(0, os.path.join(ROOT, "tools"))
from make_depth_png import write_depth_png


def ground_zc(cam, h, w):
    """zc of the flat ground seen through each pixel centre; inf above the horizon."""
    q = (np.arange(h)[:, None] + 0.5 - cam["cy"]) / cam["f"]
    t = np.radians(cam["theta_deg"])
    down = q * np.cos(t) + np.sin(t)
    return np.broadcast_to(np.where(down > 0, cam["h"] / np.maximum(down, 1e-12), np.inf), (h, w))


def camera(folder, page_name):
    """clip.json's camera, with f and theta_deg from "setup" in web/clips/<page_name>.json when saved: the page's correction wins."""
    cam = json.load(open(f"{folder}/clip.json"))["camera"]
    settings = os.path.join(ROOT, "web", "clips", f"{page_name}.json")
    if os.path.exists(settings):
        cam.update({k: v for k, v in json.load(open(settings)).get("setup", {}).items() if k in ("f", "theta_deg")})
    return cam


GROUND_TOL = 0.05   # share of zc: wider than the page's occlusion band, monocular depth is soft
GROUND_SLOPE = 0.35  # tuned on park-v1 against the exact depth's ground
MODEL = "depth-anything/Depth-Anything-V2-Large-hf"  # relative inverse depth, CC-BY-NC-4.0 (prep/README.md)


def ground_mask(zc, cam):
    """Pixels that look like the flat ground: below the horizon, and zc within GROUND_TOL of the flat ground's, or 1/zc
    rising up the picture at least GROUND_SLOPE times as fast as the flat ground's (monocular depth squeezes far ground
    nearer, but it still recedes; a standing thing does not)."""
    zg = ground_zc(cam, *zc.shape)
    inv = median_filter(1 / zc, size=5)  # median of 1/zc: sky (1/zc = 0) stays sky
    slope = median_filter(np.gradient(inv, axis=0), size=5) * cam["f"] * cam["h"] / np.cos(np.radians(cam["theta_deg"]))
    return np.isfinite(zg) & ((np.abs(zc - zg) < GROUND_TOL * zg) | (slope > GROUND_SLOPE))


METHOD = "agree"  # the default method
VERSION = 1       # one more each time a method's output changes, so prep/pair.py remakes depths made by an older recipe


def recipe(method=METHOD):
    """The method and version an output was made with, stored beside it (prep/pair.py compares it with recipe())."""
    return {"method": method, "version": VERSION}


def made_with(cam):
    """The camera values an output depends on, stored beside it so prep/pair.py can tell when it is out of date."""
    return {k: cam[k] for k in ("f", "theta_deg", "h")}


def fit(inv_model, inv_ground):
    """a, b of inv_ground = a * inv_model + b on the ground rows away from depth edges, refitted without outliers."""
    h, w = inv_model.shape
    gy, gx = np.gradient(np.log(inv_model))
    calm = np.hypot(gx, gy) < 3 * np.median(np.hypot(gx, gy))  # strong depth edges: an object's outline
    ok = np.zeros((h, w), bool)
    ok[int(h * (1 - GROUND)):] = True
    ok &= calm
    x, y = inv_model[ok], inv_ground[ok]
    a, b = np.polyfit(x, y, 1)
    for _ in range(3):  # drop pixels far off the line (things standing on the ground), refit
        r = np.abs(y - (a * x + b))
        keep = r <= 3 * np.median(r) + 1e-12
        a, b = np.polyfit(x[keep], y[keep], 1)
    zc_fit, zc_true = 1 / (a * x[keep] + b), 1 / y[keep]
    return a, b, float(np.median(np.abs(zc_fit / zc_true - 1))), float(keep.mean() * ok.mean())


def monotone(x, cam):
    """zc from a model value x that grows with 1/zc: per row the median of x over the ground pixels (found on the fitted
    depth) against the flat ground's 1/zc there, an isotonic (never decreasing) curve through them, and outside the
    ground's range the fit's straight line, moved to join the curve's ends."""
    h, w = x.shape
    a, b, _, _ = fit(x, 1 / ground_zc(cam, h, w))
    ground = ground_mask(1 / np.maximum(a * x + b, 1e-10), cam)
    inv_g = 1 / ground_zc(cam, h, 1)[:, 0]
    rows = [r for r in range(h) if ground[r].sum() >= 20]
    xr, yr = np.array([np.median(x[r][ground[r]]) for r in rows]), inv_g[rows]
    o = np.argsort(xr)
    xs, ys = xr[o], isotonic_regression(yr[o], weights=ground[rows].sum(1)[o].astype(float)).x
    y = np.interp(x, xs, ys)
    y = np.where(x > xs[-1], ys[-1] + a * (x - xs[-1]), y)  # nearer than the nearest ground row
    y = np.where(x < xs[0], ys[0] + a * (x - xs[0]), y)     # further than the furthest
    return 1 / np.maximum(y, 1e-10)  # 1/zc <= 0: infinitely far


def estimate(rgb, cam, cache, method=METHOD):
    """zc of the picture by the method; prints the ground's leftover error. cache: the folder for the model's output."""
    if method == "fit":
        x = 1 / np.maximum(dav2_cached(rgb, cache), 1e-6)
        a, b, err, share = fit(x, 1 / ground_zc(cam, *rgb.shape[:2]))
        print(f"fit 1/zc = {a:.5g} / d + {b:.5g} on {100 * share:.1f} % of the picture; "
              f"ground zc median error after the fit {100 * err:.2f} %")
        return 1 / np.maximum(a * x + b, 1e-10)  # 1/zc <= 0: infinitely far (sky beyond the fitted range)
    key = hashlib.sha1(rgb.tobytes()).hexdigest()[:8]
    pro = cached(f"{cache}/depthpro-{key}.npz", lambda: depthpro(rgb))[0]  # the file background.py wrote
    da = dav2_cached(rgb, cache, MODEL)
    inv = [1 / monotone(1 / np.maximum(pro, 1e-6), cam),
           1 / monotone(da - da.min() + 1e-3 * np.ptp(da), cam)]  # made positive (the sky is negative); offset absorbed
    zc = 1 / np.maximum(np.mean(inv, 0), 1e-10)
    zg = ground_zc(cam, *zc.shape)
    g = ground_mask(zc, cam)
    print(f"DepthPro and Depth Anything V2 Large, monotone remap, mean 1/zc; ground ({100 * g.mean():.1f} % of the "
          f"picture) zc median error {100 * np.median(np.abs(zc[g] / zg[g] - 1)):.2f} %")
    return zc


# ---- the ground-row picture (plan 024): no camera ----
# A point's ground row is the image row at which the flat ground is as far away as the point. Farther ground is higher in
# the picture, so the models' values are tied to rows instead of metres: the page compares an object's foot row with it.
ROWS_RECIPE = {"method": "rows", "version": 1}
ROWS_SCALE = 16          # stored value = row * ROWS_SCALE + 1; 0 = beyond the found ground (sky, far backdrop)
ROWS_MAX_ERR = 6         # rows: a larger median leftover on the ground means the ground is not flat or not found
ROWS_MIN_GROUND = 0.1    # share of the picture that must be found ground


def ground_rows(x):
    """x: a model's value per pixel, growing with 1/zc. Returns (row per pixel, nan where beyond the found ground; ground
    mask; median leftover in rows). Like monotone(), without a camera: a straight line row = a x + b over the lower
    picture away from depth edges (refitted without outliers), ground where the line's row climbs at least GROUND_SLOPE
    times as fast as the pixel's own row, then per row the median x of the ground against the row, an isotonic curve
    through them, ground pixels far off it dropped, refitted. Nearer than the nearest ground row: the line's slope."""
    h, w = x.shape
    rows = np.broadcast_to(np.arange(h)[:, None] + 0.5, (h, w))
    gy, gx = np.gradient(np.log(x))
    ok = np.hypot(gx, gy) < 3 * np.median(np.hypot(gx, gy))  # strong depth edges: an object's outline
    ok[:int(h * (1 - GROUND))] = False
    a, b = np.polyfit(x[ok], rows[ok], 1)
    for _ in range(3):  # drop pixels far off the line (things standing on the ground), refit
        r = np.abs(rows[ok] - (a * x[ok] + b))
        keep = r <= 3 * np.median(r) + 1e-12
        a, b = np.polyfit(x[ok][keep], rows[ok][keep], 1)
    climb = median_filter(np.gradient(median_filter(x, size=5), axis=0), size=5) * a  # line rows per picture row
    ground, _ = label(climb > GROUND_SLOPE)  # the ground reaches the picture's bottom: a far wall that recedes does not
    ground = np.isin(ground, np.unique(ground[-h // 10:])[1:])
    for _ in range(2):  # the curve through the ground's rows; then without ground pixels far off it
        use = [r for r in range(h) if ground[r].sum() >= 20]
        if not use:  # no ground found (a wall, a close-up): nothing to tie the rows to
            return np.full((h, w), np.nan), np.zeros((h, w), bool), np.inf
        xr = np.array([np.median(x[r][ground[r]]) for r in use])
        o = np.argsort(xr)
        xs = xr[o]
        ys = isotonic_regression(rows[use, 0][o], weights=ground[use].sum(1)[o].astype(float)).x
        g = np.where(x > xs[-1], ys[-1] + a * (x - xs[-1]), np.interp(x, xs, ys))
        g = np.where(x <= xs[0], np.nan, g)  # the farthest row's own value too: the sky leaks into it through the filters
        err = np.abs(g - rows)
        ground &= err <= max(3 * np.nanmedian(err[ground]), 1.0)
    return g, ground, float(np.median(err[ground]))


def estimate_rows(rgb, cache):
    """The ground row per pixel (nan: beyond the ground) from DepthPro and Depth Anything V2 Large (rows_from_models)."""
    key = hashlib.sha1(rgb.tobytes()).hexdigest()[:8]
    pro = cached(f"{cache}/depthpro-{key}.npz", lambda: depthpro(rgb))[0]
    da = dav2_cached(rgb, cache, MODEL)
    return rows_from_models(1 / np.maximum(pro, 1e-6), da - da.min() + 1e-3 * np.ptp(da))  # made positive, as in estimate()


def rows_from_models(*xs):
    """Each model's values tied to the rows by ground_rows, then the mean row (one model's alone where the other finds no
    ground there), and the record for rows.json."""
    fits = [ground_rows(x) for x in xs]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        g = np.nanmean([f[0] for f in fits], 0)  # all nan: beyond
    share = float(np.mean([f[1].mean() for f in fits]))
    err = [round(f[2], 2) if np.isfinite(f[2]) else None for f in fits]  # None: no ground (JSON has no infinity)
    worst = max(f[2] for f in fits)
    why = [m for bad, m in ((worst > ROWS_MAX_ERR, f"ground leftover {worst:.2f} rows > {ROWS_MAX_ERR}"),
                            (share < ROWS_MIN_GROUND, f"ground {100 * share:.0f} % of the picture < {100 * ROWS_MIN_GROUND:.0f} %"))
           if bad]
    print(f"ground rows: ground {100 * share:.1f} % of the picture, median leftover "
          f"{err[0]} and {err[1]} rows" + (f"; not usable: {'; '.join(why)}" if why else ""))
    return g, {"recipe": ROWS_RECIPE, "scale": ROWS_SCALE, "rows_ok": not why, "reason": "; ".join(why),
               "leftover_rows": err, "ground_share": round(share, 3)}


def write_rows(folder):
    """depth/rows.png (16 bits, high byte red, low byte green: row * ROWS_SCALE + 1, 0 beyond) and depth/rows.json."""
    plate = np.asarray(Image.open(f"{folder}/plate.png").convert("RGB"))
    g, record = estimate_rows(plate, f"{folder}/cache")
    v = np.where(np.isnan(g), 0, np.clip(np.round(np.nan_to_num(g) * ROWS_SCALE) + 1, 1, 65535)).astype(np.uint32)
    os.makedirs(f"{folder}/depth", exist_ok=True)
    Image.fromarray(np.stack([v >> 8, v & 255, np.zeros_like(v)], -1).astype(np.uint8)).save(f"{folder}/depth/rows.png")
    json.dump(record, open(f"{folder}/depth/rows.json", "w"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name", help="folder in data/prepared/ with plate.png and clip.json")
    p.add_argument("page_name", help="the background's name in web/clips.json (the scale goes into web/clips/<it>.json)")
    p.add_argument("--method", choices=["agree", "fit"], default=METHOD)
    p.add_argument("--rows-only", action="store_true", help="only the ground-row picture, which needs no camera")
    a = p.parse_args()
    folder = os.path.join(ROOT, "data", "prepared", a.name)
    write_rows(folder)
    if a.rows_only:
        return
    plate = np.asarray(Image.open(f"{folder}/plate.png").convert("RGB"))
    cam = camera(folder, a.page_name)
    zc = estimate(plate, cam, f"{folder}/cache", a.method)
    os.chdir(ROOT)  # write_depth_png writes web/clips/<page name>.json relative to the repository root
    write_depth_png(zc, f"{folder}/depth/0000.png", a.page_name)
    json.dump({"camera": made_with(cam), "recipe": recipe(a.method)}, open(f"{folder}/depth/0000.json", "w"))


if __name__ == "__main__":
    main()
