# Rows stage, depth_models method: the ground row per pixel, for hiding the object behind things without a camera.
# inputs: {"plate": <folder with plate.png>}   params: {"cache": <folder for the models' outputs, default out/cache>}
#   -> out/depth/rows.png, out/depth/rows.json (docs/CONTRACTS.md)
import json, os, warnings

import numpy as np
from PIL import Image
from scipy.ndimage import label, median_filter
from scipy.optimize import isotonic_regression

from metric_depth import GROUND, GROUND_SLOPE
from models import DAV2_LARGE, dav2_cached, depthpro_cached

VERSION = 1
# A point's ground row is the image row at which the flat ground is as far away as the point. Farther ground is higher in
# the picture, so the models' values are tied to rows instead of metres: the page compares an object's foot row with it.
ROWS_RECIPE = {"method": "rows", "version": 1}  # recorded in rows.json; the store follows VERSION
ROWS_SCALE = 16  # stored value = row * ROWS_SCALE + 1; 0 = beyond the found ground (sky, far backdrop)
ROWS_MAX_ERR = 6  # rows: a larger median leftover on the ground means the ground is not flat or not found
ROWS_MIN_GROUND = 0.1  # share of the picture that must be found ground


def ground_rows(x):
    """x: a model's value per pixel, growing with 1/zc. Returns (row per pixel, nan where beyond the found ground; ground
    mask; median leftover in rows). Like metric_depth.monotone(), without a camera: a straight line row = a x + b over the lower
    picture away from depth edges (refitted without outliers), ground where the line's row climbs at least GROUND_SLOPE
    times as fast as the pixel's own row, then per row the median x of the ground against the row, an isotonic curve
    through them, ground pixels far off it dropped, refitted. Nearer than the nearest ground row: the line's slope."""
    h, w = x.shape
    rows = np.broadcast_to(np.arange(h)[:, None] + 0.5, (h, w))
    gy, gx = np.gradient(np.log(x))
    ok = np.hypot(gx, gy) < 3 * np.median(np.hypot(gx, gy))  # strong depth edges: an object's outline
    ok[: int(h * (1 - GROUND))] = False
    a, b = np.polyfit(x[ok], rows[ok], 1)
    for _ in range(3):  # drop pixels far off the line (things standing on the ground), refit
        r = np.abs(rows[ok] - (a * x[ok] + b))
        keep = r <= 3 * np.median(r) + 1e-12
        a, b = np.polyfit(x[ok][keep], rows[ok][keep], 1)
    climb = median_filter(np.gradient(median_filter(x, size=5), axis=0), size=5) * a  # line rows per picture row
    ground, _ = label(climb > GROUND_SLOPE)  # the ground reaches the picture's bottom: a far wall that recedes does not
    ground = np.isin(ground, np.unique(ground[-h // 10 :])[1:])
    for _ in range(2):  # the curve through the ground's rows; then without ground pixels far off it
        use = [r for r in range(h) if ground[r].sum() >= 20]
        if not use:  # no ground found (a wall, a close-up): nothing to tie the rows to
            return np.full((h, w), np.nan), np.zeros((h, w), bool), np.inf
        xr = np.array([np.median(x[r][ground[r]]) for r in use])
        o = np.argsort(xr)
        xs = xr[o]
        ys = isotonic_regression(rows[use, 0][o], weights=ground[use].sum(1)[o].astype(float)).x
        g = np.where(x > xs[-1], ys[-1] + a * (x - xs[-1]), np.interp(x, xs, ys))
        g = np.where(
            x <= xs[0], np.nan, g
        )  # the farthest row's own value too: the sky leaks into it through the filters
        err = np.abs(g - rows)
        ground &= err <= max(3 * np.nanmedian(err[ground]), 1.0)
    return g, ground, float(np.median(err[ground]))


def estimate_rows(rgb, cache, metric=depthpro_cached):
    """The ground row per pixel (nan: beyond the ground) from DepthPro (or metric(rgb, cache)'s depth) and Depth Anything
    V2 Large (rows_from_models)."""
    pro = metric(rgb, cache)[0]
    da = dav2_cached(rgb, cache, DAV2_LARGE)
    return rows_from_models(
        1 / np.maximum(pro, 1e-6), da - da.min() + 1e-3 * np.ptp(da)
    )  # made positive, as in metric_depth.estimate()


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
    why = [
        m
        for bad, m in (
            (worst > ROWS_MAX_ERR, f"ground leftover {worst:.2f} rows > {ROWS_MAX_ERR}"),
            (share < ROWS_MIN_GROUND, f"ground {100 * share:.0f} % of the picture < {100 * ROWS_MIN_GROUND:.0f} %"),
        )
        if bad
    ]
    print(
        f"ground rows: ground {100 * share:.1f} % of the picture, median leftover "
        f"{err[0]} and {err[1]} rows" + (f"; not usable: {'; '.join(why)}" if why else "")
    )
    return g, {
        "recipe": ROWS_RECIPE,
        "scale": ROWS_SCALE,
        "rows_ok": not why,
        "reason": "; ".join(why),
        "leftover_rows": err,
        "ground_share": round(share, 3),
    }


def run(inputs, out, params, metric=depthpro_cached):
    """depth/rows.png (16 bits, high byte red, low byte green: row * ROWS_SCALE + 1, 0 beyond) and depth/rows.json.
    metric: another metric depth model in DepthPro's place (rows/depthpro2.py)."""
    plate = np.asarray(Image.open(f"{inputs['plate']}/plate.png").convert("RGB"))
    g, record = estimate_rows(plate, params.get("cache") or f"{out}/cache", metric)
    v = np.where(np.isnan(g), 0, np.clip(np.round(np.nan_to_num(g) * ROWS_SCALE) + 1, 1, 65535)).astype(np.uint32)
    os.makedirs(f"{out}/depth", exist_ok=True)
    Image.fromarray(np.stack([v >> 8, v & 255, np.zeros_like(v)], -1).astype(np.uint8)).save(f"{out}/depth/rows.png")
    json.dump(record, open(f"{out}/depth/rows.json", "w"))
