# The metric depth of a plate tied to the flat ground the camera sees, and the camera geometry, shared by the shadow,
# gbuffer and depth stages (none of them imports another stage).
# Monocular depth has an unknown scale and offset (and squeezes far things nearer), so it is tied to the ground the camera
# predicts, zc_ground = h / (q cos theta + sin theta) (render/README.md). Method "agree" (the default, chosen by
# plan 021, prep/README.md): Apple DepthPro (the camera stage has already run it on the plate) and Depth Anything
# V2 Large (relative), each mapped to 1/zc by a monotone curve through the ground's rows, then their mean 1/zc. Method
# "agree2" (plan 030, untested): "agree" with Apple's Depth Pro 2 in DepthPro's place. Method
# "fit" (plan 012): Depth Anything V2 Metric Outdoor Base, 1/zc = a / d + b over the lower 40 % of the picture. The camera
# is camera.json's, with f and theta_deg from the saved set-up (prep/run.py passes the video's, else web/clips/<page name>.json).
import json, os

import numpy as np
from scipy.ndimage import median_filter
from scipy.optimize import isotonic_regression

from models import DAV2_LARGE, DEPTHPRO2, ROOT, dav2_cached, depthpro2_cached, depthpro_cached

GROUND = 0.4  # the lower 40% of the picture is taken as ground


def ground_zc(cam, h, w):
    """zc of the flat ground seen through each pixel centre; inf above the horizon."""
    q = (np.arange(h)[:, None] + 0.5 - cam["cy"]) / cam["f"]
    t = np.radians(cam["theta_deg"])
    down = q * np.cos(t) + np.sin(t)
    return np.broadcast_to(np.where(down > 0, cam["h"] / np.maximum(down, 1e-12), np.inf), (h, w))


def camera(folder, page_name, setup=None):
    """camera.json's camera (a rendered clip: clip.json's), with f and theta_deg from the saved set-up: setup when given
    (prep/run.py, from data/inputs/<video>.json), else "setup" in web/clips/<page_name>.json. The page's correction wins."""
    path = f"{folder}/camera.json" if os.path.exists(f"{folder}/camera.json") else f"{folder}/clip.json"
    cam = json.load(open(path))["camera"]
    settings = os.path.join(ROOT, "web", "clips", f"{page_name}.json")
    if setup is None and os.path.exists(settings):
        setup = json.load(open(settings)).get("setup", {})
    cam.update({k: v for k, v in (setup or {}).items() if k in ("f", "theta_deg")})
    return cam


GROUND_TOL = 0.05  # share of zc: wider than the page's occlusion band, monocular depth is soft
GROUND_SLOPE = 0.35  # tuned on park-v1 against the exact depth's ground


def ground_mask(zc, cam):
    """Pixels that look like the flat ground: below the horizon, and zc within GROUND_TOL of the flat ground's, or 1/zc
    rising up the picture at least GROUND_SLOPE times as fast as the flat ground's (monocular depth squeezes far ground
    nearer, but it still recedes; a standing thing does not)."""
    zg = ground_zc(cam, *zc.shape)
    inv = median_filter(1 / zc, size=5)  # median of 1/zc: sky (1/zc = 0) stays sky
    slope = median_filter(np.gradient(inv, axis=0), size=5) * cam["f"] * cam["h"] / np.cos(np.radians(cam["theta_deg"]))
    return np.isfinite(zg) & ((np.abs(zc - zg) < GROUND_TOL * zg) | (slope > GROUND_SLOPE))


METHOD = "agree"  # the default method
VERSION = 1  # one more each time a method's output changes: recorded beside the output, part of the store key


def recipe(method=METHOD):
    """The method and version an output was made with, stored beside it."""
    return {"method": method, "version": VERSION}


def made_with(cam):
    """The camera values an output was made with, stored beside it."""
    return {k: cam[k] for k in ("f", "theta_deg", "h")}


def fit(inv_model, inv_ground):
    """a, b of inv_ground = a * inv_model + b on the ground rows away from depth edges, refitted without outliers."""
    h, w = inv_model.shape
    gy, gx = np.gradient(np.log(inv_model))
    calm = np.hypot(gx, gy) < 3 * np.median(np.hypot(gx, gy))  # strong depth edges: an object's outline
    ok = np.zeros((h, w), bool)
    ok[int(h * (1 - GROUND)) :] = True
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
    y = np.where(x < xs[0], ys[0] + a * (x - xs[0]), y)  # further than the furthest
    return 1 / np.maximum(y, 1e-10)  # 1/zc <= 0: infinitely far


def estimate(rgb, cam, cache, method=METHOD, size=DEPTHPRO2):
    """zc of the picture by the method; prints the ground's leftover error. cache: the folder for the model's output.
    size: Depth Pro 2's, for method agree2."""
    if method == "fit":
        x = 1 / np.maximum(dav2_cached(rgb, cache), 1e-6)
        a, b, err, share = fit(x, 1 / ground_zc(cam, *rgb.shape[:2]))
        print(
            f"fit 1/zc = {a:.5g} / d + {b:.5g} on {100 * share:.1f} % of the picture; "
            f"ground zc median error after the fit {100 * err:.2f} %"
        )
        return 1 / np.maximum(a * x + b, 1e-10)  # 1/zc <= 0: infinitely far (sky beyond the fitted range)
    pro = (depthpro2_cached(rgb, cache, size) if method == "agree2" else depthpro_cached(rgb, cache))[
        0
    ]  # the camera stage's
    da = dav2_cached(rgb, cache, DAV2_LARGE)
    inv = [
        1 / monotone(1 / np.maximum(pro, 1e-6), cam),
        1 / monotone(da - da.min() + 1e-3 * np.ptp(da), cam),
    ]  # made positive (the sky is negative); offset absorbed
    zc = 1 / np.maximum(np.mean(inv, 0), 1e-10)
    zg = ground_zc(cam, *zc.shape)
    g = ground_mask(zc, cam)
    print(
        f"{'Depth Pro 2' if method == 'agree2' else 'DepthPro'} and Depth Anything V2 Large, monotone remap, mean 1/zc; ground ({100 * g.mean():.1f} % of the "
        f"picture) zc median error {100 * np.median(np.abs(zc[g] / zg[g] - 1)):.2f} %"
    )
    return zc


def world_points(zc, cam):
    """Each pixel centre's world point (X right, Y up, Z forward; camera at (0, h, 0) tilted down by theta)."""
    h, w = zc.shape
    v, u = np.mgrid[:h, :w] + 0.5
    x, y = (u - cam["cx"]) * zc / cam["f"], (cam["cy"] - v) * zc / cam["f"]  # camera space, y up
    t = np.radians(cam["theta_deg"])
    return np.stack([x, cam["h"] + y * np.cos(t) - zc * np.sin(t), y * np.sin(t) + zc * np.cos(t)], -1)
