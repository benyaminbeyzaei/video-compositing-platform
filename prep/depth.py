# Depth of a prepared background for occlusion on the page: Depth Anything V2 on plate.png, its scale and offset fitted
# so that the ground agrees with the camera, written as the depth PNG of tools/make_depth_png.py.
# Run: prep/.venv/bin/python prep/depth.py <prepared name> <page name>
#   -> data/prepared/<prepared name>/depth/0000.png, depth/0000.json (the camera it was made with) and {"depth": ...} in
#      web/clips/<page name>.json
# Monocular depth has an unknown scale and offset, so over ground pixels (lower 40 % of the picture, away from depth
# edges) fit 1/zc_ground = a / d_model + b, zc_ground from the camera (render/README.md): zc = h / (q cos theta + sin theta).
# The camera is the one in clip.json with f and theta_deg from "setup" in web/clips/<page name>.json, if saved.
import argparse, json, os, sys

import numpy as np
from PIL import Image

from background import GROUND, ROOT, dav2_cached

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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name", help="folder in data/prepared/ with plate.png and clip.json")
    p.add_argument("page_name", help="the background's name in web/clips.json (the scale goes into web/clips/<it>.json)")
    a = p.parse_args()
    folder = os.path.join(ROOT, "data", "prepared", a.name)
    plate = np.asarray(Image.open(f"{folder}/plate.png").convert("RGB"))
    cam = camera(folder, a.page_name)
    h, w = plate.shape[:2]
    inv_model = 1 / np.maximum(dav2_cached(plate, f"{folder}/cache"), 1e-6)
    ka, kb, err, share = fit(inv_model, 1 / ground_zc(cam, h, w))
    print(f"fit 1/zc = {ka:.5g} / d + {kb:.5g} on {100 * share:.1f} % of the picture; "
          f"ground zc median error after the fit {100 * err:.2f} %")
    inv = np.maximum(ka * inv_model + kb, 0)  # 0: infinitely far (sky beyond the fitted range)
    os.chdir(ROOT)  # write_depth_png writes web/clips/<page name>.json relative to the repository root
    write_depth_png(1 / np.maximum(inv, 1e-10), f"{folder}/depth/0000.png", a.page_name)
    json.dump({"camera": made_with(cam)}, open(f"{folder}/depth/0000.json", "w"))


if __name__ == "__main__":
    main()
