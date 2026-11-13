# The object's surface directions (normals) from its own pictures only, for relighting on the page (web/README.md).
# Run: prep/.venv/bin/python prep/normals.py <folder with object/> --method inflate|model [--no-smooth]
#   -> <folder>/object_normal_<method>_sheet.png, laid out like object_sheet.png, normals as n * 0.5 + 0.5 in world
#      coordinates (X right, Y up, Z away from the camera), alpha = the object's alpha.
# inflate: a rounded surface from the alpha alone (height from the distance to the mask's edge).
# model:   Depth Anything V2 (relative depth) on the colour pictures gives the shape; its unknown scale is set so the
#          height varies as much as inflate's, then normals from the slope and a mean over neighbouring frames.
# If the folder has the engine's object_normal/ (our rendered clips), the mean angle to it is printed; it is never read
# for the output.
import argparse, glob, json, os, sys

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter

from background import ROOT
from object import THREADS

DAV2_SMALL = "depth-anything/Depth-Anything-V2-Small-hf"  # relative depth, Apache 2.0

sys.path.insert(0, os.path.join(ROOT, "tools"))
from make_sheet import make_sheet

INSIDE = 127      # alpha above this is the object
INTERIOR = 3      # px from the mask's edge: only there are normals smoothed over time


def fill_outside(values, mask):
    """Each pixel outside the mask takes the value of the nearest pixel inside, so slopes do not jump at the edge."""
    _, (iy, ix) = distance_transform_edt(~mask, return_indices=True)
    return values[iy, ix]


def normals_from_height(height, mask, sigma):
    """Unit normals in card coordinates (X right, Y up, Z away from the camera) of the surface Z = -height(row, col),
    height in pixels towards the camera."""
    height = gaussian_filter(fill_outside(height, mask), sigma)
    gy, gx = np.gradient(height)  # per row (down) and per column
    n = np.stack([-gx, gy, -np.ones_like(gx)], -1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def inflated_height(mask):
    """The mask blown up like a balloon: a sphere's profile over the distance to the edge, R = the largest distance."""
    d = distance_transform_edt(mask)
    r = d.max()
    return np.sqrt(np.maximum(2 * r * d - d * d, 0))


def inflate(alpha):
    return normals_from_height(inflated_height(alpha > INSIDE), alpha > INSIDE, sigma=2)


def depth_model():
    """Depth Anything V2 Small from transformers (plain weights, no remote code): relative inverse depth, larger nearer."""
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    torch.set_num_threads(THREADS)
    proc = AutoImageProcessor.from_pretrained(DAV2_SMALL)
    model = AutoModelForDepthEstimation.from_pretrained(DAV2_SMALL).eval()

    def depth(rgb):
        with torch.no_grad():
            out = model(**proc(images=Image.fromarray(rgb), return_tensors="pt"))
        return proc.post_process_depth_estimation(out, target_sizes=[rgb.shape[:2]])[0]["predicted_depth"].numpy()
    return depth


def from_depth(disparity, alpha):
    """Normals from relative inverse depth: over the object it is taken as height towards the camera, scaled so its
    spread inside the mask equals the inflated surface's (the model does not know how deep the object is)."""
    mask = alpha > INSIDE
    height = disparity * inflated_height(mask)[mask].std() / disparity[mask].std()
    return normals_from_height(height, mask, sigma=2)


def smooth_in_time(normals, alphas):
    """Each interior pixel: the mean of its normal in the frame before, itself and the frame after (the loop wraps)."""
    out = []
    for t, n in enumerate(normals):
        mean = normals[t - 1] + n + normals[(t + 1) % len(normals)]
        mean /= np.linalg.norm(mean, axis=-1, keepdims=True)
        interior = (distance_transform_edt(alphas[t] > INSIDE) > INTERIOR)[..., None]
        out.append(np.where(interior, mean, n))
    return out


def to_world(n, theta_deg):
    """Card coordinates to world: the card faces the camera, which looks down by theta."""
    c, s = np.cos(np.radians(theta_deg)), np.sin(np.radians(theta_deg))
    x, y, z = n[..., 0], n[..., 1], n[..., 2]
    return np.stack([x, y * c - z * s, y * s + z * c], -1)


def angle(a, b, mask):
    """Mean angle in degrees between two normal fields inside the mask."""
    return float(np.degrees(np.arccos(np.clip((a * b).sum(-1)[mask], -1, 1))).mean())


def flicker(normals, alphas):
    """Mean angle between neighbouring frames' normals, on pixels inside both masks' interiors (the loop wraps)."""
    inner = [distance_transform_edt(a > INSIDE) > INTERIOR for a in alphas]
    return float(np.mean([angle(normals[t - 1], normals[t], inner[t - 1] & inner[t]) for t in range(len(normals))]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", help="a clip or prepared object folder with object/0000.png ... (straight alpha)")
    p.add_argument("--method", choices=["inflate", "model"], required=True)
    p.add_argument("--no-smooth", action="store_true", help="model: no smoothing over neighbouring frames")
    a = p.parse_args()
    clip = json.load(open(f"{a.folder}/clip.json"))
    frames = [np.asarray(Image.open(f).convert("RGBA")) for f in sorted(glob.glob(f"{a.folder}/object/[0-9]*.png"))]
    assert frames, f"no pictures in {a.folder}/object/"
    alphas = [f[..., 3] for f in frames]
    if a.method == "inflate":
        normals = [inflate(al) for al in alphas]
    else:
        depth = depth_model()
        # The model sees the object's colour over a plain mid-grey, as cut out of the video.
        grey = [(f[..., :3] * (f[..., 3:] / 255) + 128 * (1 - f[..., 3:] / 255)).astype(np.uint8) for f in frames]
        normals = [from_depth(depth(g), al) for g, al in zip(grey, alphas)]
        print(f"flicker (mean angle between neighbouring frames, interior): {flicker(normals, alphas):.2f} deg raw", end="")
        if not a.no_smooth:
            normals = smooth_in_time(normals, alphas)
            print(f", {flicker(normals, alphas):.2f} deg smoothed", end="")
        print()
    # shortcut: a prepared object has no camera, so its normals are taken as seen level (theta 0); a tilted object
    # video would need its tilt estimated like prep/background.py does for the background; upgrade when an object video
    # filmed from above (more than about 10 degrees down) is used.
    theta = clip.get("camera", {}).get("theta_deg", 0.0)
    normals = [to_world(n, theta) for n in normals]

    tiles = [np.dstack([np.round((n * 0.5 + 0.5) * 255).astype(np.uint8), al]) for n, al in zip(normals, alphas)]
    sheet, layout = make_sheet(tiles)
    assert layout == clip["object_sheet"], f"layout {layout} differs from object_sheet in clip.json"
    out = f"{a.folder}/object_normal_{a.method}_sheet.png"
    Image.fromarray(sheet).save(out)
    print(f"wrote {out}")

    truth = sorted(glob.glob(f"{a.folder}/object_normal/[0-9]*.png"))
    if truth:
        exact = [np.asarray(Image.open(f).convert("RGB")) / 255 * 2 - 1 for f in truth]
        flat = to_world(np.array([0.0, 0.0, -1.0]), theta)
        exact = [e / np.maximum(np.linalg.norm(e, axis=-1, keepdims=True), 1e-9) for e in exact]
        print(f"mean angle to the engine's normals: {np.mean([angle(n, e, al > INSIDE) for n, e, al in zip(normals, exact, alphas)]):.2f} deg; "
              f"flat card facing the camera: {np.mean([angle(flat, e, al > INSIDE) for e, al in zip(exact, alphas)]):.2f} deg; "
              f"engine flicker {flicker(exact, alphas):.2f} deg")


if __name__ == "__main__":
    main()
