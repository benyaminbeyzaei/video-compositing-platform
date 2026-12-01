# Normals stage: the object's surface directions from its own pictures only, for relighting on the page
# (web/README.md). The methods inflate.py and model.py differ only in how a frame's normals are found; write() is shared.
# inputs: {"matte": <folder with object/0000.png ... (straight alpha) and matte.json (a rendered clip: clip.json)>}
# params: model method: {"smooth": true (a mean over neighbouring frames)}
#   -> out/object_normal_<method>_sheet.png, laid out like object_sheet.png, normals as n * 0.5 + 0.5 in world
#      coordinates (X right, Y up, Z away from the camera), alpha = the object's alpha (docs/CONTRACTS.md).
# If the matte folder has the engine's object_normal/ (our rendered clips), the mean angle to it is printed; it is never
# read for the output.
import glob, json, os, sys

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter

from contract import ContractError, picture, read_json
from models import ROOT

sys.path.insert(0, os.path.join(ROOT, "tools"))
from make_sheet import make_sheet

INSIDE = 127  # alpha above this is the object
INTERIOR = 3  # px from the mask's edge: only there are normals smoothed over time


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


def matte_record(folder):
    """matte.json of a prepared object; a rendered clip has its clip.json instead."""
    return json.load(open(f"{folder}/matte.json" if os.path.exists(f"{folder}/matte.json") else f"{folder}/clip.json"))


def read_frames(folder):
    """The object's frames as RGBA arrays."""
    frames = [np.asarray(Image.open(f).convert("RGBA")) for f in sorted(glob.glob(f"{folder}/object/[0-9]*.png"))]
    assert frames, f"no pictures in {folder}/object/"
    return frames


def write(inputs, out, method, normals, alphas):
    """Turns card normals to world normals and writes them as a sheet laid out like object_sheet.png."""
    folder = inputs["matte"]
    clip = matte_record(folder)
    # shortcut: a prepared object has no camera, so its normals are taken as seen level (theta 0); a tilted object
    # video would need its tilt estimated like the camera stage does for the background; upgrade when an object video
    # filmed from above (more than about 10 degrees down) is used.
    theta = clip.get("camera", {}).get("theta_deg", 0.0)
    normals = [to_world(n, theta) for n in normals]

    tiles = [np.dstack([np.round((n * 0.5 + 0.5) * 255).astype(np.uint8), al]) for n, al in zip(normals, alphas)]
    sheet, layout = make_sheet(tiles)
    assert layout == clip["object_sheet"], f"layout {layout} differs from object_sheet in {folder}"
    path = f"{out}/object_normal_{method}_sheet.png"
    Image.fromarray(sheet).save(path)
    print(f"wrote {path}")

    truth = sorted(glob.glob(f"{folder}/object_normal/[0-9]*.png"))
    if truth:
        exact = [np.asarray(Image.open(f).convert("RGB")) / 255 * 2 - 1 for f in truth]
        flat = to_world(np.array([0.0, 0.0, -1.0]), theta)
        exact = [e / np.maximum(np.linalg.norm(e, axis=-1, keepdims=True), 1e-9) for e in exact]
        print(
            f"mean angle to the engine's normals: {np.mean([angle(n, e, al > INSIDE) for n, e, al in zip(normals, exact, alphas)]):.2f} deg; "
            f"flat card facing the camera: {np.mean([angle(flat, e, al > INSIDE) for e, al in zip(exact, alphas)]):.2f} deg; "
            f"engine flicker {flicker(exact, alphas):.2f} deg"
        )


def check(folder):
    sheets = glob.glob(f"{folder}/object_normal_*_sheet.png")
    if not sheets:
        raise ContractError(f"{folder}/object_normal_<method>_sheet.png is missing")
    layout = (
        read_json(folder, "matte.json", ["object_sheet"])["object_sheet"]
        if os.path.exists(f"{folder}/matte.json")
        else None
    )
    for path in sheets:
        size = (layout["columns"] * layout["tile"], layout["rows"] * layout["tile"]) if layout else None
        picture(folder, os.path.basename(path), "RGBA", size)
