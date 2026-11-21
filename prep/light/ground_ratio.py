# Light stage, ground_ratio method: how the light changes over a prepared background video, frozen in light.json.
# inputs: {"plate": <folder with atlas.mp4, plate.png, plate.json>, "camera": <folder with camera.json>}   params: none
#   -> out/light.json (docs/CONTRACTS.md). The camera is used for the horizon only; no truth file is read.
# Per frame: the ground's gain per colour channel, relative to frame 0, in linear values (sRGB through a 2.2 power).
# The ground is the picture below the horizon; each pixel is divided by the clean plate and the median over the region
# is taken, so things that move (or grass in wind) do not pull it. A centred 5-frame mean smooths it (no lag, a step is
# spread over 2 frames either side), then it is divided by frame 0's. A curve that stays within STEADY of 1 is written as
# constant light (no frames).
# Splitting the gain into sun and sky is left to the page, which knows the shadow darkness the user set (web/README.md).
import json, subprocess

import numpy as np
from PIL import Image

VERSION = 1
STEADY = 0.03     # gains within 3% of 1 in every frame and channel: noise, written as constant light
WINDOW = 5        # frames in the centred mean
BELOW = 0.02      # rows this share of the height below the horizon are left out (the horizon is an estimate)
DARK = 0.01       # plate pixels darker than this (linear) are left out: their ratio is mostly noise


def lin(a):
    return (np.asarray(a, np.float64) / 255) ** 2.2


def atlas_frames(path, clip):
    """The background part (rows 0..height-1) of every atlas frame, one at a time."""
    W, H = clip["atlas"]["width"], clip["atlas"]["height"]
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         stdout=subprocess.PIPE)
    while chunk := p.stdout.read(W * H * 3):
        yield np.frombuffer(chunk, np.uint8).reshape(H, W, 3)[:clip["height"], :clip["width"]]
    assert p.wait() == 0, f"ffmpeg could not read {path}"


def ground_mask(plate, top):
    """Pixels from row top down whose plate is bright enough in every channel."""
    ok = (lin(plate) > DARK).all(axis=2)
    ok[:max(0, int(top))] = False
    return ok


def gains(frames, plate, mask):
    """N x 3: median over the masked pixels of frame / plate, per channel."""
    p = lin(plate)[mask]
    return np.array([np.median(lin(f)[mask] / p, axis=0) for f in frames])


def smooth(x, n=WINDOW):
    """Mean over n frames centred on each frame (fewer at the ends)."""
    return np.array([x[max(0, i - n // 2):i + n // 2 + 1].mean(axis=0) for i in range(len(x))])


def light(g):
    """light.json for the smoothed gains g (N x 3)."""
    if np.abs(g - 1).max() <= STEADY:
        return {"source": "estimated", "constant": True, "frames": []}
    return {"source": "estimated", "frames": [{"gain": [round(float(v), 5) for v in row]} for row in g]}


def run(inputs, out, params):
    folder = inputs["plate"]
    clip = json.load(open(f"{folder}/plate.json"))
    plate = np.asarray(Image.open(f"{folder}/plate.png").convert("RGB"))
    cam = json.load(open(f"{inputs['camera']}/camera.json"))["camera"]
    horizon = cam["cy"] - cam["f"] * np.tan(np.radians(cam["theta_deg"]))
    mask = ground_mask(plate, horizon + BELOW * clip["height"])
    g = smooth(gains(atlas_frames(f"{folder}/atlas.mp4", clip), plate, mask)) if mask.any() else np.ones((1, 3))
    g = g / g[0]  # after smoothing, so frame 0 is exactly 1, as the page assumes
    if not np.isfinite(g).all():  # a black frame 0 (a fade-in): no usable base
        print("warning: light could not be estimated (frame 0 is black); written as constant")
        g = np.ones((1, 3))
    if not mask.any():
        print("warning: no ground below the estimated horizon; light written as constant")
    result = light(g)
    json.dump(result, open(f"{out}/light.json", "w"))
    lo, hi = g.min(axis=0), g.max(axis=0)
    print(f"light: {len(g)} frames, ground from row {horizon + BELOW * clip['height']:.0f} ({mask.mean():.0%} of the "
          f"picture); gain r g b from {' '.join(f'{v:.3f}' for v in lo)} to {' '.join(f'{v:.3f}' for v in hi)}; "
          + ("constant (within 3%)" if result.get("constant") else "changing") + f" -> {out}/light.json")
