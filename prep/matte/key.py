# Matte stage, key method: alpha from the colour distance to the plain backdrop, which is fitted per colour channel.
import numpy as np
from scipy import ndimage

from matte import write

VERSION = 1
KEY_LO, KEY_HI = 10, 60      # colour distance (0-255) at which the key's alpha starts and reaches 1
SHADOW_R = (0.38, 1.0)       # brightness ratios to the backdrop that may be shadow; darker is a dark object part
TONE_LO, TONE_HI = 0.13, 0.22  # the same for the colour-tone distance (relative) in that brightness range


def backdrop(frames):
    """The plain backdrop behind the object: on the per-pixel median over time, a quadratic surface per colour
    channel, fitted separately above and below the wall-floor edge, refitted without the outliers (object, shadow)."""
    med = np.median(frames, 0).astype(np.float32)
    h, w = med.shape[:2]
    edge = int(np.abs(np.diff(med[:, : w // 8].mean((1, 2)))).argmax()) + 1  # the strongest row change at the left
    y, x = np.mgrid[0:h, 0:w] / max(h, w)
    terms = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)
    out = np.empty_like(med)
    row = np.mgrid[0:h, 0:w][0]
    for region in row < edge, row >= edge:
        X, Y = terms[region], med[region]
        keep = np.ones(len(Y), bool)
        for _ in range(4):
            coef = np.linalg.lstsq(X[keep], Y[keep], rcond=None)[0]
            res = np.abs(Y - X @ coef).max(1)
            keep = res < max(3 * np.median(res), 2)
        out[region] = X @ coef
    return out


def key_alpha(frames, back):
    """Alpha from the colour distance to the backdrop. A pixel darker than the backdrop with the backdrop's colour
    tone is taken as shadow: only its distance to the darkened backdrop counts. Holes inside the mask are filled."""
    f = frames.astype(np.float32)
    r = f.mean(-1) / back.mean(-1)
    full = np.abs(f - back).max(-1)
    tone = np.abs(f / (r[..., None] * back) - 1).max(-1)
    a = np.where((r > SHADOW_R[0]) & (r < SHADOW_R[1]), (tone - TONE_LO) / (TONE_HI - TONE_LO),
                 (full - KEY_LO) / (KEY_HI - KEY_LO)).clip(0, 1)
    for t in range(len(a)):
        solid = ndimage.binary_fill_holes(a[t] > 0.5)
        a[t] = np.maximum(a[t], solid)
        a[t][~ndimage.binary_dilation(largest_part(solid), iterations=3)] = 0  # specks away from the object
    return a


def largest_part(mask):
    lab, n = ndimage.label(mask)
    return lab == (np.bincount(lab.ravel())[1:].argmax() + 1) if n else mask


def run(inputs, out, params):
    write(inputs, out, params, "key", lambda f: key_alpha(f, backdrop(f)))
