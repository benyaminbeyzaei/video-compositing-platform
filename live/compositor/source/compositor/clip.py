"""The object clip, looked at once before it plays.

Step 1 sets the object's size from its ground position alone, so the object has to keep
one native size in its own video. Many clips do not: when the object moves toward or
away from its own camera it grows or shrinks while the clip plays, and that size change
would show in the result with no key pressed.

This module measures the height of the object's alpha in every frame of the clip and
returns, per frame, the factor that takes the object's own size change out (decision of
2026-11-14: rescale by the height of the mask). The factor is applied about the foot
anchor, before the matrix C of step 1 (overlay.make_canvas, size_factor).

The height is smoothed over time before it is used, for two reasons: a mask edge sits on
whole pixels, so the raw height jumps by a pixel at a time; and the height of a walking
figure rises and falls with every step, which is its pose and not its distance. Two
smoothers, chosen per clip:

    "keep"  for rigid objects: follows the instants where the object stops or turns
            without rounding them off
    "blur"  for walking figures: averages over the steps

Only numpy is needed here.
"""
import numpy as np

WINDOW_S = 0.5      # smoothing window in seconds
WALK_PX = 1.0       # a height that strays further than this from a smooth course is a pose change
EDGE_PX = 0.3       # spread of a height read off whole-pixel mask edges


def box(mask):
    """(x0, y0, x1, y1) of a boolean mask in continuous coordinates, or None if empty."""
    rows = np.nonzero(mask.any(axis=1))[0]
    if len(rows) == 0:
        return None
    cols = np.nonzero(mask.any(axis=0))[0]
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


def measure(masks):
    """Per frame of an iterable of boolean masks: the height of the alpha (nan when the
    object is absent) and whether its box is clear of the frame border (a box cut by the
    border does not show the object's full height)."""
    heights, clear = [], []
    for m in masks:
        b = box(m)
        if b is None:
            heights.append(np.nan)
            clear.append(False)
            continue
        h, w = m.shape
        heights.append(float(b[3] - b[1]))
        clear.append(bool(b[0] > 0 and b[1] > 0 and b[2] < w and b[3] < h))
    return np.array(heights), np.array(clear, dtype=bool)


def _line_at(x, y):
    """Value at x = 0 of the least-squares line through (x, y), and its mean squared residual."""
    if len(x) >= 3 and np.ptp(x) > 0:
        slope, value = np.polyfit(x, y, 1)
        return value, float(np.mean((y - (slope * x + value)) ** 2))
    return float(np.mean(y)), float(np.mean((y - np.mean(y)) ** 2))


def _fill(out):
    """Frames without a value take the value of the nearest frame that has one."""
    have = np.nonzero(np.isfinite(out))[0]
    missing = np.nonzero(~np.isfinite(out))[0]
    if len(have) and len(missing):
        out[missing] = out[have[np.abs(have[None, :] - missing[:, None]).argmin(axis=1)]]
    return out


def smooth_heights(heights, usable, fps, window_s=WINDOW_S, turns="keep"):
    """Smoothed height per frame, from straight lines fitted to the logarithm of the
    usable heights (a line follows a steady approach or retreat without lag).

    turns="blur"  one line per frame, over window_s centred on it. Near the two ends of
                  the clip, where the window would be cut short, it reaches twice as far
                  inward instead: a line through less than a full step of a walking
                  figure would follow the step.
    turns="keep"  that line blended with two one-sided lines (the window_s before the
                  frame, the window_s after it), each weighted by how well it fits. Where
                  the object stops or turns, the centred line straddles the bend and fits
                  badly, so the one-sided lines take over and the bend stays sharp.
    """
    if turns not in ("keep", "blur"):
        raise ValueError("turns must be 'keep' or 'blur'")
    heights = np.asarray(heights, dtype=np.float64)
    usable = np.asarray(usable, dtype=bool) & np.isfinite(heights) & (heights > 0)
    n = len(heights)
    out = np.full(n, np.nan)
    if not usable.any():
        return out
    half = max(1, int(round(0.5 * window_s * fps)))
    logh = np.where(usable, np.log(np.where(usable, heights, 1.0)), 0.0)
    idx = np.arange(n, dtype=np.float64)
    floor = (EDGE_PX / np.median(heights[usable])) ** 2
    spans = [(-half, half + 1, 4.0)]
    if turns == "keep":
        spans += [(-2 * half, 1, 1.0), (0, 2 * half + 1, 1.0)]
    for i in range(n):
        values, weights = [], []
        for lo, hi, prior in spans:
            a, b = max(0, i + lo), min(n, i + hi)
            if turns == "blur":
                if i + lo < 0:
                    b = min(n, 4 * half + 1)
                if i + hi > n:
                    a = max(0, n - 4 * half - 1)
            sel = usable[a:b]
            if sel.sum() < (1 if lo < 0 < hi - 1 else 4):
                continue
            value, mse = _line_at(idx[a:b][sel] - i, logh[a:b][sel])
            values.append(value)
            weights.append(prior / (mse + floor) ** 2)
        if values:
            out[i] = np.exp(np.average(values, weights=weights))
    return _fill(out)


def analyse(heights, usable, fps, window_s=WINDOW_S, turns="auto"):
    """Smoothed heights with the smoother chosen for the clip.

    turns="auto" keeps turns sharp unless the height strays from that smooth course by
    more than WALK_PX in a tenth of the frames. Whole-pixel mask edges cannot explain
    that, so the object changes its outline as it moves (a walking figure), and its
    steps are averaged out instead. On the stored takes the measure is at most 0.74 px
    for the bin and the car (84 clips) and at least 0.80 px for the pedestrian (36
    clips; 1.1 px and more once the figure is over 50 px tall).
    Returns dict(smooth, mode, stray_px).
    """
    heights = np.asarray(heights, dtype=np.float64)
    usable = np.asarray(usable, dtype=bool) & np.isfinite(heights) & (heights > 0)
    if turns in ("keep", "blur"):
        return dict(smooth=smooth_heights(heights, usable, fps, window_s, turns), mode=turns, stray_px=float("nan"))
    if turns != "auto":
        raise ValueError("turns must be 'auto', 'keep' or 'blur'")
    keep = smooth_heights(heights, usable, fps, window_s, "keep")
    if not usable.any():
        return dict(smooth=keep, mode="keep", stray_px=float("nan"))
    stray = float(np.percentile(np.abs(heights[usable] - keep[usable]), 90))
    if stray <= WALK_PX:
        return dict(smooth=keep, mode="keep", stray_px=stray)
    return dict(smooth=smooth_heights(heights, usable, fps, window_s, "blur"), mode="blur", stray_px=stray)


def size_factors(heights, usable, fps, window_s=WINDOW_S, turns="auto", ref=0):
    """Per frame: the factor that brings the object to the size it has in the reference
    frame, k[n] = smoothed height at ref / smoothed height at n. All ones when the clip
    has no usable height at all."""
    smooth = analyse(heights, usable, fps, window_s, turns)["smooth"]
    if not np.isfinite(smooth).any():
        return np.ones(len(smooth))
    return smooth[ref] / smooth
