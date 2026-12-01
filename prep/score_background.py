# Scores the estimated camera in data/prepared/<name>/clip.json against the truth in data/clips/<clip>/, where <clip> is
# the name of the prepared video without its extension (data/prepared/inputs/lawn-v1.mp4 -> lawn-v1). One line per name.
# score(folder, clip) scores any folder with a clip.json (tools/evaluate.py scores a run with it).
# Run: prep/.venv/bin/python prep/score_background.py <name> [<name> ...]
# Absolute scale cannot be seen in a video, so h is scored as the ratio h_est / h_true, and the true ground
# positions and object height are multiplied by that ratio before projecting with the estimated camera.
import json, math, os, sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def project(cam, x, y, z):
    t = math.radians(cam["theta_deg"])
    yc = (cam["h"] - y) * math.cos(t) - z * math.sin(t)
    zc = (cam["h"] - y) * math.sin(t) + z * math.cos(t)
    return cam["cx"] + cam["f"] * x / zc, cam["cy"] + cam["f"] * yc / zc


def horizon(cam):
    return cam["cy"] - cam["f"] * math.tan(math.radians(cam["theta_deg"]))


def truth_of(name):
    """The rendered clip a prepared folder's video came from, else the prepared name."""
    clip = os.path.splitext(json.load(open(f"{ROOT}/data/prepared/{name}/clip.json"))["source"])[0]
    return clip if os.path.isdir(f"{ROOT}/data/clips/{clip}") else name


def score(folder, clip):
    est = json.load(open(f"{folder}/clip.json"))
    true = json.load(open(f"{ROOT}/data/clips/{clip}/clip.json"))
    track = json.load(open(f"{ROOT}/data/clips/{clip}/track.json"))["frames"]
    assert (est["width"], est["height"]) == (true["width"], true["height"]), "prepared size differs from the truth"
    e, t = est["camera"], true["camera"]
    r = e["h"] / t["h"]
    foot_err, height_err = [], []
    for fr in track:
        fu, fv = project(e, fr["x"] * r, 0, fr["z"] * r)
        _, hv = project(e, fr["x"] * r, true["object_height"] * r, fr["z"] * r)
        foot_err.append(math.dist((fu, fv), fr["foot"]))
        true_px = fr["foot"][1] - fr["head"][1]
        height_err.append(abs((fv - hv) / true_px - 1) * 100)
    return {
        "horizon_px": horizon(e) - horizon(t),
        "f_pct": (e["f"] / t["f"] - 1) * 100,
        "theta_deg": e["theta_deg"] - t["theta_deg"],
        "h_ratio": r,
        "foot_mean_px": float(np.mean(foot_err)),
        "foot_max_px": float(np.max(foot_err)),
        "height_mean_pct": float(np.mean(height_err)),
        "height_max_pct": float(np.max(height_err)),
        "confidence": est.get("confidence", "-"),
    }


def main():
    # walk: how far the projected walk lands from the true foot pixel (plan 013's foot error), mean and max over the frames
    print(
        f"{'name':24s} {'horizon':>8s} {'f':>7s} {'theta':>7s} {'h ratio':>7s} {'height':>7s} {'walk mean/max':>14s}  confidence"
    )
    for name in sys.argv[1:]:
        s = score(f"{ROOT}/data/prepared/{name}", truth_of(name))
        print(
            f"{name:24s} {s['horizon_px']:+7.1f}px {s['f_pct']:+6.1f}% {s['theta_deg']:+6.2f}d {s['h_ratio']:7.3f} "
            f"{s['height_mean_pct']:6.1f}% {s['foot_mean_px']:6.1f}/{s['foot_max_px']:5.1f}px  {s['confidence']}"
        )


if __name__ == "__main__":
    main()
