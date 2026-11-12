# Scores the estimated camera in data/prepared/<name>/clip.json against the truth in data/clips/<name>/.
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


def score(name):
    est = json.load(open(f"{ROOT}/data/prepared/{name}/clip.json"))
    true = json.load(open(f"{ROOT}/data/clips/{name}/clip.json"))
    track = json.load(open(f"{ROOT}/data/clips/{name}/track.json"))["frames"]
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
        "foot_mean_px": float(np.mean(foot_err)), "foot_max_px": float(np.max(foot_err)),
        "height_mean_pct": float(np.mean(height_err)), "height_max_pct": float(np.max(height_err)),
    }, est["estimates"], horizon(t)


def main():
    for name in sys.argv[1:]:
        s, estimates, true_vh = score(name)
        print(f"{name}  (true horizon row {true_vh:.1f})")
        for k, v in estimates.items():
            print(f"  estimate {k:15s} " + "  ".join(f"{q}={x:.4g}" for q, x in v.items()))
        print(f"  horizon row error   {s['horizon_px']:+.1f} px")
        print(f"  f error             {s['f_pct']:+.1f} %")
        print(f"  theta error         {s['theta_deg']:+.2f} deg")
        print(f"  h ratio (est/true)  {s['h_ratio']:.3f}")
        print(f"  foot pixel error    mean {s['foot_mean_px']:.1f} px, max {s['foot_max_px']:.1f} px")
        print(f"  object height error mean {s['height_mean_pct']:.1f} %, max {s['height_max_pct']:.1f} %")


if __name__ == "__main__":
    main()
