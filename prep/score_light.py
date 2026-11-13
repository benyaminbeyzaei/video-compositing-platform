# Scores a prepared background's light.json against a rendered clip's true light.json (only for our rendered clips).
# The page's rule turns the ground gain G into a sun strength: with the shadow ratio r (sRGB) the sun-to-sky part is
# q = 1/r^2.2 - 1 and k = (G (1 + q) - 1) / q per channel; here r is the clip's measured web/clips/<clip>.json.
# Prints the largest and mean difference to the true sun_strength (mean over the channels) and the lag in frames
# (the shift of the estimate that best matches the truth; positive: the estimate is late).
# With capture folders (tools/capture.mjs output) it also prints, per folder, the object-box error against the clip's
# reference over all frames and over frames 60 to 90, and the extra flicker (tools/measure.py's definitions).
# Run: prep/.venv/bin/python prep/score_light.py <prepared name> <clip> [capture folder ...]
import json, os, sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from measure import load_frames, mad, object_boxes  # noqa: E402


def sun_strength(gain, ratio):
    q = 1 / np.asarray(ratio) ** 2.2 - 1
    return ((np.asarray(gain) * (1 + q) - 1) / q).mean(axis=1)


def lag(est, true, most=10):
    a, b = est - est.mean(), true - true.mean()
    err = {s: np.mean((np.roll(a, -s) - b)[most:-most] ** 2) for s in range(-most, most + 1)}
    return min(err, key=err.get)


if __name__ == "__main__":
    name, clip = sys.argv[1:3]
    est = json.load(open(f"{ROOT}/data/prepared/{name}/light.json"))
    true = np.array([f["sun_strength"] for f in json.load(open(f"{ROOT}/data/clips/{clip}/light.json"))["frames"]])
    gain = [f["gain"] for f in est["frames"]] or np.ones((len(true), 3))
    k = sun_strength(gain, json.load(open(f"{ROOT}/web/clips/{clip}.json"))["shadow"])
    d = np.abs(k - true)
    print(f"{name} against {clip}: largest difference {d.max():.4f} at frame {d.argmax()} (estimated {k[d.argmax()]:.4f}, "
          f"true {true[d.argmax()]:.4f}); mean {d.mean():.4f}; lag {lag(k, true) if true.std() > 0 else 'n/a'} frames"
          + ("; constant" if est.get("constant") else ""))
    ref = load_frames(f"{ROOT}/data/clips/{clip}/reference") if sys.argv[3:] else None
    boxes = object_boxes(f"{ROOT}/data/clips/{clip}/track.json", *ref.shape[:3]) if sys.argv[3:] else None
    for folder in sys.argv[3:]:
        out = load_frames(folder)
        box = np.array([mad(out[i], ref[i], b) for i, b in enumerate(boxes)])
        flicker = np.mean([mad(out[t], out[t - 1], boxes[t]) - mad(ref[t], ref[t - 1], boxes[t]) for t in range(1, len(ref))])
        print(f"  {folder}: box {box.mean():.3f}, frames 60-90 {box[60:91].mean():.3f}, extra flicker {flicker:.3f}")
