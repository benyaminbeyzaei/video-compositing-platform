# Scores the shadow stage (prep/shadow/scene.py) on our rendered stills with a known sun: the five park-sunturn-v1 stills (the park with the sun
# turned 0 to 60 deg) and the five depth-test-v1 scenes, each treated as a plain picture: the tool reads the picture, the
# ground rows and the metric depth made from the depth models' cached outputs (data/prepared/p021-depth-test/), and a
# camera (the true one). Prints one table row per still; with --masks also writes each mask over the picture to data/out/p025/.
# The park-sunturn-v1 stills reuse the park-v1 scene's model outputs: the same scene and camera (still 0 is the park-v1
# still, pixel for pixel), only the sun differs.
# Run: prep/.venv/bin/python prep/score_shadow.py [--masks]
import argparse, json, os

import numpy as np
from PIL import Image

from metric_depth import monotone
from models import ROOT
from rows.depth_models import rows_from_models
from shadow.scene import analyse, angle_diff, sun_angles

CLIPS, CACHE = f"{ROOT}/data/clips", f"{ROOT}/data/prepared/p021-depth-test"
SCENES = ["park-v1", "two-trunks", "bench-box", "pole-bush", "low-wide"]
TRUE_SHADOW = json.load(open(f"{ROOT}/web/clips/park-v1.json"))["shadow"]  # measured from the park's reference render


def model_inputs(scene):
    """DepthPro's and Depth Anything V2 Large's outputs as values growing with 1/zc, as prep/metric_depth.py makes them."""
    pro = np.load(f"{CACHE}/{scene}/depthpro.npz")["d"].astype(np.float64)
    da = np.load(f"{CACHE}/{scene}/dav2-large.npz")["d"].astype(np.float64)
    return 1 / np.maximum(pro, 1e-6), da - da.min() + 1e-3 * np.ptp(da)


def stills():
    sunturn = json.load(open(f"{CLIPS}/park-sunturn-v1/light.json"))["frames"]
    for i, f in enumerate(sunturn):
        yield f"park-sunturn {15 * i} deg", f"{CLIPS}/park-sunturn-v1/background/{i:04d}.png", "park-v1", f["sun"]
    for s in SCENES[1:]:
        yield s, f"{CLIPS}/depth-test-v1/{s}/background/0000.png", s, json.load(open(f"{CLIPS}/depth-test-v1/{s}/clip.json"))["sun"]


def outline(rgb, mask):
    from scipy.ndimage import binary_erosion
    out = rgb.astype(np.uint8).copy()
    out[mask & ~binary_erosion(mask, iterations=2)] = [255, 0, 255]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--masks", action="store_true")
    a = p.parse_args()
    print("| still | true compass / height | march: compass / height, match, peak | error compass / height | base cue: compass / "
          "height | its error | chosen | darkness r g b |")
    print("|---|---|---|---|---|---|---|---|")
    for name, path, scene, true in stills():
        rgb = np.asarray(Image.open(path).convert("RGB")).astype(float)
        cam = json.load(open(f"{CLIPS}/depth-test-v1/{scene}/clip.json"))["camera"]
        xs = model_inputs(scene)
        rows, _ = rows_from_models(*xs)
        zc = 1 / np.maximum(np.mean([1 / monotone(x, cam) for x in xs], 0), 1e-10)
        f, mask = analyse(rgb, rows, zc, cam)
        taz, tel = sun_angles(true)
        e = f["sun_estimates"]
        m, b = e.get("march"), e.get("base")
        cells = [name, f"{taz:.1f} / {tel:.1f}"]
        cells += [f"{m['azimuth']:.0f} / {m['elevation']:.0f}, {m['match']:.2f}, {m['peak']:.2f}" if m else "none",
                  f"{angle_diff(m['azimuth'], taz):.1f} / {m['elevation'] - tel:+.1f}" if m else ""]
        cells += [f"{b['azimuth']:.0f} / {b['elevation']:.0f}" if b else "none",
                  f"{angle_diff(b['azimuth'], taz):.1f} / {b['elevation'] - tel:+.1f}" if b else ""]
        cells += [e["chosen"] + ("" if f["sun"] is None else f", {f['sun_confidence']}"),
                  " ".join(f"{r:.3f}" for r in f["shadow"]) + ("" if f["shadow_source"] == "estimated" else " (default)")]
        print("| " + " | ".join(cells) + " |", flush=True)
        if a.masks:
            os.makedirs(f"{ROOT}/data/out/p025", exist_ok=True)
            Image.fromarray(outline(rgb, mask)).save(f"{ROOT}/data/out/p025/mask-{name.replace(' ', '-')}.png")
    print(f"true darkness of the park (web/clips/park-v1.json): {TRUE_SHADOW}")


if __name__ == "__main__":
    main()
