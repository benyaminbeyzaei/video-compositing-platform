# Scores the shadow stage (prep/shadow/scene.py) on our rendered stills with a known sun: the five park-sunturn-v1 stills (the park with the sun
# turned 0 to 60 deg) and the five depth-test-v1 scenes, each treated as a plain picture: the tool reads the picture, the
# ground rows and the metric depth made from the depth models' cached outputs (data/prepared/p021-depth-test/), and a
# camera (the true one). Prints one table row per still; with --masks also writes each mask over the picture to data/out/p025/.
# The park-sunturn-v1 stills reuse the park-v1 scene's model outputs: the same scene and camera (still 0 is the park-v1
# still, pixel for pixel), only the sun differs.
# still_scores() and run_score(folder, clip) return the numbers (tools/evaluate.py).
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


def still_scores(masks=False):
    """One dict per still: the true sun, both estimates, the chosen one's errors (compass and height, degrees) and the
    darkness, with its error (mean over r, g, b) where the truth is measured (the park still, 0 deg)."""
    for name, path, scene, true in stills():
        rgb = np.asarray(Image.open(path).convert("RGB")).astype(float)
        cam = json.load(open(f"{CLIPS}/depth-test-v1/{scene}/clip.json"))["camera"]
        xs = model_inputs(scene)
        rows, _ = rows_from_models(*xs)
        zc = 1 / np.maximum(np.mean([1 / monotone(x, cam) for x in xs], 0), 1e-10)
        f, mask = analyse(rgb, rows, zc, cam)
        if masks:
            os.makedirs(f"{ROOT}/data/out/p025", exist_ok=True)
            Image.fromarray(outline(rgb, mask)).save(f"{ROOT}/data/out/p025/mask-{name.replace(' ', '-')}.png")
        yield {"still": name, "true": sun_angles(true), "fields": f, **sun_errors(f["sun"], true),
               "darkness_error": float(np.abs(np.subtract(f["shadow"], TRUE_SHADOW)).mean()) if name == "park-sunturn 0 deg" else None}


def sun_errors(sun, true):
    """Compass and height error in degrees of an estimated sun vector against the true one; None without an estimate."""
    if sun is None:
        return {"compass_error": None, "height_error": None}
    (az, el), (taz, tel) = sun_angles(sun), sun_angles(true)
    return {"compass_error": angle_diff(az, taz), "height_error": el - tel}


def run_score(folder, clip):
    """A prepared background's sun and darkness (its clip.json) against rendered clip's true sun and measured darkness."""
    est, true = json.load(open(f"{folder}/clip.json")), json.load(open(f"{CLIPS}/{clip}/clip.json"))
    measured = json.load(open(f"{ROOT}/web/clips/{clip}.json")).get("shadow")
    return {**sun_errors(est.get("sun") if est.get("sun_source") == "estimated" else None, true["sun"]),
            "darkness_error": float(np.abs(np.subtract(est["shadow"], measured)).mean()) if measured else None}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--masks", action="store_true")
    a = p.parse_args()
    print("| still | true compass / height | march: compass / height, match, peak | error compass / height | base cue: compass / "
          "height | its error | chosen | darkness r g b |")
    print("|---|---|---|---|---|---|---|---|")
    for r in still_scores(a.masks):
        f, (taz, tel) = r["fields"], r["true"]
        e = f["sun_estimates"]
        m, b = e.get("march"), e.get("base")
        cells = [r["still"], f"{taz:.1f} / {tel:.1f}"]
        cells += [f"{m['azimuth']:.0f} / {m['elevation']:.0f}, {m['match']:.2f}, {m['peak']:.2f}" if m else "none",
                  f"{angle_diff(m['azimuth'], taz):.1f} / {m['elevation'] - tel:+.1f}" if m else ""]
        cells += [f"{b['azimuth']:.0f} / {b['elevation']:.0f}" if b else "none",
                  f"{angle_diff(b['azimuth'], taz):.1f} / {b['elevation'] - tel:+.1f}" if b else ""]
        cells += [e["chosen"] + ("" if f["sun"] is None else f", {f['sun_confidence']}"),
                  " ".join(f"{x:.3f}" for x in f["shadow"]) + ("" if f["shadow_source"] == "estimated" else " (default)")]
        print("| " + " | ".join(cells) + " |", flush=True)
    print(f"true darkness of the park (web/clips/park-v1.json): {TRUE_SHADOW}")


if __name__ == "__main__":
    main()
