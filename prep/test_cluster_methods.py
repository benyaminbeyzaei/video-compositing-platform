# Checks the methods that run only on the cluster (MoGe-2, GeoCalib, Depth Pro 2) without their models: each model call
# is replaced by made-up outputs of a flat ground seen by a known camera, and the method must give that camera back and
# pass its stage's contract. The model calls themselves are not tested here (they are not installed on this laptop).
# Run: prep/.venv/bin/python prep/test_cluster_methods.py   (prints ok)
import json, math, os, sys, tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models, stage
from camera import geocalib

W, H = 640, 360
CAM = {"f": 800.0, "cx": W / 2, "cy": H / 2, "h": 1.6, "theta_deg": 8.0}


def ground_depth():
    """Camera z of the flat ground per pixel, sky (above the horizon) as far as the models' clipping, and a box standing
    on the ground at the bottom left (rows_from_models needs some ground-free pixels at the bottom)."""
    t = math.radians(CAM["theta_deg"])
    q = (np.arange(H)[:, None] + 0.5 - CAM["cy"]) / CAM["f"]
    down = q * math.cos(t) + math.sin(t)
    z = np.broadcast_to(np.where(down > 0, CAM["h"] / np.maximum(down, 1e-12), models.FAR_M), (H, W)).copy()
    z[H - 60 :, :40] = z[H - 60, 0]
    return z


def plate(folder):
    """A plate of blue sky over green ground, split at the horizon row."""
    p = np.zeros((H, W, 3), np.uint8)
    p[:] = (90, 120, 60)
    p[ground_depth()[:, 0] >= models.FAR_M] = (120, 170, 230)
    os.makedirs(folder)
    Image.fromarray(p).save(f"{folder}/plate.png")


def fake_models():
    z = ground_depth()
    models.depthpro2 = lambda plate, size=None: (z, CAM["f"])
    models.moge2 = lambda plate, repo=None: (z, CAM["f"])
    models.dav2 = lambda plate, repo=models.DAV2: z if repo == models.DAV2 else 1 / z  # Large: relative inverse depth


def close(cam, theta_tol=0.05):
    assert abs(cam["f"] - CAM["f"]) < 1e-6 and abs(cam["h"] - CAM["h"]) < 1e-3, cam
    assert abs(cam["theta_deg"] - CAM["theta_deg"]) < theta_tol, cam
    assert (cam["cx"], cam["cy"]) == (CAM["cx"], CAM["cy"]), cam


def test_camera_from_depth_models(tmp):
    for method in ("moge2", "depthpro2"):
        out = f"{tmp}/camera-{method}"
        stage.run("camera", method, {"plate": f"{tmp}/plate"}, out, {"cache": f"{tmp}/cache"})
        c = json.load(open(f"{out}/camera.json"))
        close(c["camera"])  # theta from the sky edge, half a row off the true horizon
        assert c["confidence"] == "high" and f"{method}_plane" in c["estimates"], c


def test_camera_from_gravity(tmp):
    t = math.radians(CAM["theta_deg"])
    g = {
        "f": CAM["f"],
        "up": [0.0, -math.cos(t), -math.sin(t)],
        "gravity_uncertainty": math.radians(0.3),
        "focal_uncertainty": 20.0,
    }
    geocalib.calibrate = lambda plate, weights: g
    out = f"{tmp}/camera-geocalib"
    stage.run("camera", "geocalib", {"plate": f"{tmp}/plate"}, out, {})
    c = json.load(open(f"{out}/camera.json"))
    close(c["camera"], 1e-9)
    assert c["confidence"] == "high" and c["warnings"][0].startswith("camera height not measured"), c
    assert abs(c["estimates"]["geocalib"]["horizon_v"] - (CAM["cy"] - CAM["f"] * math.tan(t))) < 1e-9
    unsure = geocalib.camera({**g, "gravity_uncertainty": math.radians(3)}, W, H)
    assert unsure["confidence"] == "low"
    up = geocalib.camera({**g, "up": [0, -math.cos(math.radians(-33)), -math.sin(math.radians(-33))]}, W, H)
    assert abs(up["camera"]["theta_deg"] + 33) < 1e-9 and "below the picture" in up["warnings"][-1], (
        up
    )  # kept, a warning
    assert abs(up["estimates"]["geocalib"]["theta_deg"] + 33) < 1e-9


def test_depth_and_rows_from_depth_pro_2(tmp):
    os.makedirs(f"{tmp}/given")
    json.dump({"camera": CAM}, open(f"{tmp}/given/camera.json", "w"))
    stage.run("rows", "depthpro2", {"plate": f"{tmp}/plate"}, f"{tmp}/rows", {"cache": f"{tmp}/cache"})
    rows = json.load(open(f"{tmp}/rows/depth/rows.json"))
    assert rows["rows_ok"] and rows["leftover_rows"][0] < 1, rows
    stage.run(
        "depth",
        "depthpro2",
        {"plate": f"{tmp}/plate", "camera": f"{tmp}/given"},
        f"{tmp}/depth",
        {"cache": f"{tmp}/cache", "setup": {}},
    )
    made = json.load(open(f"{tmp}/depth/depth/0000.json"))
    assert made["recipe"]["method"] == "agree2", made
    assert os.path.exists(
        f"{tmp}/cache/depthpro2-l-{models.plate_key(np.asarray(Image.open(f'{tmp}/plate/plate.png')))}.npz"
    )


if __name__ == "__main__":
    fake_models()
    with tempfile.TemporaryDirectory() as tmp:
        plate(f"{tmp}/plate")
        test_camera_from_depth_models(tmp)
        test_camera_from_gravity(tmp)
        test_depth_and_rows_from_depth_pro_2(tmp)
    print("ok")
