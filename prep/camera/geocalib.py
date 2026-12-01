# Camera stage, geocalib method: the field of view and the direction of gravity from one picture with GeoCalib
# (github.com/cvg/GeoCalib, README: GeoCalib(weights).calibrate(image)). Tilt and roll come from gravity; the height is
# not measured (1.6 m, set the object size by hand). GeoCalib is not installed on this laptop; it runs on the cluster
# (prep/README.md, Cluster methods; first run in plan 034).
# inputs: {"plate": <folder with plate.png>}   params: {"weights": "pinhole" or "distorted"}
#   -> out/camera.json (docs/CONTRACTS.md)
import json, math

import numpy as np
from PIL import Image

from camera.sky_and_depth import FOV_RANGE, fov_deg
from models import device

VERSION = 3  # 3: the own estimate always, no level camera or standard field of view (plan 036)
PARAMS = {"weights": "pinhole"}
# shortcut: guessed limits for a high confidence, not tuned on any clip; tune them on the benchmark clips after the first run.
SURE_DEG, SURE_F = 1.0, 0.1  # gravity uncertainty in degrees, focal uncertainty as a share of f


def calibrate(plate, weights):
    """GeoCalib on the plate: focal length in pixels of the plate, gravity as a unit vector in camera coordinates (x right,
    y down, z forward; at zero roll and pitch it is (0, -1, 0), so it points up), and the uncertainties in radians and
    pixels."""
    import torch
    from geocalib import GeoCalib

    model = GeoCalib(weights=weights).to(device())
    image = torch.tensor(plate / 255, dtype=torch.float32, device=device()).permute(2, 0, 1)  # as load_image gives
    r = model.calibrate(image)
    return {
        "f": float(r["camera"].f[0, 0]),
        "up": r["gravity"].vec3d[0].tolist(),
        "gravity_uncertainty": float(r["gravity_uncertainty"][0]),
        "focal_uncertainty": float(r["focal_uncertainty"][0]),
    }


def camera(g, w, h):
    """The camera.json content from GeoCalib's output g (calibrate)."""
    x, y, z = g["up"]
    theta = math.atan2(
        -z, -y
    )  # up is (0, -cos theta, -sin theta) for a camera pitched down by theta (sky_and_depth.py)
    roll = math.degrees(math.atan2(x, -y))
    f, warnings = g["f"], ["camera height not measured: set the object size by hand"]
    high = math.degrees(g["gravity_uncertainty"]) <= SURE_DEG and g["focal_uncertainty"] <= SURE_F * f
    if not FOV_RANGE[0] <= fov_deg(f, w) <= FOV_RANGE[1]:
        warnings.append(
            f"estimated field of view {fov_deg(f, w):.0f} deg is outside the usual {FOV_RANGE[0]}..{FOV_RANGE[1]}"
        )
    if abs(roll) > 1:
        warnings.append(f"estimated roll {roll:.2f} deg; the page assumes none")
    est = {
        "geocalib": {**g, "theta_deg": math.degrees(theta), "roll_deg": roll, "horizon_v": h / 2 - f * math.tan(theta)}
    }
    if est["geocalib"]["horizon_v"] >= h:  # seen on lawns (no vertical lines): it put the camera 33 deg up (plan 034)
        warnings.append(
            f"estimated tilt {math.degrees(theta):.1f} deg puts the horizon below the picture, so no ground "
            "would be in view"
        )
    cam = {"f": f, "cx": w / 2, "cy": h / 2, "h": 1.6, "theta_deg": math.degrees(theta)}
    # rows the horizon moves for one gravity uncertainty either way
    return {
        "camera": cam,
        "confidence": "high" if high else "low",
        "horizon_spread_px": 2 * f * math.tan(g["gravity_uncertainty"]),
        "scale_source": "default 1.6 m (GeoCalib gives no height)",
        "estimates": est,
        "warnings": warnings,
    }


def run(inputs, out, params):
    plate = np.asarray(Image.open(f"{inputs['plate']}/plate.png").convert("RGB"))
    c = camera(calibrate(plate, params.get("weights", "pinhole")), plate.shape[1], plate.shape[0])
    print(
        "  camera          "
        + "  ".join(f"{q}={v:.4g}" for q, v in c["camera"].items())
        + f"  confidence={c['confidence']}"
    )
    for line in c["warnings"]:
        print("  warning:", line)
    with open(f"{out}/camera.json", "w") as fh:
        json.dump(c, fh, indent=2)
