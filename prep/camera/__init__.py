# Camera stage: the background camera, estimated once from the clean plate (docs/CONTRACTS.md). Methods: sky_and_depth.py.
from contract import ContractError, read_json, within


def check(folder):
    c = read_json(folder, "camera.json", ["camera", "confidence", "horizon_spread_px", "scale_source", "estimates",
                                          "warnings"])
    where, cam = f"{folder}/camera.json", c["camera"]
    within(where, "camera.f", cam.get("f"), 1, 1e6)
    within(where, "camera.cx", cam.get("cx"), 0, 1e5)
    within(where, "camera.cy", cam.get("cy"), 0, 1e5)
    within(where, "camera.h", cam.get("h"), 1e-3, 1e4)
    within(where, "camera.theta_deg", cam.get("theta_deg"), -90, 90)
    if c["confidence"] not in ("high", "low"):
        raise ContractError(f"{where}: confidence {c['confidence']!r} is not high or low")
