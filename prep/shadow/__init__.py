# Shadow stage: the object's first shadow from the background's own shadows (docs/CONTRACTS.md). Methods: scene.py.
import math

from contract import ContractError, check_made_with, picture, read_json, within


def check(folder):
    s = read_json(
        folder,
        "shadow.json",
        [
            "sun",
            "sun_source",
            "sun_confidence",
            "shadow",
            "shadow_source",
            "sun_estimates",
            "shadow_warnings",
            "shadow_recipe",
        ],
    )
    where = f"{folder}/shadow.json"
    if s["sun"] is not None and (len(s["sun"]) != 3 or abs(math.hypot(*s["sun"]) - 1) > 1e-3 or s["sun"][1] <= 0):
        raise ContractError(f"{where}: sun {s['sun']} is not a unit vector pointing up")
    if (s["sun"] is None) != (s["sun_source"] == "default"):
        raise ContractError(f"{where}: sun {s['sun']} does not fit sun_source {s['sun_source']!r}")
    if len(s["shadow"]) != 3:
        raise ContractError(f"{where}: shadow {s['shadow']} is not one darkness per colour channel")
    for c, v in enumerate(s["shadow"]):
        within(where, f"shadow[{c}]", v, 0, 1)
    check_made_with(where, s["shadow_recipe"].get("camera", {}))
    picture(folder, "depth/shadow_mask.png", "1")
