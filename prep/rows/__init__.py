# Rows stage: the ground row per pixel, for hiding the object behind things without a camera (docs/CONTRACTS.md).
# Methods: depth_models.py.
from contract import ContractError, picture, read_json, within


def check(folder):
    r = read_json(folder, "depth/rows.json", ["recipe", "scale", "rows_ok", "reason", "leftover_rows", "ground_share"])
    where = f"{folder}/depth/rows.json"
    within(where, "scale", r["scale"], 1, 256)
    within(where, "ground_share", r["ground_share"], 0, 1)
    if not isinstance(r["rows_ok"], bool):
        raise ContractError(f"{where}: rows_ok {r['rows_ok']!r} is not true or false")
    picture(folder, "depth/rows.png", "RGB")
