# Light stage: how the light changes over the background video (docs/CONTRACTS.md). Methods: ground_ratio.py.
from contract import ContractError, read_json, within


def check(folder):
    light = read_json(folder, "light.json", ["source", "frames"])
    where = f"{folder}/light.json"
    if light.get("constant") and light["frames"]:
        raise ContractError(f"{where}: constant light has frames")
    if not light.get("constant") and not light["frames"]:
        raise ContractError(f"{where}: neither constant nor any frame")
    for i, f in enumerate(light["frames"]):
        if len(f["gain"]) != 3:
            raise ContractError(f"{where}: frame {i} has {len(f['gain'])} gains, not 3")
        for c, g in enumerate(f["gain"]):
            within(where, f"frames[{i}].gain[{c}]", g, 0, 100)
