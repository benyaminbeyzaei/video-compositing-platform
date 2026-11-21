# G-buffer stage: depth and normals of the background for relighting it on the page (docs/CONTRACTS.md).
# Methods: from_depth.py.
from contract import ContractError, check_made_with, picture, read_json, within


def check(folder):
    info = read_json(folder, "gbuffer/gbuffer.json")
    if not info:
        raise ContractError(f"{folder}/gbuffer/gbuffer.json holds neither an estimated nor an exact G-buffer")
    for kind, g in info.items():
        where = f"{folder}/gbuffer/gbuffer.json, {kind}"
        within(where, "inv_zc_max", g.get("inv_zc_max"), 1e-9, 1e9)
        check_made_with(where, g.get("camera", {}))
        size = picture(folder, f"gbuffer/{g['depth']}", "RGB").size
        picture(folder, f"gbuffer/{g['normal']}", "RGBA", size)
