# Plate stage: the clean plate and the atlas video of a background (docs/CONTRACTS.md). Methods: median.py.
import json, subprocess

from contract import ContractError, need, picture, read_json, within


def check(folder):
    p = read_json(
        folder,
        "plate.json",
        ["source", "input", "width", "height", "fps", "frames", "camera_motion_px", "warnings", "atlas"],
    )
    where, w, h, atlas = f"{folder}/plate.json", p["width"], p["height"], p["atlas"]
    within(where, "fps", p["fps"], 1, 240)
    within(where, "frames", p["frames"], 1, 2 ** atlas["code_bits"])
    picture(folder, "plate.png", "RGB", (w, h))
    if atlas["background"] != [0, 0, w, h] or atlas["width"] != w or atlas["height"] <= h:
        raise ContractError(f"{where}: atlas {atlas} does not hold a {w} x {h} background")
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "json",
            need(folder, "atlas.mp4"),
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    s = json.loads(out)["streams"][0]
    if (s["width"], s["height"]) != (atlas["width"], atlas["height"]):
        raise ContractError(
            f"{folder}/atlas.mp4 is {s['width']} x {s['height']} px, not {atlas['width']} x {atlas['height']}"
        )
