# Movers stage: the things that move through a background video, frame by frame, so they can hide the object
# (docs/CONTRACTS.md). Methods: none.py (nothing moves: the cheap path), frame_diff.py (per frame, against the plate),
# auto.py (measures how much moves and takes one of the two).
import json, subprocess

from contract import ContractError, need, read_json, within

PATHS = ("none", "frame_diff")


def check(folder):
    m = read_json(folder, "movers/movers.json", ["path", "method", "reason"])
    where = f"{folder}/movers/movers.json"
    if m["path"] not in PATHS:
        raise ContractError(f"{where}: path {m['path']!r} is not one of {', '.join(PATHS)}")
    for k in ("frames_share", "pixel_share"):
        if k in m.get("measured", {}):
            within(where, f"measured.{k}", m["measured"][k], 0, 1)
    if m["path"] == "none":
        return
    for k in ("atlas", "layer", "scale", "row_code"):
        if k not in m:
            raise ContractError(f"{where} lacks {k}")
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
            need(folder, "movers/atlas.mp4"),
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    s = json.loads(out)["streams"][0]
    x, y, w, h = m["layer"]
    if (
        (s["width"], s["height"]) != (m["atlas"]["width"], m["atlas"]["height"])
        or x + w > s["width"]
        or y + h > s["height"]
    ):
        raise ContractError(
            f"{folder}/movers/atlas.mp4 is {s['width']} x {s['height']} px: does not match atlas "
            f"{m['atlas']} or hold layer {m['layer']}"
        )
    need(folder, "movers/movers.png")
