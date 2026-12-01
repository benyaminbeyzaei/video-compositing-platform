# Matte stage: the object cut out of a plain object video (the object in its own scene, no mask) for the live page. The
# method is birefnet.py; write() is shared.
# inputs: {"video": <a square video, taken as one loop: frame 0 follows the last>}
# params: {"height": <the object's real height in metres, default 1.0>}
#   -> out/object/NNNN.png (straight alpha), out/object_sheet.png, out/matte.json (docs/CONTRACTS.md)
# It never reads a truth file.
import json, os, subprocess, sys

import numpy as np
from PIL import Image

from contract import ContractError, picture, read_json, within
from models import ROOT

sys.path.insert(0, os.path.join(ROOT, "tools"))
from make_sheet import make_sheet


def read_video(video):
    """All frames as an N x H x W x 3 uint8 array."""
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
            "csv=p=0",
            video,
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    w, h = map(int, out.split(",")[:2])
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", video, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        check=True,
        capture_output=True,
    ).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def foreground(frames, a):
    """Object colour without the old backdrop colour mixed into the edge pixels (pymatting), cropped to the mask."""
    from pymatting import estimate_foreground_ml

    out = frames.copy()
    for t in range(len(a)):
        ys, xs = np.nonzero(a[t] > 0)
        if not len(ys):
            continue
        sl = np.s_[max(ys.min() - 8, 0) : ys.max() + 9, max(xs.min() - 8, 0) : xs.max() + 9]
        fg = estimate_foreground_ml(frames[t][sl] / 255.0, a[t][sl].astype(np.float64))
        out[t][sl] = np.clip(fg * 255 + 0.5, 0, 255).astype(np.uint8)
    return out


def foot_and_height(a):
    """The foot point (middle of the lowest mask row) and the object's height in pixels, medians over the frames."""
    feet, heights = [], []
    for t in a:
        rows = np.nonzero((t > 0.5).any(1))[0]
        if not len(rows):
            continue
        xs = np.nonzero(t[rows[-1]] > 0.5)[0]
        feet.append(((xs.min() + xs.max() + 1) / 2, rows[-1] + 1.0))
        heights.append(rows[-1] - rows[0] + 1.0)
    assert feet, "no frame has a mask"
    return np.median(feet, 0).tolist(), float(np.median(heights))


def write(inputs, out, params, method, alpha):
    """Cuts the object out with alpha(frames) (N x H x W, 0..1) and writes the stage's files."""
    frames = read_video(inputs["video"])
    assert frames.shape[1] == frames.shape[2], "the object video must be square (prep/run.py pads it)"
    a = alpha(frames)
    a8 = np.round(a * 255).astype(np.uint8)
    color = foreground(frames, a8 / 255.0)
    tiles = [np.dstack([np.where(m[..., None] > 0, c, 0), m]) for c, m in zip(color, a8)]
    os.makedirs(os.path.join(out, "object"), exist_ok=True)
    for t, tile in enumerate(tiles):
        Image.fromarray(tile).save(os.path.join(out, "object", f"{t:04d}.png"))
    sheet, layout = make_sheet(tiles)
    Image.fromarray(sheet).save(os.path.join(out, "object_sheet.png"))
    foot, height_px = foot_and_height(a8 / 255.0)
    height = params.get("height") or 1.0
    record = {
        "source": os.path.basename(inputs["video"]),
        "method": method,
        "loop": len(tiles),
        "object_height": height,
        "height_source": "given" if params.get("height") else "default",
        "tile": {"size": int(frames.shape[1]), "foot": foot, "px_per_m": height_px / height},
        "object_sheet": layout,
    }
    with open(os.path.join(out, "matte.json"), "w") as fh:
        json.dump(record, fh, indent=2)
    print(json.dumps({"out": out, "foot": foot, "height_px": height_px, "frames": len(tiles)}))


def check(folder):
    m = read_json(
        folder, "matte.json", ["source", "method", "loop", "object_height", "height_source", "tile", "object_sheet"]
    )
    where, size, layout = f"{folder}/matte.json", m["tile"]["size"], m["object_sheet"]
    within(where, "object_height", m["object_height"], 1e-3, 1e3)
    within(where, "tile.px_per_m", m["tile"]["px_per_m"], 1e-3, 1e6)
    for i, v in enumerate(m["tile"]["foot"]):
        within(where, f"tile.foot[{i}]", v, 0, size)
    if layout["frames"] != m["loop"] or layout["tile"] != size or layout["columns"] * layout["rows"] < m["loop"]:
        raise ContractError(f"{where}: object_sheet {layout} does not fit {m['loop']} tiles of {size} px")
    for t in range(m["loop"]):
        picture(folder, f"object/{t:04d}.png", "RGBA", (size, size))
    picture(folder, "object_sheet.png", "RGBA", (layout["columns"] * size, layout["rows"] * size))
