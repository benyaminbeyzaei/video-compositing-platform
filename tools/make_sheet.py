"""Packs an object's loop (a folder of same-size RGBA PNG files with straight alpha) into one PNG grid:
row-major, 8 columns (more for a loop over 64 frames, so the sheet stays near square and within 8192 px, the largest
texture of Chrome's software renderer used by the headless tools), colour premultiplied by alpha, alpha kept exact.
If clip.json sits next to the output, its "object_sheet" entry is set to the layout.
Usage: make_sheet.py <folder of PNG files> <out.png>"""

import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

COLUMNS = 8


def make_sheet(tiles):
    """tiles: list of HxWx4 uint8 arrays with straight alpha. Returns the sheet array and its layout."""
    size, columns = tiles[0].shape[0], max(COLUMNS, math.isqrt(len(tiles) - 1) + 1)
    rows = -(-len(tiles) // columns)
    sheet = np.zeros((rows * size, columns * size, 4), np.uint8)
    for k, t in enumerate(tiles):
        a = t[..., 3:].astype(np.uint32)
        r, c = divmod(k, columns)
        sheet[r * size : (r + 1) * size, c * size : (c + 1) * size, :3] = (t[..., :3] * a + 127) // 255
        sheet[r * size : (r + 1) * size, c * size : (c + 1) * size, 3] = t[..., 3]
    return sheet, {"columns": columns, "rows": rows, "frames": len(tiles), "tile": size}


if __name__ == "__main__":
    folder, out = Path(sys.argv[1]), Path(sys.argv[2])
    tiles = [np.asarray(Image.open(p).convert("RGBA")) for p in sorted(folder.glob("*.png"))]
    sheet, layout = make_sheet(tiles)
    Image.fromarray(sheet).save(out)
    clip = out.parent / "clip.json"
    if clip.exists():
        data = json.loads(clip.read_text())
        data["object_sheet"] = layout
        clip.write_text(json.dumps(data, indent=2))
    print(json.dumps({"object_sheet": layout}))
