"""Write a background's depth (zc in metres per pixel) as a 16-bit PNG for the page, and its scale into web/clips/<bg>.json.

The PNG holds 1/zc scaled to [0, 65535] (0 = infinitely far), high byte in red, low byte in green, so near things get
the most precision. The page reads it back with 1/zc = (256 * red + green) / 65535 * inv_zc_max.

Usage: .venv/bin/python tools/make_depth_png.py data/clips/park-v1/depth/0000.exr data/clips/park-v1/depth/0000.png park-v1
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def read_exr(path):
    import OpenEXR  # only needed for EXR input

    return next(iter(OpenEXR.File(str(path)).channels().values())).pixels.astype(np.float64)


def depth_png(zc, png):
    """zc: array of metres (sky: very large). Writes png, returns its scale inv_zc_max."""
    inv = 1 / np.maximum(zc, 1e-6)
    inv_max = float(inv.max())
    v = np.round(np.clip(inv / inv_max, 0, 1) * 65535).astype(np.uint32)
    rgb = np.stack([v >> 8, v & 255, np.zeros_like(v)], axis=-1).astype(np.uint8)
    Path(png).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(png)
    return inv_max


def write_depth_png(zc, png, bg):
    """Writes png (depth_png) and merges {"depth": {"inv_zc_max"}} into web/clips/<bg>.json."""
    inv_max = depth_png(zc, png)
    settings = Path(f"web/clips/{bg}.json")
    data = json.loads(settings.read_text()) if settings.exists() else {}
    data["depth"] = {"inv_zc_max": inv_max}
    settings.write_text(json.dumps(data) + "\n")
    print(f"{png}: zc from {1 / inv_max:.3f} m, step at 10 m {100 * 10 * inv_max / 65535:.4f} %; scale in {settings}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("exr", help="one-channel EXR of zc in metres")
    p.add_argument("png", help="PNG to write")
    p.add_argument("bg", help="the background's name in web/clips.json")
    a = p.parse_args()
    write_depth_png(read_exr(a.exr), a.png, a.bg)


if __name__ == "__main__":
    main()
