# Live method: the object of a Blender clip with its true mask, looped at 30 frames per second. No model: it shows what
# the path from the GPU node to the page costs alone.
import json
from pathlib import Path

from PIL import Image

TITLE = "The true mask (no model)"
VERSION = 1
KIND = "object_layer"
FPS = 30
OPTIONS = ("clip",)
frames = []


def open(request):
    """request: {"clip": a folder in data/clips/ with object/NNNN.png, 512 x 512 RGBA, and clip.json (default park-v1)}."""
    clip = Path("data/clips") / request.get("clip", "park-v1")
    folder = clip / "object"
    paths = sorted(folder.glob("*.png"))
    if not paths:
        raise FileNotFoundError(f"{folder}: no object frames")
    frames[:] = [Image.open(p).convert("RGBA") for p in paths]
    return {
        "object_height": json.loads((clip / "clip.json").read_text())["object_height"],
        "panels": ["colour", "alpha"],
    }


def step(t, keys):
    return frames[int(t * FPS) % len(frames)], {}
