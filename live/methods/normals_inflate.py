# Live method: the clip's object with its true mask (as given_mask) and, per frame as it is sent, its surface directions
# from the mask alone: the prepared inflate method (prep/normals/inflate.py) on the GPU (_normals_gpu.py), the cheap
# comparison to normals_model.
import time
from pathlib import Path

import given_mask  # live/server.py puts live/methods/ and prep/ on the path

TITLE = "Surface directions from the mask"
VERSION = 2
KIND = "object_layer"
FPS = 30
OPTIONS = ("clip",)
theta, frames, gpu = 0.0, None, None


def tilt(request):
    """The clip's camera tilt in degrees, as the prepared stage turns its normals to world coordinates."""
    from normals import matte_record  # here, not above: tools/serve.py lists the methods without torch or scipy

    return matte_record(Path("data/clips") / request.get("clip", "park-v1")).get("camera", {}).get("theta_deg", 0.0)


def open(request):
    """request: {"clip"} as given_mask."""
    global theta, frames, gpu
    import _normals_gpu as gpu

    info = given_mask.open(request)
    with gpu.LOCK:
        frames, theta = gpu.upload(given_mask.frames), tilt(request)
        gpu.warm(frames, lambda rgba: gpu.pack(rgba, gpu.to_world(gpu.inflate(rgba[..., 3]), theta)))
    return {**info, "panels": ["colour", "alpha", "normals"]}


def step(t, keys):
    rgba = frames[int(t * FPS) % len(frames)]
    with gpu.LOCK:
        a = time.perf_counter()
        n = gpu.to_world(gpu.inflate(rgba[..., 3]), theta)
        gpu.sync()
        b = time.perf_counter()
        picture = gpu.pack(rgba, n)
    return picture, {"normals_ms": round((b - a) * 1000, 2), "pack_ms": round((time.perf_counter() - b) * 1000, 2)}
