# Live method: the clip's object with its true mask (as given_mask) and, per frame as it is sent, its surface directions
# from Depth Anything V2 Small: the prepared model method (prep/normals/model.py), all on the GPU (_normals_gpu.py), but
# its mean over time looks only back (the last WINDOW frames), as for a video arriving live.
import time
from collections import deque

import given_mask  # live/server.py puts live/methods/ and prep/ on the path
from normals_inflate import tilt

TITLE = "Surface directions from a depth model"
VERSION = 2
KIND = "object_layer"
FPS = 30
OPTIONS = ("clip", "window", "half")
WINDOW = 3  # frames in the running mean, as many as the prepared method's centred mean
HALF = False  # half precision: no faster on an L40S at one picture per step, 0.46 deg off (live/README.md)
theta, frames, gpu, half, history = 0.0, None, None, HALF, deque(maxlen=WINDOW)


def preload():
    """Called by live/server.py when the program starts, so the first open does not wait for torch and the weights."""
    import _normals_gpu

    _normals_gpu.depth_net(HALF)


def open(request):
    """request: {"clip"} as given_mask, "window" (frames in the running mean, default WINDOW), "half" (default HALF)."""
    global theta, frames, gpu, half, history
    import _normals_gpu as gpu

    info = given_mask.open(request)
    with gpu.LOCK:
        frames, theta, half = gpu.upload(given_mask.frames), tilt(request), bool(request.get("half", HALF))
        for _ in range(3):  # warm-up on a plain grey picture, so the first frame does not pay for it
            gpu.disparity(frames[0] * 0 + 128, half)
        gpu.warm(
            frames,
            lambda rgba: gpu.pack(rgba, gpu.to_world(gpu.from_depth(gpu.disparity(rgba, half), rgba[..., 3]), theta)),
        )
    history = deque(maxlen=int(request.get("window", WINDOW)))
    return {**info, "panels": ["colour", "alpha", "normals"], "half": half}


def step(t, keys):
    rgba = frames[int(t * FPS) % len(frames)]
    with gpu.LOCK:
        a = time.perf_counter()
        disp = gpu.disparity(rgba, half)
        gpu.sync()
        b = time.perf_counter()
        n = gpu.to_world(gpu.running_mean(history, gpu.from_depth(disp, rgba[..., 3]), rgba[..., 3]), theta)
        gpu.sync()
        c = time.perf_counter()
        picture = gpu.pack(rgba, n)
    ms = lambda x, y: round((y - x) * 1000, 2)
    return picture, {"model_ms": ms(a, b), "normals_ms": ms(b, c), "pack_ms": ms(c, time.perf_counter())}
