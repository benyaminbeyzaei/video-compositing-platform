# Live method: the clip's object with its true mask (as given_mask) and, per frame as it is sent, its surface directions
# from Depth Anything V2 Small on the GPU: the prepared model method (prep/normals/model.py), but its mean over time looks
# only back (the last WINDOW frames), as for a video arriving live.
import time
from collections import deque

import numpy as np

import given_mask  # live/server.py puts live/methods/ and prep/ on the path
from normals_inflate import pack, tilt

VERSION = 1
KIND = 'object_layer'
FPS = 30
WINDOW = 3  # frames in the running mean, as many as the prepared method's centred mean
depth, theta, history = None, 0.0, deque(maxlen=WINDOW)
from_depth = on_grey = to_world = None  # set by open()


def running_mean(history, n, alpha):
    """Each interior pixel: the mean of its normal over the frames in history (a deque with a maxlen) and this one."""
    from scipy.ndimage import distance_transform_edt
    from normals import INSIDE, INTERIOR
    history.append(n)
    mean = sum(history)
    mean /= np.linalg.norm(mean, axis=-1, keepdims=True)
    interior = (distance_transform_edt(alpha > INSIDE) > INTERIOR)[..., None]
    return np.where(interior, mean, n)


def open(request):
    """request: {"clip"} as given_mask, "window" (frames in the running mean, default WINDOW)."""
    global depth, theta, history, from_depth, on_grey, to_world
    from normals import to_world  # here, not above: tools/serve.py lists the methods without torch or scipy
    from normals.model import depth_model, from_depth, on_grey
    info = given_mask.open(request)
    theta = tilt(request)
    depth = depth_model()  # loaded once per program (cached), though this file runs again on every open
    for _ in range(3):  # warm-up on a plain grey picture, so the first frame does not pay for it
        depth(np.full((512, 512, 3), 128, np.uint8))
    history = deque(maxlen=int(request.get('window', WINDOW)))
    return {**info, 'normals': True}


def step(t, keys):
    picture, _ = given_mask.step(t, keys)
    frame = np.asarray(picture)
    a = time.perf_counter()
    disparity = depth(on_grey(frame))
    b = time.perf_counter()
    normals = pack(to_world(running_mean(history, from_depth(disparity, frame[..., 3]), frame[..., 3]), theta))
    c = time.perf_counter()
    return picture, {'model_ms': round((b - a) * 1000, 2), 'normals_ms': round((c - b) * 1000, 2)}, normals
