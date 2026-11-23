# Live method: the clip's object with its true mask (as given_mask) and, per frame as it is sent, its surface directions
# from the mask alone: the prepared inflate method (prep/normals/inflate.py), the cheap comparison to normals_model.
import time
from pathlib import Path

import numpy as np

import given_mask  # live/server.py puts live/methods/ and prep/ on the path

VERSION = 1
KIND = 'object_layer'
FPS = 30
theta, inflate, to_world = 0.0, None, None


def tilt(request):
    """The clip's camera tilt in degrees, as the prepared stage turns its normals to world coordinates."""
    from normals import matte_record  # here, not above: tools/serve.py lists the methods without scipy
    return matte_record(Path('data/clips') / request.get('clip', 'park-v1')).get('camera', {}).get('theta_deg', 0.0)


def pack(n):
    """World normals to the picture's third panel: n * 0.5 + 0.5 as bytes, as in a prepared sheet."""
    return np.round((n * 0.5 + 0.5) * 255).astype(np.uint8)


def open(request):
    """request: {"clip"} as given_mask."""
    global theta, inflate, to_world
    from normals import to_world
    from normals.inflate import inflate
    theta = tilt(request)
    return {**given_mask.open(request), 'normals': True}


def step(t, keys):
    picture, _ = given_mask.step(t, keys)
    a = time.perf_counter()
    normals = pack(to_world(inflate(np.asarray(picture)[..., 3]), theta))
    return picture, {'normals_ms': round((time.perf_counter() - a) * 1000, 2)}, normals
