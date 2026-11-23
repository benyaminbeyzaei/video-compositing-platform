# Self-check of the live normals methods (live/methods/normals_*.py, plan 043) without a GPU: normals packed beside the
# colour and alpha come back out of the JPEG; the running mean looks only back and only inside the mask; both methods
# stream two frames of park-v1's fox on the CPU. It lives here because it needs this venv (torch, scipy).
# Run: prep/.venv/bin/python prep/test_live_normals.py
import io, os, sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)  # the methods read data/clips/ from the working folder, as live/server.py runs them
sys.path.insert(0, os.path.join(ROOT, "live"))
from server import encode, load_method  # noqa: E402

yy, xx = np.mgrid[:64, :64]
DISC = np.where(np.hypot(xx - 32, yy - 32) < 24, 255, 0).astype(np.uint8)


def test_packing():
    picture = Image.fromarray(np.dstack([np.full((64, 64, 3), 200, np.uint8), DISC]))
    normals = np.dstack([xx * 4, yy * 4, np.full((64, 64), 60)]).astype(np.uint8)  # smooth, as real normals are
    data = np.asarray(Image.open(io.BytesIO(encode(picture, "object_layer", normals)))).astype(int)
    assert data.shape == (64, 192, 3), data.shape
    colour, alpha, back = data[:, :64], data[:, 64:128, 0], data[:, 128:]
    assert np.abs(alpha - DISC).mean() < 3 and np.abs(back - normals).mean() < 3, (np.abs(alpha - DISC).mean(), np.abs(back - normals).mean())
    assert abs(colour[32, 32] - 200).max() < 6 and colour[2, 2].max() < 6  # premultiplied: black outside
    assert np.asarray(Image.open(io.BytesIO(encode(picture, "object_layer")))).shape == (64, 128, 3)  # no normals: as before


def test_running_mean():
    m = load_method("normals_model")
    from collections import deque
    up, right = np.zeros((64, 64, 3)), np.zeros((64, 64, 3))
    up[..., 1], right[..., 0] = 1, 1
    history = deque(maxlen=2)
    assert np.allclose(m.running_mean(history, up, DISC), up)
    both = m.running_mean(history, right, DISC)
    assert np.allclose(both[32, 32], [2 ** -0.5, 2 ** -0.5, 0]) and np.allclose(both[32, 9], right[32, 9])  # edge: this frame only
    assert np.allclose(m.running_mean(history, right, DISC)[32, 32], [1, 0, 0])  # the window holds two: "up" has gone


def test_methods_on_two_frames():
    for name, parts in [("normals_inflate", {"normals_ms"}), ("normals_model", {"model_ms", "normals_ms"})]:
        m = load_method(name)
        info = m.open({})
        assert info["normals"] is True and info["object_height"] > 0, info
        for t in (0, 1 / 30):
            picture, timings, normals = m.step(t, [])
            assert picture.size == (512, 512) and normals.shape == (512, 512, 3) and normals.dtype == np.uint8
            assert set(timings) == parts, timings
            n = normals[np.asarray(picture)[..., 3] > 127] / 255 * 2 - 1
            assert abs(np.linalg.norm(n, axis=-1).mean() - 1) < 0.02 and n[:, 2].mean() < -0.3  # unit, mostly facing the camera
    again = load_method("normals_model")  # live/server.py runs the file again on every open
    again.open({})
    assert again.depth is m.depth, "the model is loaded once per program"


if __name__ == "__main__":
    test_packing()
    test_running_mean()
    test_methods_on_two_frames()
    print("ok")
