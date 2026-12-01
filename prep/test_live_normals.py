# Self-check of the live normals methods (live/methods/normals_*.py and their torch code _normals_gpu.py, plan 043)
# without the cluster (torch runs the same code on the CPU, or on a Mac's GPU): the packed picture comes back out of the JPEG; the running mean
# looks only back and only inside the mask; the torch versions match the normals stage's CPU functions on park-v1's fox;
# both methods stream two frames. It lives here because it needs this venv (torch, scipy).
# Run: prep/.venv/bin/python prep/test_live_normals.py
import io, os, sys
from collections import deque

import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)  # the methods read data/clips/ from the working folder, as live/server.py runs them
sys.path.insert(0, os.path.join(ROOT, "live"))
from server import encode, load_method  # noqa: E402  (also puts live/methods/ and prep/ on the path)
import _normals_gpu as g  # noqa: E402
from normals import INSIDE, angle, inflated_height, read_frames  # noqa: E402
from normals.inflate import inflate  # noqa: E402
from normals.model import depth_model, from_depth, on_grey  # noqa: E402

yy, xx = np.mgrid[:64, :64]
DISC = np.where(np.hypot(xx - 32, yy - 32) < 24, 255, 0).astype(np.uint8)
T = lambda a: torch.from_numpy(np.array(a))  # noqa: E731


def test_packing():
    rgba = T(np.dstack([np.full((64, 64, 3), 200, np.uint8), DISC]))
    n = torch.from_numpy(
        np.dstack([xx / 64 - 0.5, yy / 64 - 0.5, -np.ones((64, 64))])
    ).float()  # smooth, as real normals are
    n = n / n.norm(dim=-1, keepdim=True)
    packed = g.pack(rgba, n)
    data = np.asarray(Image.open(io.BytesIO(encode(packed, "object_layer")))).astype(int)
    assert data.shape == (64, 192, 3) and np.abs(data - packed).mean() < 3, np.abs(data - packed).mean()
    assert (
        abs(data[32, 32] - 200).max() < 6 and data[2, 2].max() < 6 and abs(data[32, 96] - 255).max() < 6
    )  # premultiplied
    back = data[:, 128:] / 255 * 2 - 1
    assert angle(back / np.linalg.norm(back, axis=-1, keepdims=True), n.numpy(), DISC > INSIDE) < 2
    picture = Image.fromarray(np.dstack([np.full((64, 64, 3), 200, np.uint8), DISC]))
    assert np.asarray(Image.open(io.BytesIO(encode(picture, "object_layer")))).shape == (
        64,
        128,
        3,
    )  # given_mask: as before


def test_running_mean():
    up, right = torch.zeros(64, 64, 3), torch.zeros(64, 64, 3)
    up[..., 1], right[..., 0] = 1, 1
    history, alpha = deque(maxlen=2), T(DISC)
    assert torch.allclose(g.running_mean(history, up, alpha), up)
    both = g.running_mean(history, right, alpha)
    assert torch.allclose(both[32, 32], torch.tensor([2**-0.5, 2**-0.5, 0])) and torch.equal(
        both[32, 9], right[32, 9]
    )  # edge: this frame only
    assert torch.allclose(
        g.running_mean(history, right, alpha)[32, 32], torch.tensor([1.0, 0, 0])
    )  # the window holds two: "up" has gone


def test_torch_matches_cpu():
    from scipy.ndimage import distance_transform_edt

    depth = depth_model()
    for f in read_frames("data/clips/park-v1")[:2]:
        al, mask = f[..., 3], f[..., 3] > INSIDE
        assert (
            np.abs(g.inflated_height(T(mask)).numpy() - inflated_height(mask))[mask].max() < 1e-3
        )  # the exact distance
        assert angle(g.inflate(T(al)).numpy(), inflate(al), mask) < 0.05
        d = depth(on_grey(f))
        assert (
            angle(g.from_depth(T(d).float(), T(al)).numpy(), from_depth(d, al), mask) < 1
        )  # 0.39 deg (nearest-pixel ties)
        assert (
            angle(g.from_depth(g.disparity(T(f).to(g.DEVICE)).cpu(), T(al)).numpy(), from_depth(d, al), mask) < 2
        )  # 0.85 deg (the resize)
    assert np.array_equal(g.interior(T(DISC)).numpy(), distance_transform_edt(DISC > INSIDE) > 3)


def test_methods_on_two_frames():
    for name, parts in [
        ("normals_inflate", {"normals_ms", "pack_ms"}),
        ("normals_model", {"model_ms", "normals_ms", "pack_ms"}),
    ]:
        m = load_method(name)
        info = m.open({"half": False})  # half precision is for the GPU
        assert info["panels"] == ["colour", "alpha", "normals"] and info["object_height"] > 0, info
        for t in (0, 1 / 30):
            picture, timings = m.step(t, [])
            assert picture.shape == (512, 1536, 3) and picture.dtype == np.uint8 and set(timings) == parts, (
                picture.shape,
                timings,
            )
            n = picture[:, 1024:][picture[:, 512:1024, 0] > 127] / 255 * 2 - 1
            assert (
                abs(np.linalg.norm(n, axis=-1).mean() - 1) < 0.02 and n[:, 2].mean() < -0.3
            )  # unit, mostly facing the camera
    load_method("normals_model").open({"half": False})  # live/server.py runs the file again on every open
    assert g.depth_net.cache_info().misses == 1, "the model is loaded once per program"


if __name__ == "__main__":
    test_packing()
    test_running_mean()
    test_torch_matches_cpu()
    test_methods_on_two_frames()
    print("ok")
