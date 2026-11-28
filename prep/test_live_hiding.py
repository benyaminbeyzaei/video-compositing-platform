# Self-check of the live method learned_hiding (live/methods/learned_hiding.py and its helper _occ_head.py, plan 053)
# without a GPU and without V-JEPA (a stub encoder): the window maths, the page's projection, the 16:9 view, the alpha window
# and the visibility's way back against the original's crop and paste, the scene maps' clips, and the method opening and
# stepping through live/server.py. test_method_real_cpu runs the real encoder when its files are on this machine.
# Run: prep/.venv/bin/python prep/test_live_hiding.py
import functools, json, math, os, sys, tempfile, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)  # the methods read data/clips/ from the working folder, as live/server.py runs them
sys.path[:0] = [os.path.join(ROOT, "live"), os.path.join(ROOT, "tools")]
from server import load_method  # noqa: E402  (also puts live/methods/ and prep/ on the path)
import _occ_head as oh  # noqa: E402

PARK = {"f": 1244.4444444444443, "cx": 640.0, "cy": 360.0, "h": 1.7, "theta_deg": 10.0}
FOOT, PPM = (256.0, 301.39), 152.25
BENCH = {"x": -1.7, "z": 7.5, "camera": PARK, "tile_foot": FOOT, "ppm": PPM}
IDENTITY = (0, 0, 1.0, 1.0)
WINDOWS = lambda s: [(-50, 300, s), (1280 - s + 50, 300, s), (500, -50, s), (500, 720 - s + 50, s), (500, 100, s)]  # noqa: E731


def paste(vis, win, picture_hw):  # the original's paste, as it is
    x0, y0, s = win
    H, W = picture_hw
    if s != vis.shape[-1]:
        vis = F.interpolate(vis[None, None].float(), size=(s, s), mode="bilinear", antialias=True, align_corners=False)[0, 0]
    out = torch.ones(H, W, dtype=vis.dtype, device=vis.device)
    ya, yb, xa, xb = max(0, y0), min(H, y0 + s), max(0, x0), min(W, x0 + s)
    if ya < yb and xa < xb:
        out[ya:yb, xa:xb] = vis[ya - y0:yb - y0, xa - x0:xb - x0].clamp(0.0, 1.0)
    return out


def centres(h, w):
    r, c = torch.arange(h, dtype=torch.float64) + 0.5, torch.arange(w, dtype=torch.float64) + 0.5
    return torch.stack(torch.meshgrid(r, c, indexing="ij")[::-1], -1)


def test_window_cases():
    for box, foot, win, geom, where in [
            ((600, 400, 640, 460), (620.5, 460.0), (572, 391, 96), [0.50521, 0.71875, 0.625, 0.48477, 0.63889, -2.48491],
             [0.446875, 0.543056, 0.075, 0.133333]),
            ((100, 50, 300, 450), (210.25, 450.0), (-120, -11, 640), [0.51602, 0.72031, 0.625, 0.16426, 0.625, -0.58779],
             [-0.09375, -0.015278, 0.5, 0.888889])]:
        assert oh.window(box, foot) == win, oh.window(box, foot)
        assert np.abs(oh.geometry(win, box, foot, (720, 1280)) - geom).max() < 1e-5
        assert np.abs(oh.window_in_picture(win, (720, 1280)) - where).max() < 1e-5


def test_projection():
    world = [(-1.7, 0, 7.5), (-1.7, 0.6, 7.5), (-1.4, 0.3, 7.5)]
    t = torch.tensor([[FOOT[0] + (X - BENCH["x"]) * PPM, FOOT[1] - Y * PPM] for X, Y, _ in world], dtype=torch.float64)
    want = torch.tensor([(364.5822, 420.2374), (360.7951, 324.0199), (411.6366, 372.4571)], dtype=torch.float64)
    p = oh.tile_to_page(t, BENCH)
    assert (p - want).abs().max() < 1e-3, p
    pts = torch.tensor([[10.0, 20.0], [256.0, 301.39], [500.0, 3.0], [130.5, 400.25]], dtype=torch.float64)
    assert (oh.page_to_tile(oh.tile_to_page(pts, BENCH), BENCH) - pts).abs().max() < 1e-9


def test_view():
    assert oh.view(1280, 720) == (0, 0, 1.0, 1.0)
    assert oh.view(640, 480) == (0, 60, 2.0, 2.0)
    assert oh.view(1290, 720) == (0, 0, 1280 / 1290, 1.0)
    v = oh.view(1290, 720)
    assert abs(oh.page_to_model(torch.tensor([[1290.0, 0.0]]), v)[0, 0] - 1280) < 1e-9
    assert oh.view(641, 481) == (0, 60, 2.0, 2.0)
    m = torch.tensor([[3.0, 7.0], [1280.0, 720.0]])
    assert (oh.page_to_model(oh.model_to_page(m, oh.view(640, 480)), oh.view(640, 480)) - m).abs().max() < 1e-6


def test_alpha_window():
    alpha = torch.rand(512, 512, generator=torch.Generator().manual_seed(1))
    to_tile = lambda m: m * m.new_tensor([512 / 1280, 512 / 720])  # noqa: E731  (any map; this one covers the whole picture)
    full = oh.sample_tile(alpha, to_tile(centres(720, 1280)), 512)  # the alpha laid into the full picture
    for s in (96, 192, 640):
        for win in WINDOWS(s):
            got, want = oh.alpha_window(win, to_tile, alpha, 512), oh.crop(full, win)
            assert (got - want).abs().max() < 1e-5, (win, (got - want).abs().max())
    # the page's own map at the bench: the fox's tile, a window round it
    to_tile = lambda m: oh.page_to_tile(oh.model_to_page(m, IDENTITY), BENCH)  # noqa: E731
    full = oh.sample_tile(alpha, to_tile(centres(720, 1280)), FOOT[1])
    win = (330, 300, 160)
    assert full.sum() > 1000 and (oh.alpha_window(win, to_tile, alpha, FOOT[1]) - oh.crop(full, win)).abs().max() < 1e-5


def test_visibility_return():
    vis = torch.rand(192, 192, generator=torch.Generator().manual_seed(2)) * 1.2 - 0.1  # also outside 0..1: clamped
    m = centres(720, 1280)
    for s in (96, 192):
        for win in WINDOWS(s):
            got = oh.vis_to_tile(vis, win, m)
            assert (got - paste(vis, win, (720, 1280))).abs().max() < 1e-5, win
            x0, y0, _ = win
            far = (m[..., 0] < x0) | (m[..., 0] > x0 + s) | (m[..., 1] < y0) | (m[..., 1] > y0 + s)
            assert (got[far] == 1).all()


def test_clip_frames():
    assert oh.clip_frames(0, 150, 8) == list(range(30, 150, 8)) + [0]
    assert oh.clip_frames(18, 150, 8)[-1] == 144 and len(oh.clip_frames(18, 150, 8)) == 16
    assert [oh.map_index(i, 150, 8) for i in (0, 7, 8, 149, 150)] == [0, 0, 1, 18, 0]
    assert oh.step_of(30) == 8 and oh.step_of(25) == 7 and -(-150 // oh.step_of(25)) == 22


def test_placements():
    g = load_method("given_mask")
    g.open({})
    a = np.stack([np.asarray(p) for p in g.frames[:5]])[..., 3]
    got = oh.placements(torch.from_numpy(a))
    for f, g in zip(a, got.tolist()):
        box, foot = oh.placement(f > 127)
        assert np.allclose(g, [*box, *foot], atol=1e-9), (g, box, foot)
    assert torch.isnan(oh.placements(torch.zeros(1, 8, 8, dtype=torch.uint8))).all()


class StubEncoder:
    """Stands in for V-JEPA: fixed tokens from a seed, scaled per pair of frames by the clip's mean picture value, so each
    clip of the loop gets its own tokens, in the real encoder's shape [1, 8 * 1008, 768]."""
    base = torch.randn(1008, 768, generator=torch.Generator().manual_seed(3))

    def __call__(self, x):
        m = x.mean(dim=(1, 3, 4)).reshape(1, 8, 2).mean(-1)  # [1, 8]
        return (self.base[None, None] * (1 + m[..., None, None])).reshape(1, 8 * 1008, 768)


def background(name="park-v1"):
    from live_session import copy_background
    dest = Path(tempfile.mkdtemp()) / "background"
    copy_background(name, dest)
    return dest


def bench_state(method):
    box = method.boxes[0].tolist()
    return {**BENCH, "frame": 8, "tile_foot": [box[4], box[5]], "ppm": (box[3] - box[1]) / 0.6}


def test_method_with_stub():
    if not Path("data/clips/park-v1/atlas.mp4").exists():
        raise AssertionError("data/clips/park-v1/ is missing: the test needs the shared data/ folder")
    oh.encoder = functools.cache(lambda: StubEncoder())
    oh.FULL_CACHE = True
    bg = background()
    method = load_method("learned_hiding")
    info = method.open({}, bg)
    assert info["scene_maps"] == 19 and info["panels"] == ["colour", "alpha", "visibility"] and info["object_height"] == 0.6
    from camera.vjepa_head import BASE
    frames840 = method.decode(bg / "atlas.mp4", (0, 0, 1280, 720), (BASE[1], BASE[0]))
    for j in (0, 1, 18):
        assert (method.maps[j] - oh.scene_map(frames840, oh.clip_frames(j, 150, 8))).abs().max() < 1e-5, j
    assert not torch.equal(method.maps[0], method.maps[1])
    method = load_method("learned_hiding")  # a second open: models not loaded again
    method.open({}, bg)
    assert oh.head.cache_info().misses == 1 and oh.encoder.cache_info().misses == 1
    picture, timings = method.step(0.0, [], None)  # no state yet: the object whole
    assert picture.shape == (512, 1536, 3) and (picture[:, 1024:] == 255).all()
    state = bench_state(method)
    picture, timings = method.step(0.0, [], state)
    assert picture.shape == (512, 1536, 3) and picture.dtype == np.uint8 and {"inputs_ms", "head_ms", "pack_ms"} <= set(timings)
    assert method.last["map"] == 1
    v = oh.view(1280, 720)
    m = oh.page_to_model(oh.tile_to_page(method.centres, state), v)
    want = torch.round(oh.vis_to_tile(method.last["vis"], method.last["win"], m) * 255).numpy()
    assert (picture[:, 1024:, 0] == want).all()
    x0, y0, s = method.last["win"]
    outside = ((m[..., 0] < x0) | (m[..., 0] >= x0 + s) | (m[..., 1] < y0) | (m[..., 1] >= y0 + s)).numpy()
    assert outside.any() and (picture[:, 1024:, 0][outside] == 255).all()
    alpha = picture[:, 512:1024, 0] / 255
    print(f"  stub encoder at the bench: {1 - (alpha * picture[:, 1024:, 0] / 255).sum() / alpha.sum():.1%} of the fox hidden")


def test_split():
    method = load_method("learned_hiding")
    info = method.open({"visibility": "split"}, None)
    assert "scene_maps" not in info
    picture, _ = method.step(0.0, [], None)
    assert (picture[:, 1024:1280] == 0).all() and (picture[:, 1280:] == 255).all()
    try:
        load_method("learned_hiding").open({}, None)
        raise AssertionError("model mode opened without a background")
    except ValueError as e:
        assert "--bg" in str(e)


def test_method_real_cpu():
    """The real V-JEPA encoder on this machine's CPU (only map 0, the CPU shortcut), if its files are here."""
    from camera import vjepa_head
    home = os.environ.get("TORCH_HOME", os.path.join(vjepa_head.HERE, "..", "..", "data", "weights", "torch"))
    need = [os.path.join(home, "vjepa2"), os.path.join(home, "hub", "checkpoints", vjepa_head.CKPT)]
    if missing := [p for p in need if not os.path.exists(p)]:
        print(f"skipped: {', '.join(missing)} missing")
        return
    import importlib
    importlib.reload(oh)  # the real loaders, FULL_CACHE as on this device
    method = load_method("learned_hiding")
    t = time.perf_counter()
    info = method.open({}, background())
    open_ms = round((time.perf_counter() - t) * 1000)
    picture, timings = method.step(0.0, [], bench_state(method))
    alpha, vis = picture[:, 512:1024, 0] / 255, picture[:, 1024:, 0] / 255
    print(f"  real encoder on the CPU: open_ms {open_ms}, scene_maps {info['scene_maps']}, {timings}, "
          f"{1 - (alpha * vis).sum() / alpha.sum():.1%} of the fox hidden at the bench")


if __name__ == "__main__":
    test_window_cases()
    test_projection()
    test_view()
    test_alpha_window()
    test_visibility_return()
    test_clip_frames()
    test_placements()
    test_method_with_stub()
    test_split()
    if "--real" in sys.argv:
        test_method_real_cpu()
    print("ok")
