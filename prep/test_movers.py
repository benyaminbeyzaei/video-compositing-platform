# Checks prep/movers/ on made-up frames: a square moving over a flat ground gives one blob with the right ground row, a
# shadow-like darkening gives none; end to end, a still video takes none under auto and a moving square frame_diff,
# whose atlas carries the layer readably in its band.
# Run: prep/.venv/bin/python prep/test_movers.py      (prints ok)
import json, os, subprocess, sys, tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import movers
from movers import auto, frame_diff
from plate import median

rng = np.random.default_rng(0)
H, W = 360, 800  # 800 wide: the band left of the frame code holds the layer at scale 2
ground = rng.uniform(70, 110, (H, W, 3)) * [0.6, 1.0, 0.5]  # textured green ground


def picture(square_x=None, shadow=False):
    f = ground.copy()
    if shadow:  # a darkening that keeps the ground's colour
        f[200:260, 100:300] *= 0.55
    if square_x is not None:  # a red and white thing standing at row 250
        f[190:250, square_x : square_x + 60] = [220, 30, 30]
        f[200:210, square_x : square_x + 60] = 250
    return np.clip(f + rng.normal(0, 1, f.shape), 0, 255).round().astype(np.uint8)


def detect(f):
    s = 2
    lab, n = frame_diff.blobs(
        frame_diff.moving(frame_diff.small(frame_diff.lin(f), s), frame_diff.small(frame_diff.lin(ground), s))
    )
    return lab, n, frame_diff.row_codes(lab, s, H)


def test_square_is_one_blob_with_its_ground_row():
    lab, n, codes = detect(picture(square_x=300))
    assert n == 1, n
    ys, xs = np.nonzero(lab)
    assert (ys.min(), ys.max(), xs.min(), xs.max()) == (95, 124, 150, 179), (ys.min(), ys.max(), xs.min(), xs.max())
    code = codes[lab > 0]
    assert (code == code[0]).all()
    row = (code[0] - frame_diff.ROW_CODE["offset"]) / frame_diff.ROW_CODE["span"] * (H - 1)
    assert abs(row - 250) <= 2, row


def test_shadow_is_not_a_blob():
    lab, n, _ = detect(picture(shadow=True))
    assert n == 0, n
    lab, n, codes = detect(picture(square_x=150, shadow=True))  # a thing standing in a shadow is still found
    assert n == 1, n


def make_video(path, frames):
    p = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{W}x{H}",
            "-r",
            "30",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "12",
            "-pix_fmt",
            "yuv420p",
            path,
        ],
        stdin=subprocess.PIPE,
    )
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    assert p.wait() == 0


def prepare(root, frames):
    """A video, its plate (prep/plate/median.py) and constant light -> the inputs of the movers stage."""
    make_video(f"{root}/v.mp4", frames)
    os.makedirs(f"{root}/plate")
    median.MIN_SHORT = H  # keep the test video small
    median.run({"video": f"{root}/v.mp4"}, f"{root}/plate", {})
    os.makedirs(f"{root}/light")
    json.dump({"source": "estimated", "constant": True, "frames": []}, open(f"{root}/light/light.json", "w"))
    return {"video": f"{root}/v.mp4", "plate": f"{root}/plate", "light": f"{root}/light"}


def test_auto_takes_none_for_a_still_video_and_frame_diff_for_a_moving_one():
    with tempfile.TemporaryDirectory() as root:
        inputs = prepare(root, [picture(shadow=i % 2 == 0) for i in range(12)])  # still, with a flickering shadow
        auto.run(inputs, f"{root}/out", {})
        movers.check(f"{root}/out")
        m = json.load(open(f"{root}/out/movers/movers.json"))
        assert m["path"] == "none" and m["method"] == "auto" and m["measured"]["frames_share"] == 0, m
        assert sorted(os.listdir(f"{root}/out/movers")) == ["movers.json"]
    with tempfile.TemporaryDirectory() as root:
        inputs = prepare(root, [picture(square_x=20 + 50 * i) for i in range(12)])
        auto.run(inputs, f"{root}/out", {})
        movers.check(f"{root}/out")
        m = json.load(open(f"{root}/out/movers/movers.json"))
        assert m["path"] == "frame_diff" and m["measured"]["frames_share"] == 1, m
        assert m["layer"] == [0, H, W // 2, H // 2] and m["scale"] == 2, m
        # frame 5 of the written atlas: the square's layer pixels read its ground row back within the coding's precision
        a = m["atlas"]
        raw = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                f"{root}/out/movers/atlas.mp4",
                "-vf",
                "select=eq(n\\,5)",
                "-frames:v",
                "1",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-",
            ],
            capture_output=True,
        ).stdout
        band = (
            np.frombuffer(raw, np.uint8).reshape(a["height"], a["width"], 3)[H : H + H // 2, : W // 2, 1].astype(float)
        )
        inside, outside = band[100:120, (20 + 250) // 2 + 5 : (20 + 250) // 2 + 25], band[20:60, :]
        rows = (inside - 64) / 191 * (H - 1)
        assert np.abs(rows - 250).max() <= 4 and outside.max() < 32, (rows.min(), rows.max(), outside.max())


if __name__ == "__main__":
    test_square_is_one_blob_with_its_ground_row()
    test_shadow_is_not_a_blob()
    test_auto_takes_none_for_a_still_video_and_frame_diff_for_a_moving_one()
    print("ok")
