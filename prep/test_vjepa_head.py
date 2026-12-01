# Checks the camera stage's vjepa_head method without torch or weights: the conversion of the head's four numbers to
# camera.json, the model's view of a plate, the frame numbers of the clips, the ffmpeg decoder on a tiny made-up atlas,
# and one run through the stage runner (the model call replaced) so the contract check runs.
# Run: prep/.venv/bin/python prep/test_vjepa_head.py   (prints ok)
import json, math, os, subprocess, sys, tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage
from camera import vjepa_head as V

PARK = [-0.30476268270598883, 0, 0.5471932679368655, 0.5306282510621704]
FULL = [0, 0, 1280, 720]


def close(a, b, tol=1e-9):
    assert abs(a - b) <= tol, (a, b)


def test_level_park():
    c = V.camera([PARK, PARK], 1280, 720, FULL)
    cam = c["camera"]
    close(cam["f"], 1244.4444444444443, 1e-6), close(cam["cx"], 640), close(cam["cy"], 360)
    close(cam["h"], 1.7), close(cam["theta_deg"], 10.0)
    close(c["estimates"]["vjepa_head"]["horizon_v"], 140.5708684516, 1e-6)
    assert c["horizon_spread_px"] == 0 and c["confidence"] == "high" and c["warnings"] == [], c


def test_roll():
    y = [PARK[0], math.radians(3), PARK[2], PARK[3]]
    c = V.camera([y, y], 1280, 720, FULL)
    close(c["estimates"]["vjepa_head"]["roll_deg"], 3.0), close(c["camera"]["theta_deg"], 9.986571413924, 1e-9)
    assert c["warnings"] == ["estimated roll 3.00 deg; the page assumes none"], c["warnings"]


def test_crop():
    view = V.model_view(960, 720)
    assert view == [0, 90, 960, 540], view
    y = [-0.1, 0, math.log(1.5), math.log(1.6)]
    c = V.camera([y, y], 960, 720, view)
    cam = c["camera"]
    close(cam["f"], 810), close(cam["cx"], 480), close(cam["cy"], 360), close(cam["h"], 1.6)
    close(cam["theta_deg"], 3.8140748342903, 1e-9), close(c["estimates"]["vjepa_head"]["horizon_v"], 306)
    assert c["warnings"] == ["the model saw only the centre 960x540 of the 960x720 picture (16:9)"], c["warnings"]
    assert V.model_view(958, 720) == [0, 91, 958, 538]
    assert V.model_view(1280, 720) == FULL


def test_confidence_low():
    c = V.camera([PARK, [PARK[0] + 0.02] + PARK[1:]], 1280, 720, FULL)
    close(c["horizon_spread_px"], 14.4, 1e-9)
    assert c["confidence"] == "low"
    assert V.camera([PARK[:3] + [math.log(0.1)]] * 2, 1280, 720, FULL)["confidence"] == "low"


def test_clips():
    assert V.clips(150) == [list(range(0, 128, 8)), list(range(24, 152, 8))]
    assert V.clips(128) == [list(range(0, 128, 8))]
    assert V.clips(129) == [list(range(0, 128, 8)), list(range(8, 136, 8))]
    assert V.clips(1) == [[0] * 16]


def atlas(path, w=98, h=72, band=40, frames=20):
    """A lossless YUV 4:2:0 video: the picture's left part has the grey level 12 * frame number, its right part
    10 * row number (at most 255); a near-white band of `band` rows below the picture (grey like our black band: a
    coloured one bleeds its chroma into the picture's last rows)."""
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
            f"{w}x{h + band}",
            "-r",
            "30",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-qp",
            "0",
            "-pix_fmt",
            "yuv420p",
            path,
        ],
        stdin=subprocess.PIPE,
    )
    for n in range(frames):
        f = np.zeros((h + band, w, 3), np.uint8)
        f[:h, : w // 2] = 12 * n
        f[:h, w // 2 :] = np.minimum(10 * np.arange(h), 255)[:, None, None]
        f[h:] = 250
        p.stdin.write(f.tobytes())
    p.stdin.close()
    assert p.wait() == 0


def test_decode():
    with tempfile.TemporaryDirectory() as tmp:
        path = f"{tmp}/atlas.mp4"
        atlas(path)
        kept = V.decode(path, [0, 0, 98, 72], 20)
        assert kept.shape == (3, 480, 840, 3) and kept.dtype == np.uint8, kept.shape
        for k, n in enumerate([0, 8, 16]):
            left = kept[k, :, :300].astype(int)
            assert abs(left - 12 * n).max() <= 2, (n, left.min(), left.max())  # the band (250) is gone
        right = kept[0, :, 600:].astype(int)
        assert abs(right[0] - 0).max() <= 2 and abs(right[-1] - 255).max() <= 2, (right[0, 0], right[-1, 0])
        top = V.decode(path, [0, 9, 98, 54], 20)[0, 0, 600:].astype(int)
        assert abs(top - 90).max() <= 3, top[:3]  # source row 9, not 8 (80)
        for bad in (f"{tmp}/missing.mp4", None):
            try:
                V.decode(bad or path, [0, 0, 98, 72], 20 if bad else 25)
            except RuntimeError:
                continue
            raise AssertionError(f"decode did not raise for {bad or 'too few frames'}")


def test_contract_run():
    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(f"{tmp}/plate")
        json.dump({"width": 1280, "height": 720, "fps": 30.0, "frames": 150}, open(f"{tmp}/plate/plate.json", "w"))
        real, V.outputs = V.outputs, lambda plate, view: ([PARK, PARK], 8, [0, 3])
        try:
            stage.run("camera", "vjepa_head", {"plate": f"{tmp}/plate"}, f"{tmp}/out", {})
        finally:
            V.outputs = real
        c = json.load(open(f"{tmp}/out/camera.json"))
        close(c["camera"]["theta_deg"], 10.0)
        assert c["estimates"]["vjepa_head"]["clip_starts"] == [0, 3]


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
    print("ok")
