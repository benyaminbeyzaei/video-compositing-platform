"""The crop and paste-back of gen/harmonize.py without the model: with the identity stand-in every output frame equals
its input exactly, in both modes. Run: .venv/bin/python -m pytest gen -q"""
import json, subprocess, sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from harmonize import crop_box, paste


def test_identity_gives_the_input_back(tmp_path):
    rng = np.random.default_rng(0)
    folder = tmp_path / "in" / "case" / "ours"
    folder.mkdir(parents=True)
    for i in range(3):
        Image.fromarray(rng.integers(0, 256, (72, 128, 4), dtype=np.uint8)).save(folder / f"{i:04d}.png")
    track = [{"foot": [5 + 50 * i, 70], "head": [5 + 50 * i, 40]} for i in range(3)]  # left edge, middle, right edge
    (folder.parent / "track.json").write_text(json.dumps({"frames": track}))
    subprocess.run([sys.executable, str(Path(__file__).parent / "harmonize.py"), str(tmp_path / "in"),
                    str(tmp_path / "out"), "--model", "identity"], check=True)
    for mode in ("full", "crop"):
        for i in range(3):
            a = np.asarray(Image.open(folder / f"{i:04d}.png").convert("RGB"))
            b = np.asarray(Image.open(tmp_path / "out" / "case" / f"ours-{mode}" / f"{i:04d}.png"))
            assert np.array_equal(a, b), (mode, i)
    timing = json.loads((tmp_path / "out" / "timing.json").read_text())
    assert set(timing["runs"]) == {"case/ours-full", "case/ours-crop"} and timing["runs"]["case/ours-crop"]["frames"] == 3


def test_crop_box_stays_inside_and_paste_blends_softly():
    for foot, head in (([5, 70], [5, 40]), ([125, 70], [125, 40]), ([64, 71], [64, 0])):
        left, top, side = crop_box(foot, head, 128, 72)
        assert 0 <= left and left + side <= 128 and 0 <= top and top + side <= 72 and side > 0, (foot, left, top, side)
    frame = np.zeros((72, 128, 3), np.uint8)
    out = paste(frame, np.full((40, 40, 3), 200, np.uint8), 10, 10)
    assert out[30, 30, 0] == 200 and 0 < out[10, 30, 0] < 200 and out[5, 5, 0] == 0 and out[60, 60, 0] == 0
