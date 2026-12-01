import json

import numpy as np
import pytest
from PIL import Image

import build_article as ba
from measure import measure


def frames(folder, arrays):
    folder.mkdir()
    for i, a in enumerate(arrays):
        Image.fromarray(a).save(folder / f"{i:04d}.png")


def test_the_drawn_numbers_are_the_measured_ones(tmp_path):
    rng = np.random.default_rng(0)
    truth = tmp_path / "truth"
    truth.mkdir()
    frames(truth / "reference", [rng.integers(0, 255, (60, 80, 3), dtype=np.uint8) for _ in range(3)])
    (truth / "track.json").write_text(json.dumps({"frames": [{"foot": [40, 40], "head": [40, 25]}] * 3}))
    frames(tmp_path / "out", [rng.integers(0, 255, (60, 80, 3), dtype=np.uint8) for _ in range(3)])
    reported = measure(tmp_path / "out", truth / "reference", truth / "track.json")["error_box"]["mean"]

    img, mean, frame_error = ba.score_tile(tmp_path / "out", truth, reported, "test", frame=1)
    assert mean == reported
    assert frame_error > 0 and img.width == 2 * 2 * 30 + 6  # the box is 2 x 15 px wide, drawn twice as large, twice
    with pytest.raises(SystemExit):  # a picture whose number is not the reported one is never written
        ba.score_tile(tmp_path / "out", truth, reported + 0.001, "test", frame=1)


def test_the_stream_labels_follow_the_page(tmp_path, monkeypatch):
    hello = {"panels": ["colour", "alpha", "normals"]}
    assert ba.panel_order(hello) == ["colour (premultiplied)", "mask", "surface directions"]
    assert ba.panel_order({"panels": ["alpha", "normals", "colour"]}) == [
        "mask",
        "surface directions",
        "colour (premultiplied)",
    ]
    with pytest.raises(SystemExit):  # a method without normals
        ba.panel_order({"panels": ["colour", "alpha"]})
    src = (ba.ROOT / "web" / "live" / "remote.js").read_text()
    (tmp_path / "web" / "live").mkdir(parents=True)
    (tmp_path / "web" / "live" / "remote.js").write_text(src.replace("names.indexOf(n)", "2"))
    monkeypatch.setattr(ba, "ROOT", tmp_path)
    with pytest.raises(SystemExit):  # the page no longer binding the panels by name stops the script
        ba.panel_order(hello)
