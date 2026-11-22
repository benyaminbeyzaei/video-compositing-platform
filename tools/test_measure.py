import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from PIL import ImageFilter

from measure import detail_ratio, measure

H, W, N, SQ = 48, 160, 60, 8  # 60 frames so two spikes can stand 3 std above the mean


def clip():
    """Reference frames: a bright square moving 2 px per frame over a noisy background, and its track."""
    rng = np.random.default_rng(0)
    frames, track = [], []
    for i in range(N):
        f = rng.integers(50, 70, (H, W, 3)).astype(np.uint8)
        x, y = 10 + 2 * i, 20
        f[y:y + SQ, x:x + SQ] = 220
        frames.append(f)
        track.append({"foot": [x + SQ / 2, y + SQ], "head": [x + SQ / 2, y]})
    return frames, track


def save(folder, frames):
    folder.mkdir()
    for i, f in enumerate(frames):
        Image.fromarray(f).save(folder / f"{i:04d}.png")
    return folder


@pytest.fixture
def ref(tmp_path):
    frames, track = clip()
    (tmp_path / "track.json").write_text(json.dumps({"frames": track}))
    return frames, save(tmp_path / "ref", frames), tmp_path / "track.json"


def test_reference_against_itself(ref):
    _, ref_dir, track = ref
    r = measure(ref_dir, ref_dir, track)
    for key in ("error_picture", "error_box"):
        assert r[key]["mean"] == 0 and r[key]["max"] == 0
    assert r["flicker"] == {"mean": 0, "max": 0, "spikes": []}


def test_shifted_output(ref, tmp_path):
    frames, ref_dir, track = ref
    out = save(tmp_path / "out", [np.roll(f, 3, axis=1) for f in frames])
    r = measure(out, ref_dir, track)
    assert r["error_box"]["mean"] > 0
    assert r["error_box"]["mean"] > r["error_picture"]["mean"]


def test_noise_in_two_frames_gives_spikes(ref, tmp_path):
    frames, ref_dir, track = ref
    rng = np.random.default_rng(1)
    noisy = [f.copy() for f in frames]
    for i in (5, 9):
        x = 10 + 2 * i
        box = noisy[i][16:32, x - 4:x + 12].astype(int)
        noisy[i][16:32, x - 4:x + 12] = np.clip(box + rng.integers(-80, 80, box.shape), 0, 255)
    spikes = measure(save(tmp_path / "out", noisy), ref_dir, track)["flicker"]["spikes"]
    assert 5 in spikes and 9 in spikes
    assert min(spikes) == 5


def test_frame_times(ref, tmp_path):
    _, ref_dir, _ = ref
    times = tmp_path / "times.json"
    times.write_text(json.dumps({"fps_target": 30, "frame_ms": [33.3] * 97 + [100] * 3}))
    t = measure(ref_dir, ref_dir, times_file=times)["times"]
    assert t["median_ms"] == pytest.approx(33.3)
    assert t["long_share"] == pytest.approx(0.03)


def run_tool(*args):
    return subprocess.run([sys.executable, str(Path(__file__).with_name("measure.py")), *map(str, args)],
                          capture_output=True, text=True)


@pytest.mark.parametrize("change", ["count", "size", "one frame size"])
def test_mismatched_folders_exit_cleanly(ref, tmp_path, change):
    frames, ref_dir, _ = ref
    other = {"count": frames[:-1], "size": [f[:, :-2] for f in frames],
             "one frame size": frames[:5] + [frames[5][:, :-2]] + frames[6:]}[change]
    p = run_tool("--out", save(tmp_path / "out", other), "--ref", ref_dir)
    assert p.returncode != 0
    assert "differ in" in p.stderr and "Traceback" not in p.stderr


@pytest.mark.parametrize("foot_u", [-20, 400])
def test_object_outside_picture_exits_cleanly(ref, tmp_path, foot_u):
    _, ref_dir, track = ref
    frames = json.loads(track.read_text())["frames"]
    frames[7] = {"foot": [foot_u, 28], "head": [foot_u, 20]}
    track.write_text(json.dumps({"frames": frames}))
    p = run_tool("--out", ref_dir, "--ref", ref_dir, "--track", track)
    assert p.returncode != 0
    assert "frame 7 is empty" in p.stderr and "Traceback" not in p.stderr


def test_box_partly_outside_is_clipped(ref):
    _, ref_dir, track = ref
    frames = json.loads(track.read_text())["frames"]
    frames[7] = {"foot": [2, 28], "head": [2, 20]}  # box reaches 6 px left of the picture
    track.write_text(json.dumps({"frames": frames}))
    assert measure(ref_dir, ref_dir, track)["error_box"]["max"] == 0


def test_overlap_region_counts_only_masked_pixels_in_frames_with_overlap(ref, tmp_path):
    frames, ref_dir, track = ref
    mask = np.zeros((H, W), np.uint8)
    mask[:, 20:24] = 255  # a post the square passes early in the clip
    Image.fromarray(mask).save(tmp_path / "mask.png")
    out = [f.copy() for f in frames]
    for f in out:
        f[:, 20:24] = 0  # wrong only on the post
    r = measure(save(tmp_path / "out", out), ref_dir, track, mask_file=tmp_path / "mask.png")
    # the box (track: square from head to foot plus half its size each side) is x - 4 .. x + 12, rows 16 .. 32
    hits = [i for i in range(N) if 10 + 2 * i - 4 < 24 and 10 + 2 * i + 12 > 20]
    expected = np.mean([frames[i][16:32, max(20, 6 + 2 * i):min(24, 22 + 2 * i)].mean() for i in hits])
    assert r["error_overlap"]["frames"] == len(hits) < N
    assert r["error_overlap"]["mean"] == pytest.approx(expected, rel=0.05)


def test_detail_ratio_is_one_for_itself_and_lower_when_blurred():
    sharp = np.random.default_rng(1).integers(0, 256, (2, H, W, 3)).astype(np.uint8)
    blurred = np.stack([np.asarray(Image.fromarray(f).filter(ImageFilter.GaussianBlur(1.5))) for f in sharp])
    masks = [np.ones((H, W), bool)] * 2
    assert detail_ratio(sharp, sharp, masks) == pytest.approx(1.0)
    assert detail_ratio(blurred, sharp, masks) < 0.8


def test_overlap_with_one_mask_per_frame_uses_each_frames_mask(ref, tmp_path):
    frames, ref_dir, track = ref
    empty, post = np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8)
    post[:, 20:24] = 255
    Image.fromarray(empty).save(tmp_path / "empty.png")
    Image.fromarray(post).save(tmp_path / "post.png")
    out = [f.copy() for f in frames]
    for f in out:
        f[:, 20:24] = 0
    masks = [tmp_path / ("post.png" if i == 3 else "empty.png") for i in range(N)]  # the post is there on frame 3 only
    r = measure(save(tmp_path / "out", out), ref_dir, track, mask_file=masks)
    assert r["error_overlap"]["frames"] == 1 and r["error_overlap"]["max_frame"] == 3
