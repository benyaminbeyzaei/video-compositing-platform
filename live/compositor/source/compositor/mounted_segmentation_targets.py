"""Build class-agnostic pixel-pair targets from the mounted instance streams."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
import subprocess
from threading import Lock

import cv2
import numpy as np
import torch

from . import semantic_targets as targets


HW = targets.NATIVE_HW
OFFSETS = ((0, 8), (8, 0), (0, 24), (24, 0))
IGNORE, SAME, DIFFERENT = 0, 1, 2
SAME_MAX, DIFFERENT_MIN, SPREAD_MAX = 2, 12, 16
KERNEL = np.ones((5, 5), dtype=np.uint8)


def pack_pairs(instance_bgr):
    """Store the four directed, ternary relations as two bits each per pixel."""
    # Green and blue carry the instance colour. Use local colour distances,
    # because the codec changes its values, especially near region boundaries.
    colour = instance_bgr[..., :2].copy()
    median = cv2.medianBlur(colour, 5).astype(np.int16)
    spread = (cv2.dilate(colour, KERNEL) - cv2.erode(colour, KERNEL)).max(axis=2)
    stable = spread <= SPREAD_MAX
    h, w = stable.shape
    packed = np.zeros((h, w), dtype=np.uint8)
    counts = []
    for channel, (dy, dx) in enumerate(OFFSETS):
        start = np.s_[: h - dy, : w - dx]
        end = np.s_[dy:, dx:]
        valid = stable[start] & stable[end]
        distance = np.abs(median[start] - median[end]).max(axis=2)
        same = valid & (distance <= SAME_MAX)
        different = valid & (distance >= DIFFERENT_MIN)
        code = same.astype(np.uint8) * SAME + different.astype(np.uint8) * DIFFERENT
        packed[start] |= code << (2 * channel)
        counts.append([int(same.sum()), int(different.sum())])
    return packed, counts


def unpack_pairs(packed):
    """Return masks in (..., 4, H, W) order, with IGNORE at unsupervised pairs."""
    return np.stack([(packed >> (2 * i)) & 3 for i in range(len(OFFSETS))], axis=-3)


@contextmanager
def selected_frames(path, indices, pixel_format, window=1):
    # The manifest's sequence is evenly spaced. A modular selector keeps the
    # filter cost constant even for a ten-minute clip.
    first, *_, last = indices
    interval = indices[1] - first
    if list(range(first, last + 1, interval)) != indices:
        raise ValueError("Expected evenly spaced source positions")
    start = first - window + 1
    if start < 0 or window > interval:
        raise ValueError("Invalid non-overlapping input windows")
    select = f"between(n\\,{start}\\,{last})*lt(mod(n-{start}\\,{interval})\\,{window})"
    with decode_frames(path, select, len(indices) * window, pixel_format) as reader:
        yield reader


@contextmanager
def decode_frames(path, select, count, pixel_format):
    h, w = HW
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-threads",
        "2",
        "-i",
        path,
        "-vf",
        "select=" + select,
        "-filter_threads",
        "1",
        "-vsync",
        "0",
        "-frames:v",
        str(count),
        "-c:v",
        "rawvideo",
        "-threads",
        "1",
        "-pix_fmt",
        pixel_format,
        "-f",
        "rawvideo",
        "-",
    ]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as pipe:

        def read():
            pixels = pipe.stdout.read(h * w * 3)
            if len(pixels) != h * w * 3:
                raise RuntimeError(f"Could not decode an expected frame of {path}")
            return np.frombuffer(pixels, dtype=np.uint8).reshape(h, w, 3)

        try:
            yield read
            if pipe.wait() != 0:
                raise RuntimeError(f"Could not finish decoding {path}")
        finally:
            if pipe.poll() is None:
                pipe.kill()


def mask_clip(out, clip):
    folder = out / "takes" / clip["take_id"]
    folder.mkdir(parents=True, exist_ok=True)
    receipt = folder / "targets.json"
    if receipt.exists():
        return targets.moving.read_json(receipt)
    anchors = clip["anchors"]
    indices = [row["frame"] for row in anchors]
    dest = folder / "pairs.npy"
    staging = dest.with_suffix(".part.npy")
    masks = np.lib.format.open_memmap(staging, mode="w+", dtype=np.uint8, shape=(len(anchors), *HW))
    rows = []
    with selected_frames(clip["instance_video"], indices, "bgr24") as read:
        for i, row in enumerate(anchors):
            masks[i], counts = pack_pairs(read())
            rows.append(dict(row, mask_row=i, pair_counts=counts))
    masks.flush()
    del masks
    staging.replace(dest)
    metadata = dict(
        clip, anchors=rows, pair_file=str(dest.relative_to(out)), split="held_out" if clip["held_out"] else "train"
    )
    targets.moving.dump(receipt, metadata)
    print(f"Prepared {len(rows)} mounted targets at {clip['take_id']}", flush=True)
    return metadata


def prepare_masks(out, manifest, workers):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        clips = list(pool.map(lambda clip: mask_clip(out, clip), manifest["clips"]))
    for clip in clips:
        receipt = out / "takes" / clip["take_id"] / "inputs.json"
        if receipt.exists():
            clip.update(targets.moving.read_json(receipt))
    totals = {}
    for split in ("train", "held_out"):
        rows = [row for clip in clips if clip["split"] == split for row in clip["anchors"]]
        totals[split] = dict(
            targets=len(rows),
            same_pairs=sum(sum(x[0] for x in row["pair_counts"]) for row in rows),
            different_pairs=sum(sum(x[1] for x in row["pair_counts"]) for row in rows),
        )
    data = dict(
        output_hw=HW,
        window=manifest["window"],
        offsets_dy_dx=OFFSETS,
        window_frames=targets.FRAMES,
        window_stride=targets.STRIDE,
        target_format="uint8 [N,H,W]; two bits per pair, least significant offset first",
        pair_count_columns=["same", "different"],
        codes=dict(ignore=IGNORE, same=SAME, different=DIFFERENT),
        thresholds=dict(same_max=SAME_MAX, different_min=DIFFERENT_MIN, spread_max=SPREAD_MAX),
        target_source="locally stable colours from mounted instance videos",
        held_out_town=manifest["held_out_town"],
        counts=totals,
        clips=clips,
    )
    targets.moving.dump(out / "dataset.json", data)
    return data


@torch.inference_mode()
def cache_clip_inputs(out, clip, encoder, grid, lock):
    folder = out / "takes" / clip["take_id"]
    receipt = folder / "inputs.json"
    if receipt.exists():
        return targets.moving.read_json(receipt)
    indices = [row["frame"] for row in clip["anchors"]]
    window = targets.FRAMES
    if any(row["window_start"] != row["frame"] - window + 1 for row in clip["anchors"]):
        raise ValueError(f"Mismatched RGB windows for {clip['take_id']}")
    rgb_file = folder / "rgb.npy"
    token_file = folder / "tokens.npy"
    staged_rgb = rgb_file.with_suffix(".part.npy")
    staged_tokens = token_file.with_suffix(".part.npy")
    rgb = np.lib.format.open_memmap(staged_rgb, mode="w+", dtype=np.uint8, shape=(len(indices), *HW, 3))
    tokens = np.lib.format.open_memmap(staged_tokens, mode="w+", dtype=np.float16, shape=(len(indices), 24 * 42, 768))
    base_wh = targets.moving.vj_views.BASE[::-1]
    base = np.empty((window, *targets.moving.vj_views.BASE, 3), dtype=np.uint8)
    with selected_frames(clip["rgb_video"], indices, "rgb24", window) as read:
        for i in range(len(indices)):
            for frame in range(window):
                anchor = read()
                base[frame] = cv2.resize(anchor, base_wh, interpolation=cv2.INTER_AREA)
            rgb[i] = anchor
            with lock:
                tokens[i] = targets.encode_window(encoder, grid, base)
    rgb.flush()
    tokens.flush()
    del rgb, tokens
    staged_rgb.replace(rgb_file)
    staged_tokens.replace(token_file)
    paths = dict(rgb_file=str(rgb_file.relative_to(out)), token_file=str(token_file.relative_to(out)))
    targets.moving.dump(receipt, paths)
    print(f"Cached RGB and JEPA inputs for {clip['take_id']}", flush=True)
    return paths


def cache_inputs(out, data):
    training = [clip for clip in data["clips"] if clip["split"] == "train"]
    encoder, grid = targets.load_encoder()
    lock = Lock()
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(cache_clip_inputs, out, clip, encoder, grid, lock) for clip in training]
        for clip, job in zip(training, jobs, strict=True):
            clip.update(job.result())
    targets.moving.dump(out / "dataset.json", data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=targets.OUTPUT / "mounted_candidates.json")
    parser.add_argument("--out", type=Path, default=targets.OUTPUT / "mounted_regions")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--cache-inputs", action="store_true", help="Cache RGB anchors and JEPA windows for training")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    data = prepare_masks(args.out, targets.moving.read_json(args.manifest), args.workers)
    if args.cache_inputs:
        cache_inputs(args.out, data)


if __name__ == "__main__":
    main()
