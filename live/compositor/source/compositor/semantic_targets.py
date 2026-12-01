"""Prepare the mixed static/moving 720p semantic training targets."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from . import moving_geometry_benchmark as moving
from . import semantic_train as semantic
from .raster import NATIVE_HW


INPUT = moving.DATA / "semantic_head_20261123_720p"
OUTPUT = moving.DATA / "semantic_mixed_targets_20261123_720p"
MOUNTED = moving.DATA / "mounted_traffic_20261123"
WINDOW = "16x1"
FRAMES, STRIDE = moving.WINDOWS[WINDOW]


def load_encoder(device="cuda"):
    encoder = moving.vj_load.load_encoder(str(moving.ENCODER_REPO), str(moving.ENCODER_CKPT), device=device)[0]
    grid = moving.camera.sampling_grid(
        np.eye(3), moving.vj_views.BASE[::-1], NATIVE_HW[::-1], moving.vj_views.INPUT, device=device
    )[None]
    return encoder, grid


def encode_window(encoder, grid, frames):
    token = moving.vj_views.encode(encoder, torch.from_numpy(frames)[None], grid, "cuda", pool=False)
    return token[0].half().cpu().numpy()


def static_clip(row):
    path = Path(row["source"]).with_name("rgb.mp4")
    indices = moving.indices(row["frame"], FRAMES, STRIDE)
    frames = moving.labels.scaled_frames(path, indices, hw=NATIVE_HW)
    base = np.stack([cv2.resize(frame, moving.vj_views.BASE[::-1], interpolation=cv2.INTER_AREA) for frame in frames])
    return path, indices, base, frames[-1]


@torch.inference_mode()
def prepare_exact(out, source=INPUT):
    static = semantic.Dataset(source / "static_cache")
    recorded = semantic.Dataset(source / "moving/cache" / WINDOW)
    if static.hw != NATIVE_HW or recorded.hw != NATIVE_HW:
        raise ValueError("Exact labels must be native 720p")
    nstatic = len(static.info["samples"])
    nrecorded = len(recorded.info["samples"])
    folder = out / "exact"
    if (folder / "dataset.json").exists():
        return
    arrays = semantic.cache_arrays(folder, nstatic + nrecorded, pixels=True)
    rows = []
    encoder, grid = load_encoder()
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs = moving.vj_views.ahead(pool, static_clip, static.info["samples"], depth=8)
        for i, (path, indices, clip, rgb) in enumerate(jobs):
            row = static.info["samples"][i]
            if not np.array_equal(rgb, static.arrays["rgb"][i]):
                raise ValueError(f"Static anchor RGB differs from the exact-label cache at {row['id']}")
            arrays["rgb"][i] = rgb
            arrays["labels"][i] = static.arrays["labels"][i]
            arrays["tokens"][i] = encode_window(encoder, grid, clip)
            rows.append(dict(row, pool="static_exact", window_indices=indices, rgb_video=str(path)))
            if (i + 1) % 50 == 0 or i + 1 == nstatic:
                print(f"Encoded {i + 1}/{nstatic} consecutive-frame static windows", flush=True)

    for key in arrays:
        arrays[key][nstatic:] = recorded.arrays[key]
    for row in recorded.info["samples"]:
        rows.append(dict(row, pool="moving_exact", window_indices=moving.indices(row["frame"], FRAMES, STRIDE)))
    semantic.finish_cache(
        folder,
        arrays,
        rows,
        dict(
            window=WINDOW,
            frames=FRAMES,
            stride=STRIDE,
            target="last frame",
            labels="exact CARLA semantic class tags",
            source_caches=[str(source / "static_cache"), str(source / "moving/cache" / WINDOW)],
        ),
    )
    counts = Counter((row["pool"], row["split"]) for row in rows)
    moving.dump(
        out / "exact_summary.json",
        dict(
            output_hw=NATIVE_HW,
            window=WINDOW,
            counts={
                pool: {split: counts[pool, split] for split in ("train", "val")}
                for pool in ("static_exact", "moving_exact")
            },
            exact_cache=str(folder),
        ),
    )


def prepare_mounted_candidates(out, source=MOUNTED):
    receipt = moving.read_json(source / "FETCH_COMPLETE.json")
    selected = set(moving.read_json(source / "selection.json")["qualified_take_ids"])
    clips = []
    seen = set()
    for group_id in receipt["group_ids"]:
        group = Path(receipt["local_dataset"]) / "takes" / group_id / "takes"
        for folder in sorted(group.iterdir()):
            if folder.name not in selected:
                continue
            meta = moving.read_json(folder / "meta.json")
            run = moving.read_json(folder / "run.json")
            if (meta["height"], meta["width"]) != NATIVE_HW or meta["fps"] != 30:
                raise ValueError(f"Unexpected mounted raster or FPS at {folder}")
            town = meta["map_asset"].rsplit("/", 1)[-1].removesuffix("_Opt")
            held_out = town == "Town02"
            ticks = run["record"]["frame"]
            stream_ticks = run["record"]["stream_frames"]["cam1"]
            interval = 6 * meta["fps"]
            anchors = []
            for index in range(interval - 1, meta["frames"], interval):
                start = index - (FRAMES - 1) * STRIDE
                if stream_ticks["rgb"][start : index + 1] != ticks[start : index + 1]:
                    raise ValueError(f"RGB window differs from the simulator ticks at {folder}:{index}")
                if stream_ticks["instance"][index] != ticks[index]:
                    raise ValueError(f"Instance target differs from the RGB tick at {folder}:{index}")
                anchors.append(dict(frame=index, window_start=start, simulator_frame=ticks[index]))
            files = run["stream_files"]["cam1"]
            clips.append(
                dict(
                    take_id=folder.name,
                    group_id=group_id,
                    town=town,
                    map_asset=meta["map_asset"],
                    actor_kind=meta["actor_kind"],
                    held_out=held_out,
                    rgb_video=str(folder / "cam1" / files["rgb"]),
                    instance_video=str(folder / "cam1" / files["instance"]),
                    anchors=anchors,
                )
            )
            seen.add(folder.name)
    if seen != selected:
        raise ValueError(f"{len(selected - seen)} qualified mounted clips are absent from the manifest")
    counts = Counter()
    for clip in clips:
        role = "held_out" if clip["held_out"] else "candidate"
        counts[role] += len(clip["anchors"])
    moving.dump(
        out / "mounted_candidates.json",
        dict(
            output_hw=NATIVE_HW,
            window=WINDOW,
            frames=FRAMES,
            stride=STRIDE,
            anchor_interval_seconds=6,
            held_out_town="Town02",
            status="candidates_only",
            counts=counts,
            clips=clips,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--source", type=Path, default=INPUT)
    parser.add_argument("--mounted", type=Path, default=MOUNTED)
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    prepare_exact(args.out, args.source)
    prepare_mounted_candidates(args.out, args.mounted)


if __name__ == "__main__":
    main()
