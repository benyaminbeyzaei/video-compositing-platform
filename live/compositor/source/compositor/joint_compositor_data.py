"""Prepare synchronized CARLA camera, geometry, B/C, and occlusion supervision."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch

from . import camhead, geometry_data, ground, jepa_history, joint_lora, numbers, semantic_targets, takes
from .raster import NATIVE_HW

ROOT = Path(__file__).resolve().parents[1] / "data/heads"
ARCHIVE = ROOT / "occlusion/runs/occlusion_expanded"
SEED = 20261125
H, W = NATIVE_HW
ARRAYS = {
    "rgb": ((H, W, 3), np.uint8),
    "depth": ((H, W), np.uint8),
    "normals": ((H, W, 3), np.uint8),
    "normal_valid": ((H, W), np.uint8),
    "materials": ((H, W, 6), np.uint8),
    "blocks": ((3, 1008, 768), np.float16),
    "full": ((H * W // 8,), np.uint8),
    "visible": ((H * W // 8,), np.uint8),
}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def select(views, samples, counts, per_view):
    candidate = [
        dict(row, index=i)
        for i, row in enumerate(samples)
        if not row.get("made")
        and row["frame"] >= 16
        and views[row["view"]]["source"] == "take"
        and (views[row["view"]]["H"], views[row["view"]]["W"]) == NATIVE_HW
    ]
    available = set()
    take_cache = {}
    for vi in sorted({row["view"] for row in candidate}):
        view = views[vi]
        if view["flags"] or view["split"] not in counts or not Path(view["video"]).is_file():
            continue
        name, cam = view["take"], view["cam"]
        if name not in take_cache:
            try:
                take_cache[name] = takes.Take(name)
            except FileNotFoundError:
                take_cache[name] = None
        take = take_cache[name]
        if take is None:
            continue
        streams = [("bg", kind) for kind in ("rgb", "depth", "gbuffer_b", "gbuffer_c")]
        streams += [("fg", "mask_full"), ("comp", "mask_visible")]
        if all(Path(take.path(run, cam, kind)).is_file() for run, kind in streams) and any(
            Path(take.path("bg", cam, kind)).is_file() for kind in ("normals", "gbuffer_a")
        ):
            available.add(vi)
    candidate = [row for row in candidate if row["view"] in available]
    print("Usable views with all four targets:", dict(Counter(views[vi]["split"] for vi in available)), flush=True)
    selected, by_view = joint_lora.select_views(views, candidate, counts, SEED)
    for split, count in counts.items():
        if len(selected[split]) < count:
            raise ValueError(f"Only {len(selected[split])} eligible views for {split}")
    rng = np.random.default_rng(SEED)
    groups = []
    for split, indices in selected.items():
        for vi in indices:
            actual = joint_lora.fixed_crops(by_view[vi], candidate, per_view, rng)
            rows = [candidate[i] for i in actual]
            if len({row["frame"] for row in rows}) != len(rows):
                raise ValueError("Repeated foreground anchor in one view")
            groups.append((vi, views[vi], rows))
    return groups


def decode(job):
    _, view, rows = job
    take, camera = takes.Take(view["take"]), view["cam"]
    anchors = [row["frame"] for row in rows]
    source = take.path("bg", camera, "rgb")
    if not os.path.samefile(source, view["video"]):
        raise ValueError(f"RGB source differs for {view['id']}")
    history = sorted({k for a in anchors for k in range(a - 16, a + 1)})
    all_rgb = geometry_data.scaled_frames(source, history, hw=NATIVE_HW)
    position = {i: row for row, i in enumerate(history)}
    small = [cv2.resize(frame, jepa_history.FEATURES.BASE[::-1], interpolation=cv2.INTER_AREA) for frame in all_rgb]
    sequences = [[small[position[k]] for k in range(a - 16, a + 1)] for a in anchors]
    labels = geometry_data.frames_of_take(take, camera, anchors, hw=NATIVE_HW)
    if not np.array_equal(labels["rgb"], all_rgb[[position[a] for a in anchors]]):
        raise ValueError(f"RGB anchor differs from label decode for {view['id']}")
    buffers = [
        geometry_data.scaled_frames(
            take.path("bg", camera, stream), anchors, mode="neighbor", pixel="bgr24", hw=NATIVE_HW
        )[..., ::-1]
        for stream in ("gbuffer_b", "gbuffer_c")
    ]
    full = take.mask("fg", camera, "mask_full", anchors)
    visible = take.mask("comp", camera, "mask_visible", anchors) & full
    labels.update(
        materials=np.concatenate(buffers, axis=-1),
        full=np.packbits(full.reshape(len(rows), -1), axis=1),
        visible=np.packbits(visible.reshape(len(rows), -1), axis=1),
    )
    return sequences, labels


@torch.inference_mode()
def prepare(out, counts, per_view):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    if (out / "dataset.json").is_file():
        raise FileExistsError(f"Joint dataset already exists at {out}")
    views = numbers.load_manifest(str(ARCHIVE / "manifest.json"))["views"]
    raw = read(ARCHIVE / "samples.json")["samples"]
    groups = select(views, raw, counts, per_view)
    n = sum(len(rows) for _, _, rows in groups)
    encoder, grid = semantic_targets.load_encoder()
    out.mkdir(parents=True, exist_ok=True)
    records = []
    with TemporaryDirectory(dir=out, prefix=".prepare-") as temp:
        folder = Path(temp)
        arrays = {
            key: np.lib.format.open_memmap(folder / (key + ".npy"), mode="w+", dtype=dtype, shape=(n, *shape))
            for key, (shape, dtype) in ARRAYS.items()
        }
        with ThreadPoolExecutor(max_workers=4) as pool:
            decoded = jepa_history.FEATURES.ahead(pool, decode, groups, depth=5)
            for step, ((vi, view, rows), (sequences, labels)) in enumerate(zip(groups, decoded, strict=True), 1):
                start = len(records)
                for key in ARRAYS.keys() - {"blocks"}:
                    arrays[key][start : start + len(rows)] = labels[key]
                camera = camhead.targets(ground.GroundCamera(*view["numbers"])).tolist()
                for j, (sequence, row) in enumerate(zip(sequences, rows, strict=True)):
                    arrays["blocks"][start + j] = (
                        jepa_history.encode_blocks(encoder, grid, sequence).blocks[0].cpu().numpy()
                    )
                    records.append(
                        dict(
                            view=vi,
                            id=view["id"],
                            site=view["site"],
                            town=view["town"],
                            split=view["split"],
                            frame=row["frame"],
                            crop=row["index"],
                            kind=row["kind"],
                            object=row["object"],
                            side=row["side"],
                            camera=camera,
                        )
                    )
                if step % 16 == 0 or step == len(groups):
                    print(f"Prepared {step}/{len(groups)} views, {len(records)}/{n} aligned frames", flush=True)
        for array in arrays.values():
            array.flush()
        arrays.clear()
        for file in folder.iterdir():
            file.replace(out / file.name)
        write(
            out / "dataset.json",
            dict(
                hw=list(NATIVE_HW),
                seed=SEED,
                views=counts,
                counts=dict(Counter(r["split"] for r in records)),
                history="consecutive 8+8+1",
                n=n,
                samples=records,
            ),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train-views", type=int, default=384)
    p.add_argument("--val-views", type=int, default=48)
    p.add_argument("--test-views", type=int, default=72)
    p.add_argument("--per-view", type=int, default=2)
    args = p.parse_args()
    prepare(args.out, {"train": args.train_views, "val": args.val_views, "eval": args.test_views}, args.per_view)


if __name__ == "__main__":
    main()
