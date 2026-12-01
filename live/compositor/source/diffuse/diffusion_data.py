"""Index and read paired CARLA video layers for the diffusion compositor."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import csv
from functools import partial
import json
import os
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np

from collect import common


RELEASE = Path("data/library/training/compositing/current")
VERSION = 3
CORE_CHANNELS = 11  # background RGB, isolated foreground RGB, target RGB, foreground mask, visible mask
GBUFFER_CHANNELS = 20  # background then foreground, each with A/B/C in RGB order and depth


def read_json(path):
    return json.loads(path.read_text())


def atomic_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as file:
        temp = Path(file.name)
        try:
            json.dump(value, file, indent=2)
            file.write("\n")
            file.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def decode(path, size, count, stride, pixel_format="rgb24", scale="area", *, start=0, fps=30):
    """Decode a window of a constant-frame-rate CARLA stream."""
    width, height = size
    channels = 1 if pixel_format == "gray" else 3
    filters = f"select=not(mod(n\\,{stride})),scale={width}:{height}:flags={scale}"
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "1"]
    if start:
        # Seek between consecutive frame timestamps so container time-base rounding
        # cannot skip the requested first frame.
        cmd += ["-ss", str((start - 0.5) / fps)]
    cmd += [
        "-i",
        os.fspath(path),
        "-map",
        "0:v:0",
        "-filter_threads",
        "1",
        "-vf",
        filters,
        "-vsync",
        "0",
        "-frames:v",
        str(count),
        "-threads:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        pixel_format,
        "-",
    ]
    frame_bytes = width * height * channels
    with tempfile.TemporaryFile() as errors, subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errors) as proc:
        try:
            for index in range(count):
                raw = proc.stdout.read(frame_bytes)
                if len(raw) != frame_bytes:
                    errors.seek(0)
                    raise RuntimeError(
                        f"{path}: could not decode frame {start + index * stride}: "
                        f"{errors.read().decode(errors='replace').strip()}"
                    )
                yield np.frombuffer(raw, np.uint8).reshape(height, width, channels)
            if proc.wait():
                errors.seek(0)
                raise RuntimeError(f"{path}: {errors.read().decode(errors='replace').strip()}")
        finally:
            if proc.poll() is None:
                proc.kill()


def resize_foreground(rgb, matte, size):
    """Area-average opaque foreground colour, excluding green-screen pixels."""
    matte = (matte > 127).astype(np.float32)
    coverage = cv2.resize(matte, size, interpolation=cv2.INTER_AREA)
    colour = cv2.resize(rgb * matte[..., None], size, interpolation=cv2.INTER_AREA)
    colour /= np.maximum(coverage[..., None], 1e-6)
    return colour.round().clip(0, 255).astype(np.uint8), coverage >= 0.5


def depth_code(image, encoding):
    """Logarithmic 0–100 m conditioning code from the explicitly declared depth format."""
    metres = common.depth_to_metres(image, encoding)
    return np.rint(np.log1p(np.clip(metres, 0, 100)) * (255.0 / np.log1p(100))).astype(np.uint8)


def stream_info(path):
    stat = path.stat()
    return {"path": str(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def stage_view(item, args):
    split, row = item
    take, cam = Path(row["local_take"]).resolve(), row["camera"]
    meta = read_json(take / "meta.json")
    source_size = int(meta["width"]), int(meta["height"])
    size = args.width, args.height
    if any(a > b for a, b in zip(size, source_size)):
        raise ValueError(f"Requested size {size} exceeds source size {source_size} for {row['id']}")
    if size[0] * source_size[1] != size[1] * source_size[0]:
        raise ValueError(f"Requested size {size} must preserve the source aspect ratio for {row['id']}")
    count = (int(meta["frames"]) + args.stride - 1) // args.stride
    if args.max_frames:
        count = min(count, args.max_frames)
    bg_dir = (take / meta["bg_dir"]).resolve()
    fg_dir = take / meta.get("fg_dir", "fg")
    comp_dir = take / meta.get("comp_dir", "comp")
    bg, fg, comp = (read_json(p / "run.json") for p in (bg_dir, fg_dir, comp_dir))

    def stream(directory, name, run):
        return stream_info(Path(common.stream_path(directory, cam, name, run)))

    source_fps = float(meta["fps"])
    core = {
        "background": stream(bg_dir, "rgb", bg),
        "foreground": stream(fg_dir, "object_alone_on_green", fg),
        "matte": stream(fg_dir, "mask_alone", fg),
        "target": stream(comp_dir, "rgb", comp),
        "visible": stream(comp_dir, common.visible_names_on_disk(comp_dir, cam)[0], comp),
    }
    result = {
        "id": row["id"],
        "split": split,
        "camera": cam,
        "take": str(take),
        "frames": count,
        "fps": source_fps / args.stride,
        "source_fps": source_fps,
        "source_size": list(source_size),
        "core": core,
        "storage_profile": row["storage_profile"],
    }
    if args.rgb_only:
        return result

    fields = ["gbuffer_a", "gbuffer_b", "gbuffer_c", "depth"]
    result["gbuffer"] = [
        [stream(directory, field, run) for field in fields] for directory, run in ((bg_dir, bg), (fg_dir, fg))
    ]
    result["depth_encodings"] = [common.depth_encoding(run) for run in (bg, fg)]
    return result


def read_clip(view, size, stride, start, count, informed):
    """Read the requested window from the source videos at the manifest raster."""
    source_size = tuple(view["source_size"])
    common_args = {"count": count, "stride": stride, "start": start * stride, "fps": view["source_fps"]}
    sources = view["core"]
    shape = (count, size[1], size[0])
    core = np.empty((*shape, CORE_CHANNELS), dtype=np.uint8)
    geometry = np.empty((*shape, GBUFFER_CHANNELS), dtype=np.uint8) if informed else None

    def load(stream, output, pixel_format="rgb24", scale="area", transform=None):
        with closing(decode(stream["path"], size, pixel_format=pixel_format, scale=scale, **common_args)) as frames:
            for i, image in enumerate(frames):
                output[i] = image if transform is None else transform(image)

    def load_foreground():
        if size == source_size:
            load(sources["foreground"], core[..., 3:6])
            load(sources["matte"], core[..., 9], "gray", transform=threshold_mask)
            return
        with (
            closing(decode(sources["foreground"]["path"], source_size, **common_args)) as colours,
            closing(decode(sources["matte"]["path"], source_size, pixel_format="gray", **common_args)) as masks,
        ):
            for i, (colour, mask) in enumerate(zip(colours, masks, strict=True)):
                core[i, ..., 3:6], core[i, ..., 9] = resize_foreground(colour, mask[..., 0], size)

    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = [
            pool.submit(load, sources["background"], core[..., :3]),
            pool.submit(load, sources["target"], core[..., 6:9]),
            pool.submit(load, sources["visible"], core[..., 10], "gray", transform=threshold_mask),
            pool.submit(load_foreground),
        ]
        if informed:
            for layer, (streams, encoding) in enumerate(zip(view["gbuffer"], view["depth_encodings"], strict=True)):
                for channel, stream in enumerate(streams[:3]):
                    offset = 10 * layer + 3 * channel
                    jobs.append(pool.submit(load, stream, geometry[..., offset : offset + 3], scale="neighbor"))
                jobs.append(
                    pool.submit(
                        load,
                        streams[3],
                        geometry[..., 10 * layer + 9],
                        "bgr24",
                        "neighbor",
                        partial(depth_code, encoding=encoding),
                    )
                )
        for job in jobs:
            job.result()
    return core, geometry


def threshold_mask(image):
    return image[..., 0] > 127


def stage_cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=RELEASE, help="Compositing library release directory")
    parser.add_argument("--held-out-map", default="Town10HD")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, default=common.W)
    parser.add_argument("--height", type=int, default=common.H)
    parser.add_argument("--stride", type=int, default=3, help="Decode every Nth source frame")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-frames", type=int, help="Limit sampled frames per view for a smoke run")
    parser.add_argument("--max-views-per-split", type=int, help="Limit each split for a smoke run")
    parser.add_argument("--rgb-only", action="store_true", help="Index only the streams needed by the RGB variant")
    args = parser.parse_args()
    positive = (args.stride, args.workers, args.max_frames, args.max_views_per_split)
    if any(value is not None and value < 1 for value in positive):
        parser.error("Stride, worker count, and supplied limits must be positive")
    if any(s < 16 or s % 16 for s in (args.width, args.height)):
        parser.error("Width and height must be positive multiples of 16")
    release = args.release.resolve()
    with (release / "eligible.csv").open(newline="") as file:
        rows = {row["id"]: row for row in csv.DictReader(file)}
    folds = read_json(release / "map_holdouts.json")["folds"]
    if args.held_out_map not in folds:
        parser.error(f"Available holdout maps: {', '.join(folds)}")
    fold = folds[args.held_out_map]
    jobs = [
        (split, rows[ident])
        for split in ("train", "validation", "test")
        for ident in fold[split][: args.max_views_per_split]
    ]
    counts = {split: sum(job[0] == split for job in jobs) for split in ("train", "validation", "test")}
    if not all(counts.values()):
        parser.error(f"The selected fold must include all three splits: {counts}")
    args.output.mkdir(parents=True, exist_ok=True)
    views = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for index, view in enumerate(pool.map(partial(stage_view, args=args), jobs), 1):
            views.append(view)
            print(f"{index}/{len(jobs)} {view['split']} {view['id']} ({view['frames']} frames)", flush=True)
    path = args.output / "manifest.json"
    atomic_json(
        path,
        {
            "version": VERSION,
            "release": str(release),
            "held_out_map": args.held_out_map,
            "width": args.width,
            "height": args.height,
            "stride": args.stride,
            "has_gbuffer": not args.rgb_only,
            "counts": counts,
            "views": views,
        },
    )
    print(path, flush=True)


if __name__ == "__main__":
    stage_cli()
