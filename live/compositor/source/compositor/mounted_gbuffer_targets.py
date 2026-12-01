"""Prepare aligned 720p depth, normal, material, and base-colour buffers."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import cv2
import numpy as np
import torch

from . import geometry_data as geometry
from . import mounted_segmentation_targets as mounted


DATA = mounted.targets.OUTPUT
SOURCE = DATA / "mounted_regions/dataset.json"
OUTPUT = DATA.parent / "mounted_gbuffer_targets_20261123_720p"
STREAMS = ("depth", "gbuffer_a", "gbuffer_b", "gbuffer_c")
HW = mounted.HW
CC = geometry.T.CC
MOVING = mounted.targets.moving


def aligned_indices(clip, run, reference):
    anchors = [anchor["frame"] for anchor in clip["anchors"]]
    first, *_, last = anchors
    step = anchors[1] - first
    if anchors != list(range(first, last + 1, step)):
        raise ValueError("Expected evenly spaced RGB anchors")
    selected = set(anchors)
    ticks = run["record"]["frame"]
    for anchor in clip["anchors"]:
        if anchor["simulator_frame"] != ticks[anchor["frame"]]:
            raise ValueError(f"RGB timing differs for {clip['take_id']}")
    choose = f"between(n\\,{first}\\,{last})*not(mod(n-{first}\\,{step}))"
    if reference:
        index = reference["source_video_index"]
        if ticks[index] != reference["source_sim_frame"]:
            raise ValueError(f"Exact reference timing differs for {clip['take_id']}")
        if index not in selected:
            selected.add(index)
            choose += f"+eq(n\\,{index})"
    indices = sorted(selected)
    stream_ticks = run["record"]["stream_frames"]["cam1"]
    for name in (*STREAMS, "rgb"):
        if any(stream_ticks[name][i] != ticks[i] for i in indices):
            raise ValueError(f"{name} timing differs from RGB for {clip['take_id']}")
    return indices, choose


def angular_error(world, reference, valid):
    v = world[valid]
    t = reference[valid]
    dot = (v * t).sum(axis=1) / (np.linalg.norm(v, axis=1) * np.linalg.norm(t, axis=1))
    return np.degrees(np.arccos(np.clip(dot, -1, 1)))


def compare_reference(camera, reference, q, world, normal_valid):
    depth_native = cv2.imread(str(camera / reference["depth"]["path"]), cv2.IMREAD_COLOR)
    if depth_native is None or depth_native.shape[:2] != HW:
        raise ValueError(f"Could not read exact depth at {camera}")
    true_depth = CC.depth_to_metres(depth_native, reference["depth_encoding"])
    depth_valid = (q > 0) & (q < 255)
    depth_delta = np.abs(q[depth_valid].astype(np.float32) * (100.0 / 255.0) - true_depth[depth_valid])
    result = dict(
        frame=reference["source_video_index"],
        depth_pixels=int(depth_valid.sum()),
        depth_mae_m=float(depth_delta.mean()) if depth_delta.size else None,
        depth_max_abs_m=float(depth_delta.max()) if depth_delta.size else None,
        depth_code_match=float((q == geometry.quantize_metres(true_depth)).mean()),
    )
    if "normals" in reference:
        normal_native = cv2.imread(str(camera / reference["normals"]["path"]), cv2.IMREAD_COLOR)
        if normal_native is None or normal_native.shape[:2] != HW:
            raise ValueError(f"Could not read exact normals at {camera}")
        exact = CC.normals_to_vectors(normal_native, "normals")
        length = np.linalg.norm(exact, axis=-1)
        valid = normal_valid & (length > 0.25) & (length < 1.5)
        delta = angular_error(world, exact, valid)
        result.update(
            normal_pixels=int(valid.sum()),
            normal_mean_deg=float(delta.mean()) if delta.size else None,
            normal_median_deg=float(np.median(delta)) if delta.size else None,
            normal_p95_deg=float(np.percentile(delta, 95)) if delta.size else None,
        )
    return result


def build_clip(output, source, clip):
    folder = output / "takes" / clip["take_id"]
    folder.mkdir(parents=True, exist_ok=True)
    receipt = folder / "targets.json"
    if receipt.exists():
        return MOVING.read_json(receipt)
    camera = Path(clip["rgb_video"]).parent
    run = MOVING.read_json(camera.parent / "run.json")
    if run["storage"]["depth"]["encoding"] != CC.LINEAR8_DEPTH_ENCODING:
        raise ValueError(f"Expected fixed-range depth8 for {clip['take_id']}")
    ref_path = camera / "reference.json"
    reference = MOVING.read_json(ref_path) if ref_path.is_file() else None
    indices, choose = aligned_indices(clip, run, reference)
    poses = run["record"]["cameras"]["cam1"]
    stream_files = run["stream_files"]["cam1"]
    n = len(clip["anchors"])
    shapes = dict(
        depth=(n, *HW), normals=(n, *HW, 3), normal_valid=(n, *HW), material=(n, *HW, 3), base_colour=(n, *HW, 3)
    )
    anchors = {row["frame"]: row for row in clip["anchors"]}
    records = []
    audit = None
    with TemporaryDirectory(prefix=".targets-", dir=folder) as tmp:
        files = {k: Path(tmp) / (k + ".npy") for k in shapes}
        arrays = {k: np.lib.format.open_memmap(p, mode="w+", dtype=np.uint8, shape=shapes[k]) for k, p in files.items()}
        with ExitStack() as stack:
            readers = [
                stack.enter_context(mounted.decode_frames(str(camera / stream_files[s]), choose, len(indices), "bgr24"))
                for s in STREAMS
            ]
            for frame in indices:
                depth, a, b, c = [read() for read in readers]
                q = depth[..., 0]
                world = CC.normals_to_vectors(a, "gbuffer_a")
                length = np.linalg.norm(world, axis=-1)
                surface = (q > 0) & (q < 255)
                valid = surface & (length > 0.25) & (length < 1.5)
                if reference and frame == reference["source_video_index"]:
                    audit = compare_reference(camera, reference, q, world, valid)
                if frame not in anchors:
                    continue
                i = len(records)
                normals = geometry.camera_normals(world, poses[frame])
                packed = np.clip(np.rint((normals + 1.0) * 127.5), 0, 255).astype(np.uint8)
                packed[~valid] = 128
                arrays["depth"][i] = q
                arrays["normals"][i] = packed
                arrays["normal_valid"][i] = valid.astype(np.uint8) * 255
                arrays["material"][i] = b[..., ::-1]
                arrays["base_colour"][i] = c[..., ::-1]
                anchor = anchors[frame]
                records.append(
                    dict(
                        frame=frame,
                        simulator_frame=anchor["simulator_frame"],
                        window_start=anchor["window_start"],
                        target_row=i,
                        camera_pose=poses[frame],
                        surface_pixels=int(surface.sum()),
                        normal_pixels=int(valid.sum()),
                    )
                )
        for array in arrays.values():
            array.flush()
        target_files = {}
        for k, path in files.items():
            dest = folder / path.name
            path.replace(dest)
            target_files[k] = str(dest.relative_to(output))
    result = {k: clip[k] for k in ("take_id", "group_id", "town", "map_asset", "actor_kind", "split", "rgb_video")}
    for k in ("rgb_file", "token_file"):
        if k in clip:
            result[k] = str((source.parent / clip[k]).resolve())
    result.update(
        anchors=records,
        target_files=target_files,
        source_streams={name: str(camera / stream_files[name]) for name in STREAMS},
        reference=audit,
    )
    MOVING.dump(receipt, result)
    print(f"Prepared {n} G-buffer targets for {clip['take_id']}", flush=True)
    return result


def cache_validation_inputs(output, clips):
    pending = [clip for clip in clips if "rgb_file" not in clip]
    if not pending:
        return
    encoder, grid = mounted.targets.load_encoder()
    lock = Lock()
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(mounted.cache_clip_inputs, output, clip, encoder, grid, lock) for clip in pending]
        for clip, job in zip(pending, jobs, strict=True):
            clip.update({k: str((output / p).resolve()) for k, p in job.result().items()})


def prepare(output, source, workers, validation_inputs):
    manifest = MOVING.read_json(source)
    if tuple(manifest["output_hw"]) != HW or manifest["window"] != mounted.targets.WINDOW:
        raise ValueError("Expected native 720p RGB and 16 consecutive frames")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        clips = list(pool.map(lambda clip: build_clip(output, source, clip), manifest["clips"]))
    for clip in clips:
        receipt = output / "takes" / clip["take_id"] / "inputs.json"
        if receipt.exists():
            clip.update({k: str((output / p).resolve()) for k, p in MOVING.read_json(receipt).items()})
        meta = MOVING.read_json(Path(clip["rgb_video"]).parents[1] / "meta.json")
        clip["intrinsics"] = meta["views"]["cam1"]["intrinsics"]
    if validation_inputs:
        cache_validation_inputs(output, clips)
    counts = {}
    for split in ("train", "held_out"):
        rows = [row for clip in clips if clip["split"] == split for row in clip["anchors"]]
        counts[split] = dict(
            targets=len(rows),
            pixels=len(rows) * HW[0] * HW[1],
            surface_pixels=sum(x["surface_pixels"] for x in rows),
            normal_pixels=sum(x["normal_pixels"] for x in rows),
        )
    MOVING.dump(
        output / "dataset.json",
        dict(
            output_hw=HW,
            window=manifest["window"],
            held_out_town=manifest["held_out_town"],
            format=dict(
                depth="uint8; metres = code * 100/255",
                normals="uint8 HWC; camera right, down, forward; decode to [-1,1] and renormalize",
                normal_valid="uint8 HW; 255 valid, 0 ignored",
                material="GBufferB uint8 HWC; metallic, specular, roughness; divide by 255",
                base_colour="GBufferC uint8 HWC; decoded RGB bytes in stored colour space",
            ),
            surface_mask="0 < depth_code < 255 for depth and material/base-colour objectives",
            source_precision="Depth is 8-bit with saturation at 100 m; GBufferA/B/C are lossy MP4",
            counts=counts,
            clips=clips,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--validation-inputs", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    prepare(args.out, args.source, args.workers, args.validation_inputs)


if __name__ == "__main__":
    main()
