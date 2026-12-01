"""Aligned RGB, linear8 depth and camera-space normal labels at native 720p.

Only the existing train/val/eval/eval_town splits are used. Background-only places
supply depth at their recorded reference frame and no normal supervision.
"""

import argparse
from collections import deque, Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
import shutil
import subprocess

import numpy as np
import torch
import torch.nn.functional as F

from . import takes as T, places as P, numbers as N
from .raster import LEGACY_HW, NATIVE_HW, resolution_flags

HW = LEGACY_HW  # Raster used by explicit historical comparisons.


def scaled_frames(path, indices, mode="area", pixel="rgb24", hw=HW):
    want = sorted(set(map(int, indices)))
    selection = "+".join("eq(n\\,%d)" % i for i in want)
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-threads",
        "1",
        "-i",
        str(path),
        "-filter_threads",
        "1",
        "-vf",
        "select=%s,scale=%d:%d:flags=%s" % (selection, hw[1], hw[0], mode),
        "-vsync",
        "0",
        "-frames:v",
        str(len(want)),
        "-f",
        "rawvideo",
        "-pix_fmt",
        pixel,
        "-",
    ]
    p = subprocess.run(cmd, capture_output=True)
    expected = len(want) * hw[0] * hw[1] * 3
    if p.returncode or len(p.stdout) != expected:
        raise RuntimeError("frame decode failed: %s: %s" % (path, p.stderr.decode(errors="replace")[-250:]))
    arr = np.frombuffer(p.stdout, np.uint8).reshape(len(want), *hw, 3)
    lookup = {i: j for j, i in enumerate(want)}
    return arr[[lookup[int(i)] for i in indices]]


def quantize_metres(depth):
    return np.clip(np.rint(np.asarray(depth) * 255 / 100), 0, 255).astype(np.uint8)


def camera_normals(world, pose):
    """World vectors -> optical camera coordinates (right, down, forward)."""
    local = np.asarray(world, dtype=np.float32) @ T.CC.pose_matrix(pose)[:3, :3].astype(np.float32)
    out = np.stack([local[..., 1], -local[..., 2], local[..., 0]], axis=-1)
    return out / np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-6)


def frames_of_view(v, train_frames=4, hw=NATIVE_HW):
    if v["source"] == "place":
        take = P.Place(v["take"])
        indices = [take.reference]
        rgb = scaled_frames(take.path("bg", v["cam"], "rgb"), indices, hw=hw)
        depth = take.depth("bg", v["cam"], indices)
        depth = F.interpolate(torch.from_numpy(depth)[:, None], size=hw, mode="nearest-exact")[:, 0].numpy()
        q = quantize_metres(depth)
        normals = np.full((*q.shape, 3), 128, np.uint8)
        valid = np.zeros_like(q, np.uint8)
    else:
        take = T.Take(v["take"])
        indices = (
            list(np.rint(np.linspace(0.15 * (take.n - 1), 0.85 * (take.n - 1), train_frames)).astype(int))
            if v["split"] == "train"
            else [take.n // 2]
        )
        return frames_of_take(take, v["cam"], indices, hw)
    return dict(rgb=rgb, depth=q, normals=normals, normal_valid=valid, frames=indices)


def frames_of_take(take, cam, indices, hw=NATIVE_HW):
    rgb = scaled_frames(take.path("bg", cam, "rgb"), indices, hw=hw)
    # Nearest sampling preserves the packed bytes for legacy CARLA depth.
    packed = scaled_frames(take.path("bg", cam, "depth"), indices, "neighbor", "bgr24", hw)
    depth = T.CC.depth_to_metres(packed, T.CC.depth_encoding(take.runs["bg"]))
    q = quantize_metres(depth)
    normal_stream = take.normal_stream("bg", cam)
    encoded = scaled_frames(take.path("bg", cam, normal_stream), indices, "neighbor", "bgr24", hw)
    world = T.CC.normals_to_vectors(encoded, normal_stream)
    lengths = np.linalg.norm(world, axis=-1)
    poses = take.runs["bg"].get("record", {}).get("cameras", {}).get(cam)
    out = []
    for k, frame in enumerate(indices):
        pose = poses[min(frame, len(poses) - 1)] if poses else take.cam_pose(cam, frame)
        out.append(camera_normals(world[k], pose))
    normals = np.clip(np.rint((np.stack(out) + 1) * 127.5), 0, 255).astype(np.uint8)
    valid = ((q > 0) & (q < 255) & (lengths > 0.25) & (lengths < 1.5)).astype(np.uint8) * 255
    return dict(rgb=rgb, depth=q, normals=normals, normal_valid=valid, frames=indices)


def build(out, manifest=None, train_frames=4, threads=6, limit=None, hw=NATIVE_HW):
    torch.set_num_threads(1)
    os.makedirs(out, exist_ok=True)
    if os.listdir(out):
        raise ValueError("output must be empty")
    manifest = manifest or os.path.join(T.DATA, "occlusion_expanded", "manifest.json")
    info = N.load_manifest(manifest)
    views = info["views"]
    tokens = os.path.join(T.DATA, "occlusion")
    token_info = json.load(open(os.path.join(tokens, "tokens.json")))
    assert token_info["ids"] == [v["id"] for v in views]
    chosen = [i for i, v in enumerate(views) if not v["flags"] and v.get("split") != "buffer" and token_info["ok"][i]]
    if limit is not None:
        chosen = chosen[:limit]
    capacity = sum(train_frames if views[i]["source"] == "take" and views[i]["split"] == "train" else 1 for i in chosen)
    arrays = {
        key: np.lib.format.open_memmap(
            os.path.join(out, key + ".npy"), mode="w+", dtype=np.uint8, shape=(capacity, *hw, *tail)
        )
        for key, tail in [("rgb", (3,)), ("depth", ()), ("normals", (3,)), ("normal_valid", ())]
    }
    samples = []
    failed = []
    hist = np.zeros(256, np.float64)
    normal_sum = np.zeros(3, np.float64)
    normal_count = 0.0

    def job(i):
        try:
            return i, frames_of_view(views[i], train_frames, hw)
        except Exception as e:
            return i, str(e)

    with ThreadPoolExecutor(threads) as pool:
        pending = deque()
        for i in chosen:
            pending.append(pool.submit(job, i))
            if len(pending) < 2 * threads:
                continue
            vi, result = pending.popleft().result()
            pending.appendleft((vi, result))
            break
        # Bounded prefetch: avoid retaining an entire decoded dataset in futures.
        processed = 0

        def consume(vi, result):
            nonlocal normal_sum, normal_count, processed
            processed += 1
            if isinstance(result, str):
                failed.append([views[vi]["id"], result])
                return
            for k, frame in enumerate(result["frames"]):
                row = len(samples)
                for key, a in arrays.items():
                    a[row] = result[key][k]
                v = views[vi]
                sample_weight = 1 / len(result["frames"]) if v["split"] == "train" else 1.0
                samples.append(
                    dict(
                        view=vi,
                        id=v["id"],
                        frame=int(frame),
                        split=v["split"],
                        source=v["source"],
                        sample_weight=sample_weight,
                        normal_pixels=int((result["normal_valid"][k] > 0).sum()),
                    )
                )
                if v["split"] == "train":
                    hist[:] += sample_weight * np.bincount(result["depth"][k].ravel(), minlength=256)
                    use = result["normal_valid"][k] > 0
                    n = result["normals"][k].astype(np.float32) / 127.5 - 1
                    n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
                    normal_sum += sample_weight * n[use].sum(axis=0, dtype=np.float64)
                    normal_count += sample_weight * int(use.sum())
            if processed % 50 == 0:
                print("prepared %d/%d views, %d frames" % (processed, len(chosen), len(samples)), flush=True)

        # The initial queue contains one ready result plus the remaining futures.
        initial = list(pending)
        pending.clear()
        for item in initial:
            if isinstance(item, tuple):
                consume(*item)
            else:
                pending.append(item)
        submitted = min(len(chosen), 2 * threads)
        while pending or submitted < len(chosen):
            while submitted < len(chosen) and len(pending) < 2 * threads:
                pending.append(pool.submit(job, chosen[submitted]))
                submitted += 1
            consume(*pending.popleft().result())
    for a in arrays.values():
        a.flush()
    weights = hist.astype(float)
    weights[0] = 0
    weights[255] *= 0.25
    median = int(np.searchsorted(np.cumsum(weights), weights.sum() / 2))
    mean_normal = normal_sum / max(normal_count, 1)
    mean_normal /= max(1e-6, np.linalg.norm(mean_normal))
    metadata = dict(
        n=len(samples),
        hw=list(hw),
        samples=samples,
        failed=failed,
        train_frames=train_frames,
        counts=dict(Counter(s["split"] for s in samples)),
        depth_format="linear8_0_100m",
        depth_step_m=100 / 255,
        normals_frame="optical camera: right/down/forward; decoded sensor Y sign corrected",
        normal_target="recorded lossy-quality normal vectors, normalized and rotated; absent labels masked",
        training_depth_median_m=median * 100 / 255,
        training_mean_normal=mean_normal.tolist(),
        training_normal_pixels=normal_count,
    )
    with open(os.path.join(out, "samples.json"), "w") as f:
        json.dump(metadata, f)
    shutil.copyfile(manifest, os.path.join(out, "manifest.json"))
    os.symlink(os.path.abspath(os.path.join(tokens, "tokens.npy")), os.path.join(out, "tokens.npy"))
    shutil.copyfile(os.path.join(tokens, "tokens.json"), os.path.join(out, "tokens.json"))
    print(json.dumps({k: v for k, v in metadata.items() if k != "samples"}, indent=2), flush=True)
    return metadata


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--manifest")
    p.add_argument("--frames", type=int, default=4)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--limit", type=int)
    resolution_flags(p)
    a = p.parse_args()
    build(a.out, a.manifest, a.frames, a.threads, a.limit, a.hw)
