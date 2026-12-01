"""Compare existing geometry heads and single-image baselines on moving CARLA views."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch

from . import camhead as camera
from . import geometry_data as labels
from . import geometry_head as geometry
from . import metric3d_benchmark as metrics
from . import takes
from .vjepa import vj_load, vj_views

DATA = Path(takes.DATA)
HEADS = {
    "original_carla": DATA / "geometry_training/geometry.pt",
    "shallow_carla": DATA / "geometry_scaling_icf/results/selected/geometry.pt",
    "shallow_diode": DATA / "diode_train/icf/results/geometry.pt",
}
ENCODER_REPO = DATA / "vjepa21_probe/src/vjepa2"
ENCODER_CKPT = DATA / "vjepa21_probe/ckpt/vjepa2_1_vitb_dist_vitG_384.pt"
WINDOWS = {
    "repeat16": (16, 0),
    "8x1": (8, 1),
    "8x2": (8, 2),
    "16x1": (16, 1),
    "16x2": (16, 2),
    "16x8": (16, 8),
}


def dump(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    temp.replace(path)


def indices(anchor, count, step):
    return [anchor - step * offset for offset in reversed(range(count))]


def build_plan():
    folder = DATA / "geometry_labels"
    views = json.loads((folder / "manifest.json").read_text())["views"]
    samples = json.loads((folder / "samples.json").read_text())["samples"]
    splits = defaultdict(set)
    geometry_view_ids = set()
    for sample in samples:
        view = views[sample["view"]]
        if view["source"] == "take":
            splits[view["take"]].add(sample["split"])
            geometry_view_ids.add(view["id"])

    plan = []
    for path in takes.take_dirs():
        if splits[Path(path).name] != {"eval"}:
            continue
        take = takes.Take(path)
        background = take.runs["bg"]["record"]["cameras"]
        for name in take.cams():
            poses = np.asarray(background[name], dtype=np.float64)
            delta = np.abs(poses[:, :3] - poses[0, :3]).max()
            angle = np.abs((poses[:, 3:] - poses[0, 3:] + 180) % 360 - 180).max()
            if delta <= 0.01 and angle <= 0.05:
                continue
            view_id = f"{take.id}/{name}"
            assert view_id not in geometry_view_ids
            for stream in ["rgb", "depth", take.normal_stream("bg", name)]:
                if not Path(take.path("bg", name, stream)).is_file():
                    raise FileNotFoundError(f"{view_id}: missing background {stream}")
            for fraction in [0.45, 0.75]:
                anchor = int(round(fraction * (take.n - 1)))
                assert anchor < len(poses)
                assert min(indices(anchor, count, step)[0] for count, step in WINDOWS.values()) >= 0
                k = take.intrinsics(name)
                windows = {}
                for tag, (count, step) in WINDOWS.items():
                    ii = indices(anchor, count, step)
                    change = poses[ii] - poses[anchor]
                    windows[tag] = dict(
                        indices=ii,
                        span_s=(anchor - ii[0]) / take.fps,
                        translation_m=float(np.linalg.norm(change[:, :3], axis=1).max()),
                        rotation_deg=float(np.abs((change[:, 3:] + 180) % 360 - 180).max()),
                    )
                plan.append(
                    dict(
                        id=f"{view_id}:{anchor}",
                        take=path,
                        take_id=take.id,
                        camera=name,
                        town=take.spec["map"],
                        anchor=anchor,
                        fps=take.fps,
                        intrinsics=[k[x] for x in ["fx", "fy", "cx", "cy"]],
                        width=take.W,
                        height=take.H,
                        pose=poses[anchor].tolist(),
                        windows=windows,
                    )
                )
    if not plan:
        raise RuntimeError("No moving camera views found in held-out takes")
    return plan


def decode_encoder_frames(rows, video=None):
    if video is None:
        first = rows[0]
        video = takes.Take(first["take"]).path("bg", first["camera"], "rgb")
    frame_indices = sorted({i for row in rows for w in row["windows"].values() for i in w["indices"]})
    # Match the encoder training pipeline's area decode followed by bilinear token-grid warp.
    clips = labels.scaled_frames(video, frame_indices, hw=vj_views.BASE)
    return dict(zip(frame_indices, clips))


def decode_view(rows, native_inputs=True):
    first = rows[0]
    take = takes.Take(first["take"])
    cam = first["camera"]
    anchors = [row["anchor"] for row in rows]
    video = take.path("bg", cam, "rgb")
    clips = decode_encoder_frames(rows, video)
    rgb = labels.scaled_frames(video, anchors)
    native = labels.scaled_frames(video, anchors, hw=(take.H, take.W)) if native_inputs else None
    packed = labels.scaled_frames(take.path("bg", cam, "depth"), anchors, "neighbor", "bgr24")
    depth = takes.CC.depth_to_metres(packed, takes.CC.depth_encoding(take.runs["bg"]))
    q = labels.quantize_metres(depth)
    normal_stream = take.normal_stream("bg", cam)
    encoded = labels.scaled_frames(take.path("bg", cam, normal_stream), anchors, "neighbor", "bgr24")
    world = takes.CC.normals_to_vectors(encoded, normal_stream)
    lengths = np.linalg.norm(world, axis=-1)
    targets = []
    for pos, row in enumerate(rows):
        n = labels.camera_normals(world[pos], row["pose"])
        codes = np.clip(np.rint((n + 1) * 127.5), 0, 255).astype(np.uint8)
        depth_mask = (q[pos] > 0) & (q[pos] < 255)
        normal_mask = depth_mask & (lengths[pos] > 0.25) & (lengths[pos] < 1.5)
        if native_inputs:
            n = codes.astype(np.float32) / 127.5 - 1
            n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
            targets.append(
                dict(
                    rgb=native[pos],
                    depth=q[pos].astype(np.float32) * metrics.STEP,
                    normals=n.transpose(2, 0, 1),
                    depth_mask=depth_mask,
                    normal_mask=normal_mask,
                )
            )
        else:
            targets.append(dict(depth=q[pos], normals=codes, normal_valid=normal_mask.astype(np.uint8) * 255))
    return rgb, clips, targets


def score(depth, normals, target):
    if not np.isfinite(normals).all() or (depth is not None and not np.isfinite(depth).all()):
        raise ValueError("Nonfinite model prediction")
    dm = target["depth_mask"] if depth is not None else np.zeros_like(target["depth_mask"])
    return metrics.sums_for(
        depth if depth is not None else target["depth"],
        normals,
        target["depth"],
        target["normals"],
        dm,
        target["normal_mask"],
    )


def read_json(path):
    return json.loads(path.read_text())


def run_heads(out, limit):
    out.mkdir(parents=True, exist_ok=True)
    plan = build_plan()
    plan = plan[: 2 * limit] if limit else plan
    manifest = out / "plan.json"
    if manifest.exists() and read_json(manifest) != plan:
        raise ValueError("Output already contains a different sample plan")
    dump(manifest, plan)
    groups = defaultdict(list)
    for index, row in enumerate(plan):
        groups[(row["take_id"], row["camera"])].append((index, row))
    (out / "anchors").mkdir(exist_ok=True)
    (out / "heads").mkdir(exist_ok=True)
    hashes = {name: metrics.digest(path) for name, path in HEADS.items()}
    dump(
        out / "head_protocol.json",
        dict(
            checkpoint_sha256=hashes,
            encoder_sha256=metrics.digest(ENCODER_CKPT),
            head_input_size=list(labels.HW),
            encoder_windows=WINDOWS,
            local_gpu=torch.cuda.get_device_name(),
            frames="all causal windows end at the same anchor; head RGB and ground truth use that anchor",
            sampling="two anchors at 45% and 75% for each moving view in an eval-only take, disjoint from head training",
            labels="CARLA background RGB, depth and camera-aligned normals; CARLA depth scoring mask and scale",
            comparison="single-image baselines receive the same native anchor; per-model quality settings as prior runs",
        ),
    )

    encoder = vj_load.load_encoder(str(ENCODER_REPO), str(ENCODER_CKPT))[0]
    models = {name: geometry.load(str(path), "cuda")[0] for name, path in HEADS.items()}
    warmed = set()
    jobs = list(groups.values())
    with ThreadPoolExecutor(max_workers=3) as pool, torch.inference_mode():
        pending = {}
        for j, items in enumerate(jobs):
            for next_job in range(j, min(j + 3, len(jobs))):
                if next_job not in pending:
                    pending[next_job] = pool.submit(decode_view, [row for _, row in jobs[next_job]])
            rgb, frames, targets = pending.pop(j).result()
            for offset, ((index, row), target) in enumerate(zip(items, targets)):
                hw = (row["width"], row["height"])
                grid = camera.sampling_grid(np.eye(3), vj_views.BASE[::-1], hw, vj_views.INPUT, device="cuda")[None]
                anchor_rgb = torch.from_numpy(rgb[offset]).cuda().permute(2, 0, 1)[None].float() / 255
                results = {}
                for tag, window in row["windows"].items():
                    clip = torch.from_numpy(np.stack([frames[i] for i in window["indices"]]))[None]
                    if tag not in warmed:
                        vj_views.encode(encoder, clip, grid, "cuda", pool=False)
                        warmed.add(tag)
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    tokens = vj_views.encode(encoder, clip, grid, "cuda", pool=False).half()
                    torch.cuda.synchronize()
                    elapsed_ms = 1000 * (time.perf_counter() - start)
                    results[tag] = dict(encoder_ms=elapsed_ms, models={})
                    with torch.autocast("cuda", dtype=torch.float16):
                        for name, model in models.items():
                            pred = model(tokens, anchor_rgb)
                            results[tag]["models"][name] = score(
                                pred["depth"][0, 0].cpu().numpy(), pred["normals"][0].cpu().numpy(), target
                            )
                np.savez(out / "anchors" / f"{index:03d}.npz", **target)
                dump(out / "heads" / f"{index:03d}.json", results)
            print(f"Heads {j + 1}/{len(jobs)} views", flush=True)
    assert hashes == {name: metrics.digest(path) for name, path in HEADS.items()}


def run_specialist(out, stage):
    from . import diode_baselines as baseline

    loaders = {"metric3d": baseline.load_metric, "moge": baseline.load_moge, "dsine": baseline.load_dsine}
    infer, config = loaders[stage]()
    print(f"{stage} checkpoint {config['checkpoint_sha256']}", flush=True)
    folder = out / stage
    folder.mkdir(exist_ok=True)
    plan = read_json(out / "plan.json")
    with torch.inference_mode():
        for i, row in enumerate(plan):
            with np.load(out / "anchors" / f"{i:03d}.npz") as saved:
                target = dict(saved)
            options = {"clamp_depth": False} if stage != "dsine" else {}
            pred = infer(target["rgb"], intrinsics=row["intrinsics"], output_hw=labels.HW, **options)
            result = {name: score(p.get("depth"), p["normals"].transpose(2, 0, 1), target) for name, p in pred.items()}
            dump(folder / f"{i:03d}.json", result)
            if (i + 1) % 10 == 0 or i + 1 == len(plan):
                print(f"{stage} {i + 1}/{len(plan)} frames", flush=True)
    dump(folder / "checkpoint.json", dict(path=config["checkpoint"], sha256=config["checkpoint_sha256"]))


def paired_intervals(plan, base_rows, new_rows):
    take_ids = list(dict.fromkeys(x["take_id"] for x in plan))
    membership = np.array([take_ids.index(r["take_id"]) for r in plan])
    rng = np.random.default_rng(20261123)
    draws = rng.integers(len(take_ids), size=(2000, len(take_ids)))
    out = {}
    for key, weight, name in [("abs", "depth_pixels", "depth_mae_m"), ("angle", "normal_pixels", "normal_mean_deg")]:
        weights = np.bincount(membership, weights=[r[weight] for r in base_rows])
        if weights.sum() == 0:
            continue
        delta = np.bincount(membership, weights=[b[key] - a[key] for a, b in zip(base_rows, new_rows)])
        counts = weights[draws].sum(axis=1)
        samples = delta[draws].sum(axis=1)[counts > 0] / counts[counts > 0]
        out[name] = dict(delta=float(delta.sum() / weights.sum()), ci95=np.percentile(samples, [2.5, 97.5]).tolist())
    return out


def report(out):
    plan = read_json(out / "plan.json")
    rows = defaultdict(list)
    times = defaultdict(list)
    for i, anchor in enumerate(plan):
        view = read_json(out / "heads" / f"{i:03d}.json")
        ref = view["repeat16"]["models"]["shallow_carla"]
        for tag, info in view.items():
            times[tag].append(info["encoder_ms"])
            for name, result in info["models"].items():
                assert result["depth_pixels"] == ref["depth_pixels"] and result["normal_pixels"] == ref["normal_pixels"]
                rows[name, tag].append(result)
        for stage in ["metric3d", "moge", "dsine"]:
            for name, result in read_json(out / stage / f"{i:03d}.json").items():
                assert (
                    result["depth_pixels"] in (0, ref["depth_pixels"])
                    and result["normal_pixels"] == ref["normal_pixels"]
                )
                rows[name, "image"].append(result)
    summaries = []
    for (name, tag), values in rows.items():
        result = dict(model=name, window=tag, **metrics.aggregate(values))
        if tag != "image":
            result.update(
                encoder_median_ms=float(np.median(times[tag])),
                median_span_s=float(np.median([r["windows"][tag]["span_s"] for r in plan])),
                median_translation_m=float(np.median([r["windows"][tag]["translation_m"] for r in plan])),
            )
        if tag not in ("image", "repeat16"):
            result["delta_vs_repeat16"] = paired_intervals(plan, rows[name, "repeat16"], values)
        summaries.append(result)
    dump(
        out / "summary.json",
        dict(
            status="complete",
            frames=len(plan),
            takes=len({r["take_id"] for r in plan}),
            protocol=read_json(out / "head_protocol.json"),
            paired_intervals="paired bootstrap over takes, 2,000 replicates, relative to repeated anchor image",
            baseline_checkpoints={s: read_json(out / s / "checkpoint.json") for s in ["metric3d", "moge", "dsine"]},
            results=summaries,
        ),
    )
    columns = [
        "model",
        "window",
        "images",
        "depth_mae_m",
        "depth_rmse_m",
        "depth_abs_rel",
        "depth_within_one_code_percent",
        "normal_mean_deg",
        "normal_under_11_25_percent",
        "encoder_median_ms",
        "median_span_s",
        "median_translation_m",
    ]
    with (out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summaries)
    print((out / "summary.csv").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["heads", "metric3d", "moge", "dsine", "report"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit-views", type=int, default=None)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.stage == "report":
        report(args.out)
    elif args.stage == "heads":
        run_heads(args.out, args.limit_views)
    else:
        run_specialist(args.out, args.stage)
