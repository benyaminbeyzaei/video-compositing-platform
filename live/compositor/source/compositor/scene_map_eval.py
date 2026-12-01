"""Does the fused map beat one frame of head depth? Evaluation on a recorded moving take.

The run-time inputs of the map are the background frames and the clip's camera poses
(the brief's moving-camera case); the depth comes from a head. This script replays a
segment of a CARLA mounted take, fuses the head's depth of every `--every`th frame with
the recorded poses, and on held-out frames (never fused) compares, against the take's
label depth on static pixels:

- the head's depth of that frame alone (the single-frame yardstick),
- the map seen from that frame's pose (the model view),
- a map fused the same way from label depth (what the voxel grid can hold at best).

Labels are read for scoring and for that ceiling only; the head map never sees them.

    python -m compositor.scene_map_eval --take <mounted take dir> --start 600 --frames 300
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from collect import common as carla

from . import depth_calibration as DC, emission as E, gbuffer_abc, shared_heads
from .carla_moving_scene import optical_c2w, read_mounted_take, static_depth
from .scene_map import FusedMap, NoiseModel
from .stream import HEAD_ROOT
from .video import Reader


def head_pipeline(device):
    """The single-frame (1x1) V-JEPA geometry head of `--single-frame` relighting."""
    pipeline = shared_heads.Pipeline(HEAD_ROOT, device=device, enabled=(), history_mode="1x1")
    geometry, _ = gbuffer_abc.load(HEAD_ROOT / shared_heads.SINGLE_FRAME_GEOMETRY, device)
    pipeline.heads.add("geometry_materials", geometry.predict_frame)
    return pipeline


def errors(depth, truth, valid):
    """AbsRel, MAE and median absolute error over pixels where both are valid."""
    use = valid & (depth > 0)
    if not use.any():
        return dict(abs_rel=None, mae=None, median=None, coverage=0.0)
    diff = np.abs(depth[use] - truth[use])
    return dict(
        abs_rel=float(np.mean(diff / truth[use])),
        mae=float(diff.mean()),
        median=float(np.median(diff)),
        coverage=float(use.sum() / max(1, valid.sum())),
    )


class FrameScale:
    """One scale per frame for the head's depth.

    A moving camera takes it from points triangulated with the known poses only, and
    holds the last value between anchors: scaling frames to the map itself feeds back
    (measured: AbsRel 0.25 -> 0.41 on a car-mounted take). A static camera has no
    parallax and takes it from the map, which then cannot drift: every frame shares
    one viewpoint.
    """

    def __init__(self, mode, moving_baseline=0.05, rate=0.5):
        self.mode, self.moving_baseline, self.rate = mode, float(moving_baseline), float(rate)
        self.anchors = DC.TrackAnchors()
        self.scale, self.previous = 1.0, None

    def __call__(self, depth, rgb, pose, k, head_map):
        used = {}
        if self.mode == "none":
            return 1.0, used
        moving = self.previous is not None and np.linalg.norm(pose[:3, 3] - self.previous[:3, 3]) > self.moving_baseline
        self.previous = pose
        found = None
        if self.mode in ("tracks", "auto"):
            found, n = DC.anchor_scale(depth, self.anchors.update(rgb, pose, k))
            if found is not None:
                used["tracks"] = (found, n)
        if found is None and (self.mode == "map" or (self.mode == "auto" and not moving)) and head_map.version >= 3:
            found, n = DC.map_scale(head_map.snapshot(), depth, pose, k)
            if found is not None:
                used["map"] = (found, n)
        if found is not None:
            self.scale = float(np.exp((1 - self.rate) * np.log(self.scale) + self.rate * np.log(found)))
        return self.scale, used


def run(
    take,
    out,
    *,
    camera="cam1",
    start=600,
    frames=300,
    every=3,
    eval_every=15,
    voxel=0.25,
    max_range=40.0,
    relative=0.10,
    quadratic=0.010,
    stride=4,
    calibrate="none",
    device="cuda",
):
    take, out = Path(take), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    run_json, meta, paths = read_mounted_take(take, camera)
    intrinsic = meta["views"][camera]["intrinsics"]
    w, h, k = intrinsic["width"], intrinsic["height"], np.array(intrinsic["K"], dtype=np.float64)
    poses = run_json["record"]["cameras"][camera]
    end = min(start + frames, run_json["frames"])
    c2w = np.stack([optical_c2w(poses[i]) for i in range(start, end)])
    travel = float(np.linalg.norm(np.diff(c2w[:, :3, 3], axis=0), axis=1).sum())
    encoding = carla.depth_encoding(run_json)
    noise = NoiseModel(relative=relative, quadratic=quadratic)
    head_map = FusedMap.around_track(c2w, k, (h, w), max_range=max_range, voxel=voxel, noise=noise, device=device)
    label_map = FusedMap.around_track(
        c2w,
        k,
        (h, w),
        max_range=max_range,
        voxel=voxel,
        noise=NoiseModel(relative=0.01, quadratic=0.0, floor=0.2, edge_gain=1.0),
        device=device,
    )
    pipeline = head_pipeline(device)
    pipeline.prepare()
    scaler = FrameScale(calibrate)
    scales = []
    readers = dict(
        rgb=Reader(str(paths["rgb"]), w, h),
        depth=Reader(str(paths["depth"]), w, h, "gray"),
        instance=Reader(str(paths["instance"]), w, h),
    )
    rows, timing = [], dict(head_ms=[], integrate_ms=[], view_ms=[])
    try:
        for i in range(start, end):
            rgb = readers["rgb"].frame(i)
            fuse = (i - start) % every == 0
            score = (i - start) % eval_every == 1 and i > start + every
            if not (fuse or score):
                continue
            truth = static_depth(readers["depth"].frame(i), readers["instance"].frame(i), encoding)
            pose = c2w[i - start]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            outputs = pipeline.push(np.ascontiguousarray(rgb))
            depth = outputs["depth"][0, 0].float()
            torch.cuda.synchronize()
            timing["head_ms"].append(1000 * (time.perf_counter() - t0))
            scale, used = scaler(depth, rgb, pose, k, head_map)
            scales.append(dict(frame=i, scale=scale, **{key: list(v) for key, v in used.items()}))
            calibrated = depth * scale
            if fuse:
                frame = torch.from_numpy(np.ascontiguousarray(rgb)).to(device)
                t0 = time.perf_counter()
                head_map.integrate(calibrated, pose, k, emission=E.radiance(frame))
                torch.cuda.synchronize()
                timing["integrate_ms"].append(1000 * (time.perf_counter() - t0))
                label_map.integrate(torch.from_numpy(truth).to(device), pose, k)
            if score:
                valid = (truth > 0) & (truth < max_range)
                sub = (slice(0, None, stride),) * 2  # the pixel centres raycast_view reads
                single = errors(depth.cpu().numpy()[sub], truth[sub], valid[sub])
                single_calibrated = errors(calibrated.cpu().numpy()[sub], truth[sub], valid[sub])
                t0 = time.perf_counter()
                view = head_map.snapshot().raycast_view(pose, k, (h, w), stride=stride)
                torch.cuda.synchronize()
                timing["view_ms"].append(1000 * (time.perf_counter() - t0))
                fused = errors(view["depth"].cpu().numpy(), truth[sub], valid[sub])
                ceiling = errors(
                    label_map.snapshot().raycast_view(pose, k, (h, w), stride=stride)["depth"].cpu().numpy(),
                    truth[sub],
                    valid[sub],
                )
                # Same pixels for the fair comparison: where the head map has a surface.
                hit = view["hit"].cpu().numpy() & valid[sub]
                single_on_hit = errors(depth.cpu().numpy()[sub], truth[sub], hit)
                rows.append(
                    dict(
                        frame=i,
                        fused_views=head_map.version,
                        scale=scale,
                        single=single,
                        single_calibrated=single_calibrated,
                        fused=fused,
                        single_on_map_pixels=single_on_hit,
                        label_map=ceiling,
                    )
                )
                print(
                    f"frame {i}: fused {head_map.version:3d} views | scale {scale:.2f} | single AbsRel {single['abs_rel']:.3f} "
                    f"calibrated {single_calibrated['abs_rel']:.3f} "
                    f"MAE {single['mae']:.2f} m | map AbsRel {fused['abs_rel'] or float('nan'):.3f} "
                    f"MAE {fused['mae'] or float('nan'):.2f} m coverage {fused['coverage']:.2f} | "
                    f"label map AbsRel {ceiling['abs_rel'] or float('nan'):.3f}",
                    flush=True,
                )
    finally:
        for reader in readers.values():
            reader.close()
    mesh = head_map.snapshot().extract_mesh()
    if len(mesh.faces):
        mesh.save(out / "head_map.ply")

    def mean(key, part):
        values = [r[key][part] for r in rows if r[key][part] is not None]
        return float(np.mean(values)) if values else None

    half = len(rows) // 2
    summary = dict(
        take=str(take),
        camera=camera,
        frames=[start, end],
        fused_every=every,
        scored_every=eval_every,
        travel_m=travel,
        voxel_m=head_map.voxel,
        volume=list(head_map.shape),
        noise=dict(relative=relative, quadratic=quadratic),
        head="V-JEPA 2.1 1x1 shared geometry (shared_geometry_bc_1x1_720p.pt)",
        scoring_stride=stride,
        inputs="background frames and recorded camera poses; label depth only for scoring and the label-map ceiling",
        calibrate=calibrate,
        scales=scales,
        mean=dict(
            (key, dict(abs_rel=mean(key, "abs_rel"), mae=mean(key, "mae"), coverage=mean(key, "coverage")))
            for key in ("single", "single_calibrated", "single_on_map_pixels", "fused", "label_map")
        ),
        later_half=dict(
            (
                key,
                dict(
                    abs_rel=float(np.mean([r[key]["abs_rel"] for r in rows[half:] if r[key]["abs_rel"] is not None])),
                    mae=float(np.mean([r[key]["mae"] for r in rows[half:] if r[key]["mae"] is not None])),
                ),
            )
            for key in ("single_on_map_pixels", "fused")
        )
        if rows[half:]
        else None,
        mesh_triangles=int(len(mesh.faces)),
        timing_ms=dict((key, float(np.median(v)) if v else None) for key, v in timing.items()),
        rows=rows,
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot(rows, out / "errors.png", Path(take).name)
    return summary


def plot(rows, path, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frames = [r["frame"] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 4))
    for key, label in (
        ("single_on_map_pixels", "one frame of head depth"),
        ("fused", "fused map (head depth)"),
        ("label_map", "map fused from label depth"),
    ):
        ax.plot(frames, [r[key]["abs_rel"] for r in rows], marker="o", label=label)
    ax.set_xlabel("frame")
    ax.set_ylabel("AbsRel against label depth")
    ax.set_title(title, fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--take", type=Path, required=True)
    parser.add_argument("--camera", default="cam1")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=int, default=600)
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--every", type=int, default=3)
    parser.add_argument("--eval-every", type=int, default=15)
    parser.add_argument("--voxel", type=float, default=0.25)
    parser.add_argument("--relative", type=float, default=0.10)
    parser.add_argument("--quadratic", type=float, default=0.010)
    parser.add_argument("--calibrate", choices=("none", "map", "tracks", "auto"), default="none")
    args = parser.parse_args()
    summary = run(
        args.take,
        args.out,
        camera=args.camera,
        start=args.start,
        frames=args.frames,
        every=args.every,
        eval_every=args.eval_every,
        voxel=args.voxel,
        relative=args.relative,
        quadratic=args.quadratic,
        calibrate=args.calibrate,
    )
    print(
        json.dumps(
            dict(
                mean=summary["mean"],
                later_half=summary["later_half"],
                timing_ms=summary["timing_ms"],
                travel_m=summary["travel_m"],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
