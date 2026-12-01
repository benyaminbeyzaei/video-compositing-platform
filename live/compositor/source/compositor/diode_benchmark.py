"""Zero-shot DIODE validation of frozen CARLA geometry heads.

No DIODE training, checkpoint selection, scale calibration, or threshold tuning.
The full image is resized to the fixed head input; predictions return to native GT.
"""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from .raster import LEGACY_HW, resolution_flags

ROOT = Path(__file__).resolve().parents[1]
HW = LEGACY_HW  # Frozen JEPA input raster, independent of decoder size.
NORMAL_TO_OPTICAL = np.array([1, -1, -1], np.float32)


def dump(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def depth_metrics(pred, target, mask):
    p, t = np.asarray(pred, np.float64)[mask], np.asarray(target, np.float64)[mask]
    if not len(t):
        return None
    assert np.isfinite(p).all() and (p > 0).all()
    error = p - t
    ratio = np.maximum(p / t, t / p)
    return dict(
        pixels=int(len(t)),
        mae_m=float(np.abs(error).mean()),
        rmse_m=float(np.sqrt(np.square(error).mean())),
        abs_rel=float((np.abs(error) / t).mean()),
        log10=float(np.abs(np.log10(p) - np.log10(t)).mean()),
        delta1_percent=float(100 * (ratio < 1.25).mean()),
        delta2_percent=float(100 * (ratio < 1.25**2).mean()),
        delta3_percent=float(100 * (ratio < 1.25**3).mean()),
        signed_bias_m=float(error.mean()),
    )


def normal_metrics(pred, target, mask):
    p, t = pred[mask].astype(np.float64), target[mask].astype(np.float64)
    if not len(t):
        return None
    p /= np.maximum(np.linalg.norm(p, axis=-1, keepdims=True), 1e-8)
    t /= np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1e-8)
    angle = np.rad2deg(np.arccos(np.clip((p * t).sum(-1), -1, 1)))
    return dict(
        pixels=int(len(t)),
        mean_deg=float(angle.mean()),
        median_deg=float(np.median(angle)),
        rmse_deg=float(np.sqrt(np.square(angle).mean())),
        under_11_25_percent=float(100 * (angle < 11.25).mean()),
        under_22_5_percent=float(100 * (angle < 22.5).mean()),
        under_30_percent=float(100 * (angle < 30).mean()),
    )


def score(pred, target, depth_valid, normals, normal_valid):
    inside = depth_valid & np.isfinite(target) & (target > 0.5) & (target < 100)
    full = depth_valid & np.isfinite(target) & (target > 0.5) & (target < 350)
    scale = float(np.median(target[inside]) / np.median(pred["depth"][inside])) if inside.any() else None
    result = dict(
        depth_0_5_to_100m=depth_metrics(pred["depth"], target, inside),
        depth_0_5_to_350m=depth_metrics(pred["depth"], target, full),
        normals_0_5_to_100m=normal_metrics(pred["normals"], normals, inside & normal_valid),
        depth_valid_pixels=int(depth_valid.sum()),
        above_head_range_pixels=int((full & (target >= 100)).sum()),
        median_scale_diagnostic=scale,
    )
    result["median_aligned_depth_diagnostic"] = depth_metrics(pred["depth"] * scale, target, inside) if scale else None
    if "raw_depth" in pred:
        result["raw_regression_depth_0_5_to_100m"] = depth_metrics(pred["raw_depth"], target, inside)
    return result


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        for name, value in row["models"].items():
            groups[(row["domain"], name)].append(value)
    out = {}
    for (domain, name), values in groups.items():
        result = dict(images=len(values))
        for section in values[0]:
            items = [v[section] for v in values if v[section] is not None]
            if not items:
                result[section] = None
            elif isinstance(items[0], dict):
                # Official devkit averages per-image metrics. Pixel-weighted MAE
                # is additionally provided, rather than silently mixing protocols.
                result[section] = {k: float(np.mean([x[k] for x in items])) for k in items[0] if k != "pixels"}
                result[section]["pixels"] = sum(x["pixels"] for x in items)
                if "mae_m" in items[0]:
                    result[section]["pixel_weighted_mae_m"] = sum(x["mae_m"] * x["pixels"] for x in items) / sum(
                        x["pixels"] for x in items
                    )
            elif section.endswith("_pixels"):
                result[section] = sum(items)
            else:
                result[section] = float(np.mean(items))
        out.setdefault(domain, {})[name] = result
    return out


def paired_deltas(rows):
    """Scan-cluster bootstrap respects overlapping views within each scanner pose."""
    rng = np.random.default_rng(20261117)
    out = {}
    for domain in ["indoors", "outdoor"]:
        by_scan = defaultdict(list)
        for row in rows:
            if row["domain"] == domain:
                by_scan[(row["scene"], row["scan"])].append(row)
        if not by_scan:
            continue
        result = dict(
            scans=len(by_scan),
            sign="winner minus original; negative is better",
            uncertainty="2000 paired scan-cluster bootstrap resamples; 95% percentile interval",
        )
        for section, metric in [("depth_0_5_to_100m", "mae_m"), ("normals_0_5_to_100m", "mean_deg")]:
            groups = [
                np.array(
                    [
                        r["models"]["winner"][section][metric] - r["models"]["original"][section][metric]
                        for r in group
                        if all(r["models"][m][section] is not None for m in ["winner", "original"])
                    ]
                )
                for group in by_scan.values()
            ]
            groups = [g for g in groups if len(g)]
            values = np.concatenate(groups)
            sums, counts = np.array([g.sum() for g in groups]), np.array([len(g) for g in groups])
            ids = rng.integers(len(groups), size=(2000, len(groups)))
            boot = sums[ids].sum(1) / counts[ids].sum(1)
            result[section] = dict(
                mean_difference=float(values.mean()),
                ci95=[float(x) for x in np.percentile(boot, [2.5, 97.5])],
                winner_better_images=int((values < 0).sum()),
                images=len(values),
            )
        out[domain] = result
    return out


def load_gt(path):
    base = str(path)[:-4]
    depth = np.load(base + "_depth.npy").squeeze().astype(np.float32)
    valid = np.load(base + "_depth_mask.npy").squeeze() > 0
    normal = np.load(base + "_normal.npy").astype(np.float32)
    nv = np.isfinite(normal).all(-1) & (np.linalg.norm(normal, axis=-1) > 0.5)
    normal = normal * NORMAL_TO_OPTICAL
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-8)
    return depth, valid, normal, nv


def geometry_audit(paths):
    """Label-only check of depth convention and normal axes, never model outputs.

    Compare smooth-patch finite-difference normals against supplied normals under
    the fixed OpenGL-to-optical conversion. Report both z/range interpretations;
    this audit does not optimize intrinsics or change the benchmark protocol.
    """
    angles = defaultdict(list)
    for p in paths:
        d, valid, n, nv = load_gt(p)
        h, w = d.shape
        yy, xx = np.mgrid[:h, :w]
        ray = np.stack([(xx - 512) / 886.81, (yy - 384) / 927.06, np.ones_like(xx)], -1)
        use = valid[3:-3, 3:-3] & nv[3:-3, 3:-3] & (d[3:-3, 3:-3] > 0.5) & (d[3:-3, 3:-3] < 100)
        for neighbor in [d[3:-3, 6:], d[3:-3, :-6], d[6:, 3:-3], d[:-6, 3:-3]]:
            use &= np.abs(neighbor / d[3:-3, 3:-3].clip(0.001) - 1) < 0.01
        for mode in ["z", "range"]:
            points = ray * d[..., None]
            if mode == "range":
                points /= np.linalg.norm(ray, axis=-1, keepdims=True)
            dx = points[3:-3, 6:] - points[3:-3, :-6]
            dy = points[6:, 3:-3] - points[:-6, 3:-3]
            g = -np.cross(dx, dy)
            g /= np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), 1e-8)
            a = np.rad2deg(np.arccos(np.clip((g * n[3:-3, 3:-3]).sum(-1), -1, 1)))
            angles[(p.parts[-4], mode)].extend(a[use][::50].tolist())
    return {
        str(k): dict(median_deg=float(np.median(v)), mean_deg=float(np.mean(v)), samples=len(v))
        for k, v in angles.items()
    }


def preview(path, image, gt, valid, normal, nv, predictions):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = 2 + len(predictions)
    fig, axes = plt.subplots(2, cols, figsize=(4 * cols, 6))
    axes[0, 0].imshow(image)
    axes[0, 0].set_title("RGB")
    axes[1, 0].axis("off")
    vmax = min(100, float(np.percentile(gt[valid], 95)))
    axes[0, 1].imshow(np.ma.masked_where(~valid, gt), vmin=0, vmax=vmax, cmap="magma")
    axes[0, 1].set_title("GT depth (m)")
    axes[1, 1].imshow(np.where(nv[..., None], (normal + 1) / 2, 0))
    axes[1, 1].set_title("GT optical normals")
    for col, (name, pred) in enumerate(predictions.items(), 2):
        axes[0, col].imshow(pred["depth"], vmin=0, vmax=vmax, cmap="magma")
        axes[0, col].set_title(name + " depth")
        axes[1, col].imshow(np.clip((pred["normals"] + 1) / 2, 0, 1))
        axes[1, col].set_title(name + " normals")
    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle(path.stem)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data/diode")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repo", type=Path, default=ROOT / "data/vjepa21_probe/src/vjepa2")
    p.add_argument("--encoder", type=Path, default=ROOT / "data/vjepa21_probe/ckpt/vjepa2_1_vitb_dist_vitG_384.pt")
    p.add_argument("--original", type=Path, default=ROOT / "data/geometry_training/geometry.pt")
    p.add_argument("--winner", type=Path, default=ROOT / "data/geometry_scaling_icf/results/selected/geometry.pt")
    p.add_argument("--device", default="cuda")
    p.add_argument("--memory-fraction", type=float, default=0.18)
    p.add_argument("--limit-per-domain", type=int)
    p.add_argument("--samples-per-scan", type=int, help="Deterministic pilot with this many images from each scan")
    p.add_argument("--semantic-checkpoint", type=Path, help="Frozen semantic checkpoint for conditioned geometry heads")
    p.add_argument("--clip-frames", type=int, default=16)
    p.add_argument("--domains", nargs="+", choices=["indoors", "outdoor"], default=["indoors", "outdoor"])
    resolution_flags(p)
    a = p.parse_args(argv)
    if a.samples_per_scan is not None and (a.samples_per_scan < 1 or a.limit_per_domain):
        p.error("--samples-per-scan requires a positive count and cannot be combined with --limit-per-domain")
    torch.set_num_threads(4)
    if a.device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(a.memory_fraction)
    a.out.mkdir(parents=True, exist_ok=True)
    paths = []
    for domain in a.domains:
        domain_paths = sorted((a.data / "val" / domain).rglob("*.png"))
        if not a.limit_per_domain:
            assert len(domain_paths) == (325 if domain == "indoors" else 446), (domain, len(domain_paths))
        if a.samples_per_scan is not None:
            scans = defaultdict(list)
            for path in domain_paths:
                scans[path.parent].append(path)
            domain_paths = sorted(
                path
                for group in scans.values()
                for path in sorted(
                    group, key=lambda path: hashlib.sha256(str(path.relative_to(a.data)).encode()).digest()
                )[: a.samples_per_scan]
            )
        paths.extend(domain_paths[: a.limit_per_domain] if a.limit_per_domain else domain_paths)
    assert paths
    audit_paths = [next(x for x in paths if domain in x.parts) for domain in a.domains]
    dump(a.out / "geometry_audit.json", geometry_audit(audit_paths))
    checkpoints = dict(original=a.original, winner=a.winner)
    hashes = {k: digest(v) for k, v in checkpoints.items()}
    protocol = dict(
        dataset="DIODE official validation",
        images=len(paths),
        model_sha256=hashes,
        encoder_sha256=digest(a.encoder),
        input_hw=list(HW),
        input_transform="full RGB resized bilinearly with antialias; no crop or padding; 4:3 to fixed head aspect",
        output_transform="bilinear depth and normal upsampling to native 768x1024, normalize normals",
        temporal_input=f"{a.clip_frames} identical frames; video path, temporal mean of tokens, FP16 cached-token precision",
        depth="published floating-point depth in metres, no GT quantization; primary 0.5<GT<100m, secondary 0.5<GT<350m",
        masks="supplied depth mask, finite positive depths; normals additionally finite with magnitude>0.5",
        normals="provided camera normals [x,y,z] -> optical [x,-y,-z]; oriented errors, no per-pixel sign optimization",
        aggregation="per-image arithmetic mean matching official depth devkit; pixel-weighted MAE also reported",
        aligned_diagnostic="per-image GT median scaling, reported separately; never used for primary scores",
        training="none; all model parameters and far thresholds frozen",
        seen_status="unseen by our geometry-head training; encoder pretraining overlap is unknown",
    )
    if a.samples_per_scan is not None:
        protocol["sampling"] = "Deterministic per-scan pilot, selected by relative path hash"
        protocol["samples_per_scan"] = a.samples_per_scan
    if a.semantic_checkpoint is not None:
        protocol["semantic_checkpoint_sha256"] = digest(a.semantic_checkpoint)
    from . import geometry_head as G

    output_hw = None if a.hw == LEGACY_HW else a.hw
    heads = {k: G.load(str(v), a.device, output_hw=output_hw)[0] for k, v in checkpoints.items()}
    if any(head.output_hw for head in heads.values()):
        protocol["decoder_input_hw"] = {name: list(head.output_hw or HW) for name, head in heads.items()}
    protocol_path = a.out / "protocol.json"
    if protocol_path.exists():
        assert json.loads(protocol_path.read_text()) == protocol, "Existing output belongs to a different protocol"
    dump(protocol_path, protocol)
    from .vjepa.vj_load import load_encoder

    encoder = load_encoder(str(a.repo), str(a.encoder), a.device)[0]
    if any(head.semantic_embedding is not None for head in heads.values()):
        if a.semantic_checkpoint is None:
            p.error("A conditioned geometry head requires --semantic-checkpoint")
        from . import semantic_train

        segmenter = semantic_train.load(a.semantic_checkpoint, a.device).requires_grad_(False)
    else:
        segmenter = None
    result_path = a.out / "per_image.jsonl"
    rows = [json.loads(x) for x in result_path.read_text().splitlines()] if result_path.exists() else []
    done = {x["id"] for x in rows}
    mean = torch.tensor([0.485, 0.456, 0.406], device=a.device)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=a.device)[None, :, None, None]
    t0 = time.time()
    for index, path in enumerate(paths):
        key = str(path.relative_to(a.data))
        if key in done:
            continue
        rgb = np.array(Image.open(path).convert("RGB"))
        gt, valid, normal, nv = load_gt(path)
        source = torch.from_numpy(rgb.copy()).to(a.device).permute(2, 0, 1)[None].float() / 255
        image = F.interpolate(source, HW, mode="bilinear", align_corners=False, antialias=True)
        predictions = {}
        with (
            torch.inference_mode(),
            torch.autocast(a.device.split(":")[0], dtype=torch.float16, enabled=a.device.startswith("cuda")),
        ):
            clip = ((image - mean) / std)[:, :, None].expand(-1, -1, a.clip_frames, -1, -1).contiguous()
            tokens = encoder(clip).float().reshape(1, -1, 24 * 42, 768).mean(1).half()
            del clip
            images = {HW: image}
            predicted_labels = {}
            for name, head in heads.items():
                size = head.output_hw or HW
                if size not in images:
                    images[size] = F.interpolate(source, size, mode="bilinear", align_corners=False, antialias=True)
                model_image = images[size]
                if head.semantic_embedding is not None:
                    if size not in predicted_labels:
                        predicted_labels[size] = segmenter(tokens, model_image)[:, 1:].argmax(1) + 1
                    raw = head(tokens, model_image, segmentation=predicted_labels[size])
                else:
                    raw = head(tokens, model_image)
                pred = {}
                for k in ["depth", "raw_depth", "normals"]:
                    if k not in raw:
                        continue
                    value = F.interpolate(raw[k].float(), gt.shape, mode="bilinear", align_corners=False)
                    if k == "normals":
                        value = F.normalize(value, dim=1)
                    pred[k] = value[0].permute(1, 2, 0).cpu().numpy() if k == "normals" else value[0, 0].cpu().numpy()
                predictions[name] = pred
        domain = "indoors" if "indoors" in path.parts else "outdoor"
        row = dict(
            id=key,
            domain=domain,
            scene=path.parent.parent.name,
            scan=path.parent.name,
            models={k: score(v, gt, valid, normal, nv) for k, v in predictions.items()},
        )
        with result_path.open("a") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
            f.flush()
        rows.append(row)
        dump(a.out / "progress.json", dict(completed=len(rows), total=len(paths), seconds=time.time() - t0))
        if sum(x["domain"] == domain for x in rows) <= 2:
            preview(a.out / f"{domain}_{path.stem}.png", rgb, gt, valid, normal, nv, predictions)
        if (index + 1) % 10 == 0 or index == 0:
            print(f"{index + 1}/{len(paths)} {domain} elapsed {time.time() - t0:.1f}s", flush=True)
    assert {k: digest(v) for k, v in checkpoints.items()} == hashes
    dump(
        a.out / "summary.json",
        dict(
            status="complete",
            protocol=protocol,
            results=aggregate(rows),
            paired_deltas=paired_deltas(rows),
            peak_gpu_allocated_gib=torch.cuda.max_memory_allocated() / 2**30 if a.device.startswith("cuda") else None,
            checkpoints_unchanged=True,
            seconds=time.time() - t0,
        ),
    )
    print(json.dumps(aggregate(rows), indent=2), flush=True)


if __name__ == "__main__":
    main()
