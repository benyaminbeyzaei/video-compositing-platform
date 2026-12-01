"""Earlier specialist checkpoints evaluated on the identical DIODE validation set."""

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from . import diode_benchmark as B

ROOT = B.ROOT
OLD_METRIC = ROOT / "data/metric3d_benchmark_20261116_2002"
OLD_OTHER = ROOT / "data/moge_dsine_benchmark_20261117_1117"
INTRINSICS = [886.81, 927.06, 512.0, 384.0]


def resize_prediction(depth, normals, hw, clamp_depth=True, as_tensor=False):
    result = {}
    if depth is not None:
        depth = F.interpolate(depth.float(), hw, mode="bilinear", align_corners=False)[0, 0]
        if as_tensor:
            result["depth"] = depth.clamp_min(0.05) if clamp_depth else depth
        else:
            depth = depth.cpu().numpy()
            assert np.isfinite(depth).all()
            result["nonpositive_depth_pixels"] = int((depth <= 0).sum())
            result["depth"] = np.maximum(depth, 0.05) if clamp_depth else depth
    normals = F.normalize(F.interpolate(normals.float(), hw, mode="bilinear", align_corners=False), dim=1)
    if as_tensor:
        result["normals"] = normals[0]
    else:
        result["normals"] = normals[0].permute(1, 2, 0).cpu().numpy()
        assert np.isfinite(result["normals"]).all()
    return result


def load_metric():
    from .metric3d_benchmark import preprocess

    sys.path.insert(0, str(OLD_METRIC / "official"))
    import hubconf

    model = hubconf.metric3d_vit_large(pretrain=False)
    path = OLD_METRIC / "metric_depth_vit_large_800k.pth"
    weights = torch.load(path, map_location="cpu", weights_only=False)["model_state_dict"]
    loaded = model.load_state_dict(weights, strict=False)
    assert set(loaded.missing_keys) <= {"depth_model.encoder.mask_token"} and not loaded.unexpected_keys
    del weights
    model = model.cuda().eval()

    def infer(rgb, intrinsics=INTRINSICS, output_hw=None, clamp_depth=True, predicted_intrinsics=None, as_tensor=False):
        x, scale, pad = preprocess(rgb)
        with torch.autocast("cuda", dtype=torch.float16):
            depth, _, extra = model.inference({"input": x.cuda()})
        top, bottom, left, right = pad
        depth = depth.float()[..., top : 616 - bottom, left : 1064 - right] * scale / 1000
        normal = extra["prediction_normal"][:, :3].float()[..., top : 616 - bottom, left : 1064 - right]
        options = {"metric3d_known_K": intrinsics[0]}
        if predicted_intrinsics is not None:
            options["metric3d_predicted_K"] = predicted_intrinsics[0]
        return {
            name: resize_prediction(depth * focal, normal, output_hw or rgb.shape[:2], clamp_depth, as_tensor)
            for name, focal in options.items()
        }

    return infer, dict(
        checkpoint=str(path),
        checkpoint_sha256=B.digest(path),
        variant="metric3d_vit_large",
        input="official 616x1064 letterbox",
        precision="FP16 autocast",
        camera="published DIODE fx with official canonical-depth conversion",
        normal_to_optical="identity",
        missing_keys=list(loaded.missing_keys),
    )


def load_moge():
    sys.path.insert(0, str(OLD_OTHER / "moge_official"))
    from moge.model.v2 import MoGeModel
    import utils3d_moge as u3

    plane = u3.np.depth_map_to_normal_map(
        np.ones((9, 9), np.float32), intrinsics=np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1]], np.float32)
    )
    assert np.allclose(plane[4, 4], [0, 0, -1])
    path = OLD_OTHER / "moge2_vitb_normal.pt"
    weights = torch.load(path, map_location="cpu", weights_only=True)
    model = MoGeModel(**weights["model_config"])
    model.load_state_dict(weights["model"], strict=True)
    del weights
    model = model.cuda().eval()

    def infer(rgb, intrinsics=INTRINSICS, output_hw=None, clamp_depth=True, predicted_intrinsics=None, as_tensor=False):
        x = torch.from_numpy(rgb.copy()).cuda().permute(2, 0, 1).float() / 255
        outputs = {}
        options = {"moge_default": None, "moge_known_FOV": intrinsics[0]}
        if predicted_intrinsics is not None:
            options["moge_predicted_FOV"] = predicted_intrinsics[0]
        forward = model.forward
        first = None

        def shared_forward(*args, **kwargs):
            nonlocal first
            if first is None:
                first = forward(*args, **kwargs)
            # Official inference shifts the point map in place for each camera option.
            return dict(first, points=first["points"].clone())

        model.forward = shared_forward
        try:
            for name, focal in options.items():
                fov = None if focal is None else math.degrees(2 * math.atan(rgb.shape[1] / (2 * focal)))
                result = model.infer(x, resolution_level=9, apply_mask=False, fov_x=fov, use_fp16=True)
                value = resize_prediction(
                    result["depth"][None, None],
                    result["normal"].permute(2, 0, 1)[None],
                    output_hw or rgb.shape[:2],
                    clamp_depth,
                    as_tensor,
                )
                if not as_tensor:
                    value["predicted_valid"] = result["mask"].cpu().numpy()
                outputs[name] = value
        finally:
            model.forward = forward
        return outputs

    return infer, dict(
        checkpoint=str(path),
        checkpoint_sha256=B.digest(path),
        variant="MoGe2 ViT-B normal",
        input="native RGB; resolution_level=9, 3600 tokens",
        precision="official use_fp16=True",
        camera="default estimated FOV and separate published-K FOV variant",
        normal_to_optical="identity, checked on analytic plane",
        apply_mask=False,
        intrinsics_note="known FOV supplies fx only; MoGe assumes square pixels, DIODE fx and fy differ",
    )


def load_dsine():
    sys.path.insert(0, str(OLD_OTHER / "dsine_official"))
    import geffnet

    create = geffnet.create_model
    geffnet.create_model = lambda *a, **kw: create(*a, **dict(kw, pretrained=False))
    from models.dsine.v02 import DSINE_v02
    from utils.utils import get_padding

    args = SimpleNamespace(
        NNET_encoder_B=5,
        NNET_decoder_NF=2048,
        NNET_decoder_BN=False,
        NNET_decoder_down=8,
        NNET_learned_upsampling=True,
        NRN_prop_ps=5,
        NRN_num_iter_train=5,
        NRN_num_iter_test=5,
        NRN_ray_relu=True,
        NNET_output_dim=3,
        NNET_feature_dim=64,
        NNET_hidden_dim=64,
    )
    model = DSINE_v02(args)
    path = OLD_OTHER / "dsine.pt"
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"], strict=True)
    model = model.cuda().eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda")[None, :, None, None]

    def infer(rgb, intrinsics=INTRINSICS, output_hw=None, predicted_intrinsics=None, as_tensor=False):
        h, w = rgb.shape[:2]
        left, right, top, bottom = get_padding(h, w)
        x = torch.from_numpy(rgb.copy()).cuda().permute(2, 0, 1)[None].float() / 255
        x = (F.pad(x, (left, right, top, bottom), value=0) - mean) / std
        options = {"dsine_known_K": intrinsics}
        if predicted_intrinsics is not None:
            options["dsine_predicted_K"] = predicted_intrinsics
        results = {}
        for name, (fx, fy, cx, cy) in options.items():
            k = torch.tensor([[fx, 0, cx + left], [0, fy, cy + top], [0, 0, 1]], device="cuda")[None]
            normals = -model(x, intrins=k, mode="test")[-1][:, :3, top : top + h, left : left + w]
            results[name] = resize_prediction(None, normals, output_hw or (h, w), as_tensor=as_tensor)
        return results

    return infer, dict(
        checkpoint=str(path),
        checkpoint_sha256=B.digest(path),
        variant="DSINE_v02 exp001_cvpr2024",
        input="native 768x1024 RGB, official 32-multiple padding",
        precision="official FP32",
        camera="published DIODE fx,fy,cx,cy",
        normal_to_optical="negate, as in previous source-verified benchmark",
        strict_weights=True,
        constructor="pretrained=False avoids redundant ImageNet download; full task checkpoint loaded strictly",
    )


def score_prediction(pred, gt, valid, normal, nv):
    if "depth" in pred:
        result = B.score(pred, gt, valid, normal, nv)
        result["nonpositive_depth_pixels_before_clamp"] = pred["nonpositive_depth_pixels"]
    else:
        mask = valid & np.isfinite(gt) & (gt > 0.5) & (gt < 100) & nv
        result = dict(normals_0_5_to_100m=B.normal_metrics(pred["normals"], normal, mask))
    if "predicted_valid" in pred:
        mask = valid & (gt > 0.5) & (gt < 100)
        result["predicted_mask_coverage_percent"] = float(100 * pred["predicted_valid"][mask].mean())
    return result


def run(args):
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    torch.backends.cudnn.benchmark = False
    out = args.out / args.stage
    out.mkdir(parents=True, exist_ok=True)
    infer, config = {"metric3d": load_metric, "moge": load_moge, "dsine": load_dsine}[args.stage]()
    protocol = dict(
        model=config,
        scoring="identical compositor.diode_benchmark score functions, supplied masks, native GT, per-image mean",
        normal_GT_to_optical=[1, -1, -1],
        intrinsics=INTRINSICS,
        depth_prediction_handling="finite predictions required; nonpositive depths clamped to0.05m and counted; no upper clipping",
        output_mask="no predicted-validity filtering; all GT-valid pixels scored",
        ground_truth="original floating-point depth/normals, no quantization or fitting",
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(),
        limit_per_domain=args.limit_per_domain,
        caveat="Specialist training data overlap with DIODE is not established here; zero-shot means no fine-tuning in this experiment.",
    )
    if (out / "protocol.json").exists():
        assert json.loads((out / "protocol.json").read_text()) == protocol
    B.dump(out / "protocol.json", protocol)
    paths = []
    for domain in ["indoors", "outdoor"]:
        pp = sorted((args.data / "val" / domain).rglob("*.png"))
        assert len(pp) == (325 if domain == "indoors" else 446)
        paths.extend(pp[: args.limit_per_domain] if args.limit_per_domain else pp)
    result_path = out / "per_image.jsonl"
    rows = [json.loads(x) for x in result_path.read_text().splitlines()] if result_path.exists() else []
    done = {x["id"] for x in rows}
    t0 = time.time()
    for i, path in enumerate(paths):
        key = str(path.relative_to(args.data))
        if key in done:
            continue
        rgb = np.array(Image.open(path).convert("RGB"))
        gt, valid, normal, nv = B.load_gt(path)
        with torch.inference_mode():
            if i == 0:
                for _ in range(2):
                    infer(rgb)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start = time.perf_counter()
            predictions = infer(rgb)
            torch.cuda.synchronize()
            infer_s = time.perf_counter() - start
        domain = "indoors" if "indoors" in path.parts else "outdoor"
        row = dict(
            id=key,
            domain=domain,
            scene=path.parent.parent.name,
            scan=path.parent.name,
            inference_seconds=infer_s,
            models={k: score_prediction(v, gt, valid, normal, nv) for k, v in predictions.items()},
        )
        with result_path.open("a") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
            f.flush()
        rows.append(row)
        B.dump(
            out / "progress.json",
            dict(
                completed=len(rows),
                total=len(paths),
                seconds=time.time() - t0,
                peak_gpu_gib=torch.cuda.max_memory_allocated() / 2**30,
            ),
        )
        if (i + 1) % 10 == 0 or i == 0:
            print(f"{args.stage} {i + 1}/{len(paths)} {domain} elapsed {time.time() - t0:.1f}s", flush=True)
    assert B.digest(config["checkpoint"]) == config["checkpoint_sha256"]
    B.dump(
        out / "summary.json",
        dict(
            status="complete",
            protocol=protocol,
            results=B.aggregate(rows),
            seconds=time.time() - t0,
            inference_median_seconds=float(np.median([x["inference_seconds"] for x in rows])),
            peak_gpu_gib=torch.cuda.max_memory_allocated() / 2**30,
        ),
    )


def report(args):
    own = args.ours
    rows = [json.loads(x) for x in (own / "per_image.jsonl").read_text().splitlines()]
    assert len(rows) == 771
    merged = {x["id"]: x for x in rows}
    protocols = dict(ours=json.loads((own / "protocol.json").read_text()))
    timings = {}
    earlier_provenance = dict(
        metric3d=json.loads((OLD_METRIC / "provenance.json").read_text()),
        others=json.loads((OLD_OTHER / "provenance.json").read_text()),
    )
    for stage in ["metric3d", "moge", "dsine"]:
        r = args.out / stage
        summary = json.loads((r / "summary.json").read_text())
        assert summary["status"] == "complete"
        protocols[stage] = summary["protocol"]
        expected = (
            earlier_provenance["metric3d"]["checkpoint_sha256"]
            if stage == "metric3d"
            else earlier_provenance["others"][stage]["checkpoint_sha256"]
        )
        assert summary["protocol"]["model"]["checkpoint_sha256"] == expected, "Not the earlier checkpoint"
        timings[stage] = summary["inference_median_seconds"]
        rr = [json.loads(x) for x in (r / "per_image.jsonl").read_text().splitlines()]
        assert len(rr) == len({x["id"] for x in rr}) == 771
        assert {x["id"] for x in rr} == set(merged)
        for row in rr:
            reference = merged[row["id"]]["models"]["winner"]
            for value in row["models"].values():
                for section in ["depth_0_5_to_100m", "normals_0_5_to_100m"]:
                    if value.get(section) is not None:
                        assert value[section]["pixels"] == reference[section]["pixels"], (row["id"], section)
            merged[row["id"]]["models"].update(row["models"])
    result = B.aggregate(list(merged.values()))
    B.dump(
        args.out / "comparison.json",
        dict(
            status="complete",
            images=771,
            results=result,
            protocols=protocols,
            specialist_inference_median_seconds=timings,
            same_GT_pixel_masks_verified=True,
            exact_earlier_checkpoints_verified=True,
            earlier_baseline_provenance=earlier_provenance,
            caution="same GT pixels and metrics; each model uses its earlier quality-oriented native inference settings, not equal compute; training overlap unknown",
        ),
    )
    with (args.out / "comparison.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "domain",
                "model",
                "images",
                "depth_mae_m",
                "depth_abs_rel",
                "delta1_percent",
                "normal_mean_deg",
                "GT_median_aligned_depth_mae_diagnostic_m",
            ]
        )
        for domain, models in result.items():
            for name, value in models.items():
                d = value.get("depth_0_5_to_100m") or {}
                n = value.get("normals_0_5_to_100m") or {}
                al = value.get("median_aligned_depth_diagnostic") or {}
                writer.writerow(
                    [
                        domain,
                        name,
                        value["images"],
                        d.get("mae_m"),
                        d.get("abs_rel"),
                        d.get("delta1_percent"),
                        n.get("mean_deg"),
                        al.get("mae_m"),
                    ]
                )
    print((args.out / "comparison.csv").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["metric3d", "moge", "dsine", "report"])
    parser.add_argument("--data", type=Path, default=ROOT / "data/diode")
    parser.add_argument("--ours", type=Path, default=ROOT / "data/diode/benchmark_20261117")
    parser.add_argument("--out", type=Path, default=ROOT / "data/diode/baselines_20261117")
    parser.add_argument("--limit-per-domain", type=int)
    parser.add_argument("--memory-fraction", type=float, default=0.45)
    args = parser.parse_args()
    report(args) if args.stage == "report" else run(args)
