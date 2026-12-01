"""Fixed-subset, GT-supervised evaluation of official pretrained Metric3Dv2.

Three explicit stages allow the specialist dependencies to stay in isolation.
No training or runtime checkpoint is modified.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/geometry_labels"
STEP = 100 / 255


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False))


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def source_hashes():
    paths = list(json.loads((ROOT / "data/geometry_training/source_checkpoints.json").read_text()))
    paths += ["data/geometry_training/geometry.pt", "data/geometry_training/geometry_regression.pt"]
    return {p: digest(ROOT / p) for p in paths}


def select_samples(samples, views):
    """Seeded round-robin across source, town and role within fixed split quotas."""
    rng = np.random.default_rng(20261116)
    selected = []
    for split, count in [("val", 20), ("eval", 50), ("eval_town", 30)]:
        groups = defaultdict(list)
        for i, s in enumerate(samples):
            if s["split"] == split:
                v = views[s["view"]]
                groups[(s["source"], v.get("town"), v.get("role"), bool(s["normal_pixels"]))].append(i)
        for g in groups.values():
            rng.shuffle(g)
        keys = sorted(groups, key=str)
        rng.shuffle(keys)
        added = 0
        while added < count:
            for key in keys:
                if groups[key] and added < count:
                    selected.append(groups[key].pop())
                    added += 1
    assert len(set(selected)) == 100
    assert all(samples[i]["split"] != "train" for i in selected)
    return selected


def prepare(out):
    from . import geometry_data as GD, geometry_head as G, camhead as C, takes as T, places as P

    out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(0.55)
    info = json.loads((DATA / "samples.json").read_text())
    views = json.loads((DATA / "manifest.json").read_text())["views"]
    ids = select_samples(info["samples"], views)
    rows = []
    for i in ids:
        s = info["samples"][i]
        v = views[s["view"]]
        rows.append(
            dict(
                sample_index=i,
                **s,
                town=v.get("town"),
                role=v.get("role"),
                take=v["take"],
                cam=v["cam"],
                W=v["W"],
                H=v["H"],
            )
        )
    dump(
        out / "sample_plan.json",
        dict(
            seed=20261116,
            selection="fixed split quotas; seeded round robin across source/town/role/normal-label strata; no prediction-dependent selection",
            split_quotas=dict(val=20, eval=50, eval_town=30),
            samples=rows,
            strata=dict(
                Counter(
                    "|".join(map(str, (s["split"], s["source"], s["town"], s["role"], bool(s["normal_pixels"]))))
                    for s in rows
                )
            ),
        ),
    )
    dump(out / "source_hashes_before.json", source_hashes())
    arrays = {
        k: np.load(DATA / (k + ".npy"), mmap_mode="r") for k in ["rgb", "depth", "normals", "normal_valid", "tokens"]
    }
    for key in ["rgb", "depth", "normals", "normal_valid"]:
        np.save(out / (key + ".npy"), arrays[key][ids])
    head, _ = G.load(ROOT / "data/geometry_training/geometry.pt", "cuda")
    camera, _ = C.load(ROOT / "data/camhead/head.pt", "cuda")
    (out / "ours").mkdir(exist_ok=True)
    (out / "native_rgb").mkdir(exist_ok=True)
    times = []
    for j, row in enumerate(rows):
        v = views[row["view"]]
        take = P.Place(v["take"]) if v["source"] == "place" else T.Take(v["take"])
        intrinsic = take.intrinsics(v["cam"])
        row["recorded_intrinsics"] = intrinsic
        t0 = time.perf_counter()
        native = GD.scaled_frames(take.path("bg", v["cam"], "rgb"), [row["frame"]], hw=(take.H, take.W))[0]
        row["native_decode_seconds"] = time.perf_counter() - t0
        np.save(out / "native_rgb" / ("%03d.npy" % j), native)
        rgb = torch.from_numpy(np.array(arrays["rgb"][row["sample_index"]])).cuda().permute(2, 0, 1)[None].float() / 255
        tokens = torch.from_numpy(np.array(arrays["tokens"][row["view"]])).cuda()[None]
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            y = camera(C.pool_tokens(tokens, 24, 42)).float()
            row["predicted_focal_px_native"] = take.H * float(y[0, 2].exp())
            for _ in range(3 if j == 0 else 0):
                head(tokens, rgb)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            pred = head(tokens, rgb)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        np.savez_compressed(
            out / "ours" / ("%03d.npz" % j),
            depth=pred["depth"][0, 0].float().cpu().numpy(),
            normals=pred["normals"][0].float().cpu().numpy(),
        )
        print("prepared %d/100 %s" % (j + 1, row["id"]), flush=True)
    plan = json.loads((out / "sample_plan.json").read_text())
    plan["samples"] = rows
    dump(out / "sample_plan.json", plan)
    dump(
        out / "ours_timing.json",
        dict(
            seconds=times,
            median_seconds=float(np.median(times)),
            p90_seconds=float(np.percentile(times, 90)),
            scope="geometry head only, existing cached JEPA tokens; excludes encoder, frame decode, camera head and transfer",
            dtype="autocast fp16",
            batch=1,
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        ),
    )


def preprocess(rgb):
    """Official hub example: aspect preserving resize + mean padding to 616x1064."""
    import cv2

    ih, iw = 616, 1064
    h, w = rgb.shape[:2]
    scale = min(ih / h, iw / w)
    resized = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR)
    rh, rw = resized.shape[:2]
    ph, pw = ih - rh, iw - rw
    pad = (ph // 2, ph - ph // 2, pw // 2, pw - pw // 2)
    padded = cv2.copyMakeBorder(resized, *pad, cv2.BORDER_CONSTANT, value=[123.675, 116.28, 103.53])
    image = torch.from_numpy(padded.transpose(2, 0, 1).copy()).float()
    image = (image - torch.tensor([123.675, 116.28, 103.53])[:, None, None]) / torch.tensor([58.395, 57.12, 57.375])[
        :, None, None
    ]
    return image[None], scale, pad


def infer(out):
    import sys

    sys.path.insert(0, str(out / "official"))
    import hubconf

    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(0.60)
    torch.backends.cudnn.benchmark = False
    model = hubconf.metric3d_vit_large(pretrain=False)
    checkpoint = out / "metric_depth_vit_large_800k.pth"
    weights = torch.load(checkpoint, map_location="cpu", weights_only=False)["model_state_dict"]
    # Official hub loader uses strict=False: released weights omit the unused
    # DINO masked-training token. Fail for every other unexpected discrepancy.
    load = model.load_state_dict(weights, strict=False)
    assert set(load.missing_keys) <= {"depth_model.encoder.mask_token"}, load
    assert not load.unexpected_keys, load
    del weights
    model = model.cuda().eval()
    rows = json.loads((out / "sample_plan.json").read_text())["samples"]
    (out / "metric3d").mkdir(exist_ok=True)
    timings = []
    # Warm the complete joint predictor at official resolution, batch one.
    x, _, _ = preprocess(np.load(out / "native_rgb/000.npy"))
    x = x.cuda()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for _ in range(3):
            model.inference({"input": x})
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    failures = []
    for j, row in enumerate(rows):
        if (out / "metric3d" / ("%03d.npz" % j)).exists():
            continue
        try:
            rgb = np.load(out / "native_rgb" / ("%03d.npy" % j))
            t0 = time.perf_counter()
            image, scale, pad = preprocess(rgb)
            preprocess_s = time.perf_counter() - t0
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            image = image.cuda()
            torch.cuda.synchronize()
            transfer_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                depth, confidence, outputs = model.inference({"input": image})
            torch.cuda.synchronize()
            inference_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            top, bottom, left, right = pad
            d = depth.float()[..., top : 616 - bottom, left : 1064 - right]
            n = outputs["prediction_normal"][:, :3].float()[..., top : 616 - bottom, left : 1064 - right]
            # Same evaluation grid as the trained head. No sign fitting/normal flipping.
            d = F.interpolate(d, (384, 672), mode="bilinear", align_corners=False)[0, 0]
            n = F.normalize(F.interpolate(n, (384, 672), mode="bilinear", align_corners=False), dim=1)[0]
            d = d.cpu().numpy()
            n = n.cpu().numpy()
            postprocess_s = time.perf_counter() - t0
            assert np.isfinite(d).all() and np.isfinite(n).all()
            # Canonical depth retained; intrinsics affect only official final scalar.
            np.savez_compressed(out / "metric3d" / ("%03d.npz" % j), canonical_depth=d, normals=n, resize_scale=scale)
            timings.append(
                dict(
                    index=j,
                    preprocess_s=preprocess_s,
                    transfer_s=transfer_s,
                    inference_s=inference_s,
                    postprocess_s=postprocess_s,
                )
            )
            dump(
                out / "metric3d_timing.json",
                dict(
                    samples=timings,
                    batch=1,
                    warmup=3,
                    input_hw=[616, 1064],
                    dtype="autocast fp16",
                    max_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                    max_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                    torch=torch.__version__,
                    gpu=torch.cuda.get_device_name(),
                    state_dict_missing=list(load.missing_keys),
                    state_dict_unexpected=list(load.unexpected_keys),
                ),
            )
            print("Metric3D %d/100 %.3fs" % (j + 1, inference_s), flush=True)
        except Exception as e:
            failures.append(dict(index=j, error=repr(e)))
            dump(out / "failures.json", failures)
            raise
    dump(out / "failures.json", failures)


def aligned_prediction(pred, target, mask):
    """Per-image GT least-squares affine depth diagnostic, never main scores."""
    x = pred[mask].astype(np.float64)
    y = target[mask].astype(np.float64)
    xc = x - x.mean()
    yc = y - y.mean()
    a = float(np.dot(xc, yc) / max(1e-12, np.dot(xc, xc)))
    b = float(y.mean() - a * x.mean())
    return a * pred + b, a, b


def sums_for(depth, normals, target, gt_normal, depth_mask, normal_mask):
    err = (depth - target)[depth_mask].astype(np.float64)
    n = int(depth_mask.sum())
    nn = int(normal_mask.sum())
    angles = np.degrees(np.arccos(np.clip((normals * gt_normal).sum(0), -1, 1)))[normal_mask]
    return dict(
        depth_pixels=n,
        abs=float(np.abs(err).sum()),
        sq=float(np.square(err).sum()),
        rel=float((np.abs(err) / target[depth_mask]).sum()),
        within_code=int((np.abs(err) <= STEP).sum()),
        normal_pixels=nn,
        angle=float(angles.sum(dtype=np.float64)),
        under_11_25=int((angles < 11.25).sum()),
    )


def aggregate(rows):
    keys = ["depth_pixels", "abs", "sq", "rel", "within_code", "normal_pixels", "angle", "under_11_25"]
    s = {k: sum(r[k] for r in rows) for k in keys}
    n = max(1, s["depth_pixels"])
    nn = s["normal_pixels"]
    return dict(
        images=len(rows),
        depth_pixels=s["depth_pixels"],
        depth_mae_m=s["abs"] / n if s["depth_pixels"] else None,
        depth_rmse_m=math.sqrt(s["sq"] / n) if s["depth_pixels"] else None,
        depth_abs_rel=s["rel"] / n if s["depth_pixels"] else None,
        depth_within_one_code_percent=100 * s["within_code"] / n if s["depth_pixels"] else None,
        normal_pixels=nn,
        normal_mean_deg=s["angle"] / nn if nn else None,
        normal_under_11_25_percent=100 * s["under_11_25"] / nn if nn else None,
    )


def score(out):
    from scipy.ndimage import uniform_filter, maximum_filter, minimum_filter

    rows = json.loads((out / "sample_plan.json").read_text())["samples"]
    q = np.load(out / "depth.npy", mmap_mode="r")
    normal = np.load(out / "normals.npy", mmap_mode="r")
    valid = np.load(out / "normal_valid.npy", mmap_mode="r")
    results = []
    predictions = []
    coverage = []
    alignments = []
    focal = []
    (out / "masks").mkdir(exist_ok=True)
    for j, row in enumerate(rows):
        ours = np.load(out / "ours" / ("%03d.npz" % j))
        m = np.load(out / "metric3d" / ("%03d.npz" % j))
        # Recorded focal length is in native pixels, before aspect-preserving resize.
        intr = row["recorded_intrinsics"]
        fx = float(intr.get("fx", intr.get("f", 0)))
        if not fx:
            raise ValueError("unrecognized recorded intrinsics: " + str(intr))
        scale = float(m["resize_scale"])
        oracle = m["canonical_depth"] * (fx * scale / 1000)
        predicted = m["canonical_depth"] * (row["predicted_focal_px_native"] * scale / 1000)
        focal.append(
            dict(
                index=j,
                recorded=fx,
                predicted=row["predicted_focal_px_native"],
                ratio=row["predicted_focal_px_native"] / fx,
            )
        )
        target = q[j].astype(np.float32) * STEP
        gt = normal[j].astype(np.float32).transpose(2, 0, 1) / 127.5 - 1
        gt /= np.maximum(1e-6, np.linalg.norm(gt, axis=0, keepdims=True))
        dm = (q[j] > 0) & (q[j] < 255)
        nm = (valid[j] > 0) & dm
        # Canonical support 0.1..200m changes under official focal transform.
        # GT-derived COMMON mask for both intrinsics and all three predictors.
        low = max(0.05, 0.1 * fx * scale / 1000, 0.1 * row["predicted_focal_px_native"] * scale / 1000)
        high = min(254 * STEP, 200 * fx * scale / 1000, 200 * row["predicted_focal_px_native"] * scale / 1000)
        common = dm & (target >= low) & (target <= high)
        nmcommon = nm & common
        length = np.sqrt(sum(uniform_filter(gt[k] * nm, size=9, mode="constant") ** 2 for k in range(3)))
        support = uniform_filter(nm.astype(np.float32), size=9, mode="constant")
        resultant = length / np.maximum(support, 1e-6)
        contrast = maximum_filter(target, size=9) - minimum_filter(target, size=9)
        smooth = (support > 0.99) & (resultant > 0.99) & (contrast < np.maximum(1.2, 0.05 * target))
        variable = (support > 0.99) & (resultant < 0.9)
        regions = dict(
            all=np.ones_like(dm), smooth_normal_low_depth_contrast=smooth, variable_recorded_normals=variable
        )
        np.savez_compressed(
            out / "masks" / ("%03d.npz" % j),
            depth=dm,
            normal=nm,
            common_depth=common,
            common_normal=nmcommon,
            **regions,
        )
        coverage.append(
            dict(
                index=j,
                depth_pixels=int(dm.sum()),
                common_pixels=int(common.sum()),
                common_range_m=[low, high],
                normal_pixels=int(nm.sum()),
                smooth_pixels=int((smooth & nmcommon).sum()),
                variable_normal_pixels=int((variable & nmcommon).sum()),
                far_pixels=int((q[j] == 255).sum()),
            )
        )
        ps = {
            "ours": (ours["depth"], ours["normals"]),
            "metric3d_oracle": (oracle, m["normals"]),
            "metric3d_predicted_intrinsics": (predicted, m["normals"]),
        }
        for name, (d, n) in list(ps.items()):
            ad, a, b = aligned_prediction(d, target, common)
            ps[name + "_affine_diagnostic"] = (ad, n)
            alignments.append(dict(index=j, model=name, scale=a, shift_m=b))
        for name, (d, n) in ps.items():
            for scope, mask, nmask in [("common_range", common, nmcommon), ("stored_range", dm, nm)]:
                for region, r in regions.items():
                    if scope == "stored_range" and region != "all":
                        continue
                    metrics = sums_for(d, n, target, gt, mask & r, nmask & r)
                    results.append(
                        dict(
                            index=j,
                            model=name,
                            scope=scope,
                            region=region,
                            split=row["split"],
                            source=row["source"],
                            town=row["town"],
                            **metrics,
                        )
                    )
        if j in [0, 10, 20, 30, 40, 50, 60, 70, 80, 90]:
            predictions.append((j, target, gt, ours["depth"], ours["normals"], oracle, m["normals"]))
    summary = {}
    for model in sorted({r["model"] for r in results}):
        summary[model] = {}
        for scope in ["common_range", "stored_range"]:
            summary[model][scope] = {}
            for region in ["all", "smooth_normal_low_depth_contrast", "variable_recorded_normals"]:
                rr = [r for r in results if r["model"] == model and r["scope"] == scope and r["region"] == region]
                if not rr:
                    continue
                summary[model][scope][region] = {"overall": aggregate(rr)}
                for split in ["val", "eval", "eval_town"]:
                    summary[model][scope][region][split] = aggregate([r for r in rr if r["split"] == split])
    dump(out / "metrics.json", summary)
    dump(out / "per_image_sums.json", results)
    dump(out / "coverage.json", coverage)
    dump(out / "alignment_diagnostics.json", alignments)
    dump(out / "intrinsics_comparison.json", focal)
    after = source_hashes()
    before = json.loads((out / "source_hashes_before.json").read_text())
    dump(out / "source_hashes_after.json", dict(hashes=after, unchanged=before == after))
    assert before == after
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rgb = np.load(out / "rgb.npy", mmap_mode="r")
    fig, axes = plt.subplots(len(predictions), 7, figsize=(21, 3 * len(predictions)))
    titles = [
        "RGB",
        "GT depth",
        "Our depth",
        "Metric3D oracle depth",
        "GT shading normal",
        "Our normal",
        "Metric3D normal",
    ]
    for r, (j, gt, gn, od, on, md, mn) in enumerate(predictions):
        vals = [
            rgb[j],
            gt,
            od,
            md,
            gn.transpose(1, 2, 0) / 2 + 0.5,
            on.transpose(1, 2, 0) / 2 + 0.5,
            mn.transpose(1, 2, 0) / 2 + 0.5,
        ]
        for c, a in enumerate(vals):
            ax = axes[r, c]
            ax.imshow(
                a,
                cmap="turbo" if c in [1, 2, 3] else None,
                vmin=0 if c in [1, 2, 3] else None,
                vmax=100 if c in [1, 2, 3] else None,
            )
            ax.axis("off")
            if r == 0:
                ax.set_title(titles[c])
        axes[r, 0].set_title(str(j) + " " + rows[j]["id"], fontsize=7)
        if not rows[j]["normal_pixels"]:
            axes[r, 4].text(
                0.5, 0.5, "NO NORMAL GT", transform=axes[r, 4].transAxes, ha="center", bbox=dict(facecolor="white")
            )
    fig.tight_layout()
    fig.savefig(out / "qualitative.png", dpi=110)
    plt.close(fig)
    print(json.dumps({m: summary[m]["common_range"]["all"]["overall"] for m in summary}, indent=2))


def diagnose(out):
    """GT-only strata and orientation checks; never fit prediction signs."""
    plan = json.loads((out / "sample_plan.json").read_text())["samples"]
    sums = json.loads((out / "per_image_sums.json").read_text())
    raw = [
        r
        for r in sums
        if r["scope"] == "common_range" and r["region"] == "all" and not r["model"].endswith("_diagnostic")
    ]
    strata = {}
    for model in sorted({r["model"] for r in raw}):
        strata[model] = {}
        for field in ["source", "town", "role", "split"]:
            groups = defaultdict(list)
            for row in raw:
                if row["model"] == model:
                    groups[str(plan[row["index"]][field])].append(row)
            strata[model][field] = {key: aggregate(values) for key, values in groups.items()}
    dump(out / "stratified_metrics.json", strata)
    targets = np.load(out / "normals.npy", mmap_mode="r")
    names = ["front_facing_GT", "back_or_tangent_GT", "sign_invariant_diagnostic"]
    stats = {model: {region: [0.0, 0] for region in names} for model in ["ours", "metric3d"]}
    counts = [0, 0, 0]
    for j, row in enumerate(plan):
        if not row["normal_pixels"]:
            continue
        intr = row["recorded_intrinsics"]
        h, w = targets[j].shape[:2]
        y, x = np.meshgrid((np.arange(h) + 0.5) / h * row["H"], (np.arange(w) + 0.5) / w * row["W"], indexing="ij")
        rays = np.stack([(x - intr["cx"]) / intr["fx"], (y - intr["cy"]) / intr["fy"], np.ones_like(x)], 0)
        gt = targets[j].astype(np.float32).transpose(2, 0, 1) / 127.5 - 1
        gt /= np.maximum(1e-6, np.linalg.norm(gt, axis=0, keepdims=True))
        valid = np.load(out / "masks" / ("%03d.npz" % j))["common_normal"]
        front = (gt * rays).sum(0) < 0
        for model in stats:
            pred = np.load(out / model / ("%03d.npz" % j))["normals"]
            dot = (gt * pred).sum(0).clip(-1, 1)
            angle = np.degrees(np.arccos(dot))
            for region, mask in [("front_facing_GT", valid & front), ("back_or_tangent_GT", valid & ~front)]:
                stats[model][region][0] += float(angle[mask].sum(dtype=np.float64))
                stats[model][region][1] += int(mask.sum())
            stats[model]["sign_invariant_diagnostic"][0] += float(
                np.degrees(np.arccos(abs(dot)))[valid].sum(dtype=np.float64)
            )
            stats[model]["sign_invariant_diagnostic"][1] += int(valid.sum())
            if model == "metric3d":
                counts[0] += int(valid.sum())
                counts[1] += int((valid & front).sum())
                counts[2] += int((valid & ((pred * rays).sum(0) < 0)).sum())
    dump(
        out / "normal_orientation_diagnostics.json",
        {
            model: {region: dict(pixels=s[1], mean_deg=s[0] / s[1]) for region, s in values.items()}
            for model, values in stats.items()
        },
    )
    dump(
        out / "normal_convention_check.json",
        dict(
            normal_pixels=counts[0],
            GT_front_facing_percent=100 * counts[1] / counts[0],
            Metric3D_front_facing_percent=100 * counts[2] / counts[0],
            orientation_not_fitted=True,
            analytic_unit_tests="front wall -Z and road -Y; signed reverse is 180 degrees",
            source_convention="official ibims_dataset.py inv(K) ray reconstruction and dot(normal,point)<0; recorded shading labels may be two-sided",
        ),
    )
    paths = [
        out / "sample_plan.json",
        out / "depth.npy",
        out / "normals.npy",
        out / "normal_valid.npy",
        out / "rgb.npy",
        DATA / "samples.json",
        DATA / "manifest.json",
    ]
    dump(out / "input_hashes.json", {str(p): digest(p) for p in paths})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["prepare", "infer", "score", "diagnose"])
    p.add_argument("--out", required=True)
    a = p.parse_args()
    globals()[a.stage](Path(a.out).resolve())
