"""Fit and score the shared compositor on the original disjoint CARLA sites."""

import argparse
from collections import defaultdict
from itertools import chain
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from . import camhead, geometry_head, jepa_history, joint_compositor, joint_compositor_data as source
from . import mounted_gbuffer_bc, numbers, occhead, occlusion_metrics


GEOMETRY = source.ROOT / "depth_normals/checkpoints/union_8_plus_8_plus_1_720p.pt"
CAMERA = source.ROOT / "camera/checkpoints/camera.pt"
OCCLUSION = source.ROOT / "occlusion/checkpoints/expanded_occlusion.pt"
MATERIALS = source.ROOT / "gbuffer_bc/checkpoints/rgb_jepa_720p.pt"
WEIGHTS = dict(depth=2.0, normals=1.0, camera=0.20, occlusion=0.75, materials=1.0)


class Dataset:
    def __init__(self, path, device):
        self.device = device
        self.info = source.read(path / "dataset.json")
        self.rows = self.info["samples"]
        self.splits = {
            name: np.array([i for i, row in enumerate(self.rows) if row["split"] == name], dtype=np.int64)
            for name in ("train", "val", "eval")
        }
        if not all(len(idx) for idx in self.splits.values()):
            raise ValueError("All three site splits must be nonempty")
        groups = {
            name: {(self.rows[i]["town"], self.rows[i]["site"]) for i in idx} for name, idx in self.splits.items()
        }
        if groups["train"] & (groups["val"] | groups["eval"]) or groups["val"] & groups["eval"]:
            raise ValueError("Joint split shares a scene site")
        self.arrays = {name: np.load(path / (name + ".npy"), mmap_mode="r") for name in source.ARRAYS}
        if any(len(x) != len(self.rows) for x in self.arrays.values()):
            raise ValueError("Dataset arrays differ from manifest length")
        self.crops = {
            name: np.load(source.ARCHIVE / (name + ".npy"), mmap_mode="r")
            for name in ("frames", "alpha", "geom", "win", "target")
        }
        self.camera = np.array([row["camera"] for row in self.rows], dtype=np.float32)

    def batch(self, indices):
        def native(name):
            return torch.from_numpy(self.arrays[name][indices]).to(self.device)

        ids = [self.rows[i]["crop"] for i in indices]
        crops = {name: torch.from_numpy(values[ids]).to(self.device) for name, values in self.crops.items()}
        alpha = crops["alpha"][:, None].float().div_(255)
        normal = F.normalize(native("normals").permute(0, 3, 1, 2).float().div_(127.5).sub_(1), dim=1)
        return dict(
            rgb=native("rgb").permute(0, 3, 1, 2).float().div_(255),
            tokens=self.tokens(indices),
            depth=native("depth")[:, None].float(),
            normals=normal,
            normal_valid=native("normal_valid")[:, None].float().div_(255),
            materials=native("materials").permute(0, 3, 1, 2).float().div_(255),
            camera=torch.from_numpy(self.camera[indices]).to(self.device),
            crop=(crops["frames"].permute(0, 3, 1, 2).float().div_(255), alpha, crops["geom"], crops["win"]),
            target=crops["target"][:, None].float().div_(255),
        )

    def tokens(self, indices):
        return jepa_history.concatenate(torch.from_numpy(self.arrays["blocks"][indices]).to(self.device))

    def material_prior(self):
        indices = self.splits["train"]
        values = self.arrays["materials"][indices, ::16, ::16]
        codes = self.arrays["depth"][indices, ::16, ::16]
        pixels = values[(codes > 0) & (codes < 255)].astype(np.float32) / 255
        prior = np.median(pixels, axis=0)
        scale = np.maximum(np.abs(pixels - prior).mean(axis=0), 0.045)
        return prior, scale


def loss(output, batch, scale):
    depth, normals, has = geometry_head.per_image_losses(output, batch)
    mask = (batch["depth"] > 0) & (batch["depth"] < 255)
    err = F.smooth_l1_loss(output["materials"], batch["materials"], beta=0.03, reduction="none")
    material = ((err / scale) * mask).sum() / (6 * mask.sum().clamp_min(1))
    tasks = dict(
        depth=depth.mean(),
        normals=(normals * has).sum() / has.sum().clamp_min(1),
        materials=material,
        occlusion=occhead.loss(output["occlusion_logits"], batch["target"], batch["crop"][1] > 0.5),
        camera=camhead.numbers_loss(output["camera_parameters"], batch["camera"]),
    )
    return sum(value * WEIGHTS[name] for name, value in tasks.items()), tasks


class Separate:
    """Current individual streaming heads, scored on the same RGB and JEPA windows."""

    def __init__(self, device):
        self.geometry = geometry_head.load(GEOMETRY, device)[0]
        self.camera = camhead.load(CAMERA, device)[0]
        self.occlusion = occhead.load(OCCLUSION, device)[0]
        self.materials = mounted_gbuffer_bc.load(MATERIALS, device)[0]

    def __call__(self, tokens, rgb, crop):
        b, n, _ = tokens.shape
        blocks = tokens.reshape(b, n, 3, 768).transpose(1, 2)
        pooled = jepa_history.Bundle(blocks, blocks[:, 2]).one_grid()
        geom = self.geometry(tokens, rgb)
        with torch.autocast(rgb.device.type, enabled=False):
            camera = self.camera(camhead.pool_tokens(pooled, 24, 42, grid=self.camera.grid))
            context = self.occlusion.context(pooled)
        logits = self.occlusion(context, *crop)
        return dict(geom, camera_parameters=camera, occlusion_logits=logits, materials=self.materials(pooled, rgb))


@torch.inference_mode()
def evaluate(model, dataset, split, batch_size):
    sums = defaultdict(float)
    camera_rows = defaultdict(list)
    occ = []
    indices = dataset.splits[split]
    for start in range(0, len(indices), batch_size):
        ids = indices[start : start + batch_size]
        batch = dataset.batch(ids)
        with torch.autocast(dataset.device.type, dtype=torch.float16, enabled=dataset.device.type == "cuda"):
            pred = model(batch["tokens"], batch["rgb"], batch["crop"])
        q = batch["depth"]
        valid = (q > 0) & (q < 255)
        truth = q * geometry_head.STEP
        delta = (pred["depth"] - truth).abs()
        sums["pixels"] += int(valid.sum())
        sums["depth_error"] += float((delta * valid).sum())
        sums["relative"] += float((delta / truth.clamp_min(geometry_head.STEP) * valid).sum())
        n_valid = batch["normal_valid"] > 0
        angles = (pred["normals"] * batch["normals"]).sum(dim=1, keepdim=True).clamp(-1, 1).acos().rad2deg()
        sums["normal_pixels"] += int(n_valid.sum())
        sums["normal_error"] += float((angles * n_valid).sum())
        material = (pred["materials"] - batch["materials"]).abs() * valid
        for key, value in zip(mounted_gbuffer_bc.FIELDS, material.sum(dim=(0, 2, 3)).tolist(), strict=True):
            sums[key] += value
        sums["colour_squared"] += float(material[:, 3:].square().sum())
        camera = pred["camera_parameters"].float().cpu().numpy()
        probabilities = pred["occlusion_logits"].float().sigmoid()[:, 0]
        for j, i in enumerate(ids):
            row = dataset.rows[i]
            camera_rows[row["id"]].append((camera[j], row["camera"]))
            w = dataset.crops["win"][row["crop"]]
            h, width = source.NATIVE_HW
            win = (round(float(w[0]) * width), round(float(w[1]) * h), row["side"])
            full = np.unpackbits(dataset.arrays["full"][i]).astype(bool).reshape(h, width)
            truth_mask = np.unpackbits(dataset.arrays["visible"][i]).astype(bool).reshape(h, width)
            estimate = occlusion_metrics.reconstruct(probabilities[j], win, (h, width)) > 0.5
            occ.append((row["kind"], float((estimate != truth_mask)[full].mean())))
    camera_errors = []
    camera_loss = []
    for data in camera_rows.values():
        y = np.mean([p for p, _ in data], axis=0)
        target = data[0][1]
        camera_errors.append(numbers.number_errors(y, target))
        camera_loss.append(float(camhead.numbers_loss(torch.from_numpy(y), torch.tensor(target))))
    pixels = sums["pixels"]
    mae = {k: sums[k] / pixels for k in mounted_gbuffer_bc.FIELDS}
    return dict(
        frames=len(indices),
        views=len(camera_rows),
        depth_mae_m=sums["depth_error"] / pixels,
        depth_abs_rel=sums["relative"] / pixels,
        normal_mean_deg=sums["normal_error"] / sums["normal_pixels"],
        materials_mae=mae,
        base_colour_mae=float(np.mean([mae[k] for k in mounted_gbuffer_bc.FIELDS[3:]])),
        base_colour_psnr_db=float(-10 * np.log10(sums["colour_squared"] / (3 * pixels))),
        camera_loss=float(np.mean(camera_loss)),
        camera_median={k: float(np.median([row[k] for row in camera_errors])) for k in camera_errors[0]},
        occlusion_error=float(np.mean([val for _, val in occ])),
        occlusion_partial=float(np.mean([val for kind, val in occ if kind == "part"])),
        occlusion_partial_windows=sum(kind == "part" for kind, _ in occ),
    )


def selection_score(metrics, baseline):
    def relative(keys):
        return float(np.mean([metrics[k] / baseline[k] for k in keys]))

    material = np.mean([metrics["materials_mae"][k] / baseline["materials_mae"][k] for k in mounted_gbuffer_bc.FIELDS])
    return float(
        np.mean(
            [
                relative(("depth_mae_m", "depth_abs_rel", "normal_mean_deg")),
                relative(("camera_loss",)),
                relative(("occlusion_error",)),
                material,
            ]
        )
    )


@torch.inference_mode()
def benchmark(model, base, dataset):
    """GPU latency from cached features and RGB to all four task outputs."""
    inputs = [dataset.batch(dataset.splits["eval"][i : i + 1]) for i in range(4)]
    models = {"joint": model, "separate": base}
    measurements = {name: [] for name in models}
    for i in range(32):
        batch = inputs[i % len(inputs)]
        for name, predictor in models.items():
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            with torch.autocast("cuda", dtype=torch.float16):
                predictor(batch["tokens"], batch["rgb"], batch["crop"])
            end.record()
            end.synchronize()
            if i >= 4:
                measurements[name].append(start.elapsed_time(end))
    return dict(
        device=torch.cuda.get_device_name(dataset.device),
        batch=1,
        scope="GPU head time, with JEPA and foreground crops already prepared",
        models={
            name: dict(ms_median=float(np.median(values)), ms_p90=float(np.percentile(values, 90)), calls=len(values))
            for name, values in measurements.items()
        },
    )


def train(data_path, out, results, epochs, batch_size, device):
    torch.set_num_threads(2)
    torch.manual_seed(source.SEED)
    random = np.random.default_rng(source.SEED)
    dataset = Dataset(data_path, device)
    prior, material_scale = dataset.material_prior()
    scale = torch.tensor(material_scale, device=device)[None, :, None, None]
    model = joint_compositor.warm_start(GEOMETRY, OCCLUSION).to(device)
    with torch.no_grad():
        camera = torch.from_numpy(dataset.camera[dataset.splits["train"]]).to(device)
        model.camera_mean.copy_(camera.mean(dim=0))
        model.camera_std.copy_(camera.std(dim=0).clamp_min(torch.tensor(camhead.SCALE, device=device)))
        model.materials.bias.copy_(torch.tensor(prior, device=device).clip(0.01, 0.99).logit())
    base = Separate(device)
    baseline = evaluate(base, dataset, "val", batch_size)
    print("Validation separate:", baseline, flush=True)
    params = [
        dict(params=chain(model.geometry.parameters(), model.crop.parameters()), lr=0.0002),
        dict(
            params=chain(model.camera.parameters(), model.occlusion_scene.parameters(), model.materials.parameters()),
            lr=0.001,
        ),
    ]
    optimizer = torch.optim.AdamW(params, weight_decay=0.02)
    scaler = torch.amp.GradScaler(device.type, init_scale=128, enabled=device.type == "cuda")
    history = []
    best = float("inf")
    config = dict(
        epochs=epochs,
        batch_size=batch_size,
        weights=WEIGHTS,
        seed=source.SEED,
        counts={name: len(ids) for name, ids in dataset.splits.items()},
        initialization={"geometry": str(GEOMETRY), "occlusion_crop": str(OCCLUSION)},
        history="8+8+1 frozen JEPA",
        resolution=dataset.info["hw"],
        parameters=dict(
            joint=sum(p.numel() for p in model.parameters()),
            separate=sum(p.numel() for _, head in vars(base).items() for p in head.parameters()),
        ),
    )
    source.write(out / "config.json", config)
    for epoch in range(1, epochs + 1):
        tic = time.monotonic()
        model.train()
        order = random.permutation(dataset.splits["train"])
        average = defaultdict(float)
        skipped = 0
        for first in range(0, len(order), batch_size):
            ids = order[first : first + batch_size]
            batch = dataset.batch(ids)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                output = model(batch["tokens"], batch["rgb"], batch["crop"])
            objective, components = loss(output, batch, scale)
            if not torch.isfinite(objective):
                raise RuntimeError(f"Nonfinite objective at epoch {epoch} sample {first}")
            scaler.scale(objective).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            amp_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skipped += scaler.get_scale() < amp_scale
            for name, value in components.items():
                average[name] += float(value.detach()) * len(ids) / len(order)
            if epoch == 1 and first == 0:
                print("First joint optimization step:", dict(average), flush=True)
        val = evaluate(model.eval(), dataset, "val", batch_size)
        score = selection_score(val, baseline)
        record = dict(
            epoch=epoch,
            train_loss=dict(average),
            val=val,
            score=score,
            skipped_amp_steps=skipped,
            seconds=time.monotonic() - tic,
        )
        history.append(record)
        if score < best:
            joint_compositor.save(model, out / "joint.pt", dict(epoch=epoch, config=config, val=val))
            best = score
        source.write(out / "history.json", history)
        print(
            f"Epoch {epoch}/{epochs}, shared score {score:.4f}, {record['seconds']:.1f}s, "
            f"{skipped} AMP steps skipped, loss {dict(average)}",
            flush=True,
        )
    model, checkpoint = joint_compositor.load(out / "joint.pt", device)
    evaluations = {
        name: dict(
            joint=evaluate(model, dataset, split, batch_size),
            separate=evaluate(base, dataset, split, batch_size) if split != "val" else baseline,
        )
        for name, split in (("val", "val"), ("test", "eval"))
    }
    protocol = dict(
        config,
        selected_epoch=checkpoint["epoch"],
        checkpoint=str(out / "joint.pt"),
        model_selection="Equal mean of four task scores relative to separate heads on validation",
        comparison="Same native anchors, JEPA history, foreground crops, and pixel masks",
    )
    source.write(
        results / "evaluation.json", dict(protocol=protocol, latency=benchmark(model, base, dataset), **evaluations)
    )
    print("Held-out results:", evaluations["test"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch < 1:
        parser.error("Epochs and batch size must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    args.results.mkdir(parents=True, exist_ok=True)
    train(args.data, args.out, args.results, args.epochs, args.batch, torch.device("cuda"))


if __name__ == "__main__":
    main()
