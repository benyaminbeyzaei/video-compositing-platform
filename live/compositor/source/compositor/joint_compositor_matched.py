"""Compare fresh joint and separate heads at the same training epoch and split."""

import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from . import camhead, geometry_head, joint_compositor, joint_compositor_data as source
from . import joint_compositor_train as train, mounted_gbuffer_bc, occhead

LR = 0.0005
TOKEN_DIM = 3 * 768


class IndependentHeads(nn.Module):
    """Standalone architectures with the same full JEPA input as the joint model."""

    def __init__(self, geometry_config, camera_config, crop_config, material_prior):
        super().__init__()
        self.geometry = geometry_head.GeometryHead(**geometry_config)
        self.camera = camhead.Head(**{**camera_config, "dim_in": TOKEN_DIM})
        self.occlusion = occhead.OccHead(**{**crop_config, "dim_in": TOKEN_DIM})
        self.materials = mounted_gbuffer_bc.AppearanceHead(material_prior, dim_in=TOKEN_DIM)
        self.config = dict(
            geometry_config=geometry_config,
            camera_config=camera_config,
            crop_config=crop_config,
            material_prior=material_prior,
        )

    def forward(self, tokens, rgb, crop):
        output = self.geometry(tokens, rgb)
        output["camera_parameters"] = self.camera(camhead.pool_tokens(tokens, 24, 42, grid=self.camera.grid))
        output["occlusion_logits"] = self.occlusion(self.occlusion.context(tokens), *crop)
        output["materials"] = self.materials(tokens, rgb)
        return output


def load_independent(path, device="cuda"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = IndependentHeads(**checkpoint["config"])
    model.load_state_dict(checkpoint["state"])
    return model.to(device).eval(), checkpoint["extra"]


def model_configs():
    # Only use the architecture metadata from the existing checkpoints.
    configs = [
        torch.load(path, map_location="cpu", weights_only=True)["config"]
        for path in (train.GEOMETRY, train.CAMERA, train.OCCLUSION)
    ]
    return configs


def fit(name, model, data, permutations, scale, out, batch_size, *, resume=False):
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.02)
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    history = []
    checkpoint = out / f"{name}_last.pt"
    if resume and checkpoint.is_file():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["state"])
        saved = state["extra"]["resume"]
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        torch.set_rng_state(saved["cpu_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
        history = saved["history"]
        source.write(out / f"{name}_history.json", history)
        print(f"{name} resuming after epoch {len(history)}", flush=True)
    for epoch, order in enumerate(permutations, 1):
        if epoch <= len(history):
            continue
        start = time.monotonic()
        model.train()
        average = {}
        skipped = 0
        for i in range(0, len(order), batch_size):
            ids = order[i : i + batch_size]
            batch = data.batch(ids)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                prediction = model(batch["tokens"], batch["rgb"], batch["crop"])
            objective, losses = train.loss(prediction, batch, scale)
            if not torch.isfinite(objective):
                raise RuntimeError(f"{name} produced a nonfinite loss at epoch {epoch}, item {i}")
            scaler.scale(objective).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skipped += scaler.get_scale() < before
            for key, value in losses.items():
                average[key] = average.get(key, 0.0) + float(value.detach()) * len(ids) / len(order)
        metrics = train.evaluate(model.eval(), data, "val", batch_size)
        record = dict(
            epoch=epoch,
            seconds=time.monotonic() - start,
            losses=average,
            validation=metrics,
            skipped_amp_steps=skipped,
            batches=(len(order) + batch_size - 1) // batch_size,
        )
        history.append(record)
        extra = dict(epoch=epoch, optimizer="AdamW", lr=LR)
        if resume:
            extra["resume"] = dict(
                optimizer=optimizer.state_dict(),
                scaler=scaler.state_dict(),
                history=history,
                cpu_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(),
            )
        joint_compositor.save(model, checkpoint, extra)
        source.write(out / f"{name}_history.json", history)
        print(
            f"{name} {epoch}/{len(permutations)} {record['seconds']:.1f}s "
            f"{skipped} AMP skips, validation depth {metrics['depth_mae_m']:.3f}, "
            f"normals {metrics['normal_mean_deg']:.2f}, occlusion {metrics['occlusion_error']:.4f}",
            flush=True,
        )
    return history[-1]["validation"]


def run(data_path, out, report_path, epochs, batch_size):
    torch.set_num_threads(2)
    device = torch.device("cuda")
    data = train.Dataset(data_path, device)
    rng = np.random.default_rng(source.SEED)
    permutations = [rng.permutation(data.splits["train"]) for _ in range(epochs)]
    prior, scale = data.material_prior()
    scale = torch.from_numpy(scale).to(device)[None, :, None, None]
    train_camera = torch.from_numpy(data.camera[data.splits["train"]])
    geometry_config, camera_config, crop_config = model_configs()
    torch.manual_seed(source.SEED)
    joint = joint_compositor.JointHead(geometry_config, crop_config)
    with torch.no_grad():
        joint.camera_mean.copy_(train_camera.mean(dim=0))
        joint.camera_std.copy_(train_camera.std(dim=0).clamp_min(torch.as_tensor(camhead.SCALE, dtype=torch.float32)))
        joint.materials.bias.copy_(torch.from_numpy(prior).clamp(0.02, 0.98).logit())
    torch.manual_seed(source.SEED)
    separate = IndependentHeads(geometry_config, camera_config, crop_config, prior.tolist())
    separate.camera.set_target_stats(train_camera)
    # The two geometry decoders share the same starting weights and output priors.
    separate.geometry.load_state_dict(joint.geometry.state_dict())
    params = {
        name: sum(p.numel() for p in model.parameters()) for name, model in (("joint", joint), ("separate", separate))
    }
    protocol = dict(
        epochs=epochs,
        compared_epoch=epochs,
        batch=batch_size,
        seed=source.SEED,
        frames={name: len(indices) for name, indices in data.splits.items()},
        training_updates_per_model=epochs * ((len(data.splits["train"]) + batch_size - 1) // batch_size),
        dataset_sha256=hashlib.sha256((data_path / "dataset.json").read_bytes()).hexdigest(),
        input="Frozen, cached 8+8+1 JEPA with all three grids for every head, same native 720p RGB and foreground crops",
        initialization="Fresh heads in both arms, identical starting geometry weights and train-split target priors",
        training="Same shuffled frame indices each epoch, losses and weights, AdamW, gradient clipping, and fixed learning rate",
        learning_rate=LR,
        weights=train.WEIGHTS,
        model_selection="Final epoch in both arms",
        parameters=params,
    )
    source.write(out / "protocol.json", protocol)
    print("Matched protocol:", protocol, flush=True)
    val = {}
    for name, model in (("joint", joint), ("separate", separate)):
        torch.manual_seed(source.SEED)
        model.to(device)
        val[name] = fit(name, model, data, permutations, scale, out, batch_size)
        model.cpu()
        torch.cuda.empty_cache()
    joint.to(device).eval()
    separate.to(device).eval()
    test = {
        name: train.evaluate(model, data, "eval", batch_size)
        for name, model in (("joint", joint), ("separate", separate))
    }
    latency = train.benchmark(joint, separate, data)
    report_path.mkdir(parents=True, exist_ok=True)
    source.write(report_path / "evaluation.json", dict(protocol=protocol, validation=val, test=test, latency=latency))
    print("Matched held-out test:", test, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()
    if min(args.epochs, args.batch) < 1:
        parser.error("Epoch and batch counts must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    run(args.data, args.out, args.results, args.epochs, args.batch)


if __name__ == "__main__":
    main()
