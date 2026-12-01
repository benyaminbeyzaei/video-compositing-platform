"""Compare RGB and RGB-plus-JEPA for full-resolution G-buffer B/C prediction."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from . import geometry_head as geometry
from . import mounted_gbuffer_targets as targets


FIELDS = ("metallic", "specular", "roughness", "red", "green", "blue")
SEED = 20261123
OUT = targets.OUTPUT.parent / "mounted_gbuffer_bc_pilot_20261123_720p"


class AppearanceHead(geometry.GeometryHead):
    def __init__(self, initial, use_jepa=True, dim_in=768):
        super().__init__(dim_in=dim_in, depth=1, convs_per_stage=1, output_hw=targets.HW)
        del self.depth_out, self.normal_out
        self.use_jepa = use_jepa
        self.material = nn.Conv2d(self.config["widths"][0], 3, 1)
        self.base_colour = nn.Conv2d(self.config["widths"][0], 3, 1)
        with torch.no_grad():
            for projection, values in ((self.material, initial[:3]), (self.base_colour, initial[3:])):
                projection.bias.copy_(torch.tensor(values, dtype=torch.float32).clamp(0.02, 0.98).logit())

    def forward(self, tokens, rgb):
        if not self.use_jepa:
            tokens = torch.zeros_like(tokens)
        shared = self.features(tokens, rgb, resize_context=True)
        return torch.cat((self.material(shared), self.base_colour(shared)), dim=1).float().sigmoid()


def load(checkpoint, device="cuda"):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = AppearanceHead((0.5,) * len(FIELDS), use_jepa=saved["extra"]["mode"] == "rgb_jepa")
    model.load_state_dict(saved["state"])
    return model.to(device).eval(), saved["extra"]


class Dataset:
    def __init__(self, manifest):
        self.info = targets.MOVING.read_json(manifest)
        if tuple(self.info["output_hw"]) != targets.HW or self.info["window"] != "16x1":
            raise ValueError("Expected native 720p mounted targets and consecutive 16-frame tokens")
        self.clips = []
        self.splits = {"train": [], "held_out": []}
        for clip in self.info["clips"]:
            files = {k: manifest.parent / clip["target_files"][k] for k in ("depth", "material", "base_colour")}
            files.update(rgb=clip["rgb_file"], tokens=clip["token_file"])
            arrays = {k: np.load(p, mmap_mode="r") for k, p in files.items()}
            index = len(self.clips)
            self.clips.append(arrays)
            self.splits[clip["split"]].extend((index, row["target_row"]) for row in clip["anchors"])
        for split, rows in self.splits.items():
            if len(rows) != self.info["counts"][split]["targets"]:
                raise ValueError(f"Target count mismatch in {split}")

    def batch(self, rows):
        def upload(key):
            return torch.from_numpy(np.stack([self.clips[c][key][i] for c, i in rows])).cuda()

        q = upload("depth")[:, None]
        rgb = upload("rgb").permute(0, 3, 1, 2).float() / 255
        labels = torch.cat([upload(k) for k in ("material", "base_colour")], dim=-1)
        labels = labels.permute(0, 3, 1, 2).float() / 255
        return rgb, upload("tokens"), labels, (q > 0) & (q < 255)

    def training_prior(self):
        hist = np.zeros((6, 256), dtype=np.int64)
        for clip, row in self.splits["train"]:
            a = self.clips[clip]
            q = a["depth"][row, ::4, ::4]
            keep = (q > 0) & (q < 255)
            for offset, name in ((0, "material"), (3, "base_colour")):
                value = a[name][row, ::4, ::4][keep]
                for j in range(3):
                    hist[offset + j] += np.bincount(value[:, j], minlength=256)
        values = np.arange(256)
        total = hist.sum(axis=1)
        med = (hist.cumsum(axis=1) >= (total[:, None] + 1) // 2).argmax(axis=1)
        mae = (hist * np.abs(values - med[:, None])).sum(axis=1) / total / 255
        return med / 255, mae


@torch.inference_mode()
def evaluate(model, mode, data, median, batch):
    if model is not None:
        model.eval()
    sums = np.zeros((2, 6), dtype=np.float64)
    subset = np.zeros((2, 3), dtype=np.float64)
    n = 0
    rows = data.splits["held_out"]
    for start in range(0, len(rows), batch):
        rgb, tokens, label, valid = data.batch(rows[start : start + batch])
        if model is None:
            pred = median.expand_as(label)
            if mode == "copy_rgb":
                pred = torch.cat((pred[:, :3], rgb), dim=1)
        else:
            with torch.autocast("cuda", dtype=torch.float16):
                pred = model(tokens, rgb)
        diff = (pred - label).abs()
        axis = (0, 2, 3)
        error = diff * valid
        sums[0] += error.sum(dim=axis, dtype=torch.float64).cpu().numpy()
        sums[1] += error.square().sum(dim=axis, dtype=torch.float64).cpu().numpy()
        n += int(valid.sum())
        interesting = (
            torch.cat((label[:, :1] >= 0.1, (label[:, 1:2] - 0.5).abs() >= 0.1, label[:, 2:3] < 0.8), dim=1) & valid
        )
        subset[0] += (diff[:, :3] * interesting).sum(dim=axis, dtype=torch.float64).cpu().numpy()
        subset[1] += interesting.sum(dim=axis).cpu().numpy()
    mae = sums[0] / n
    return dict(
        images=len(rows),
        pixels=n,
        mae=dict(zip(FIELDS, mae.tolist())),
        base_colour_mae=float(mae[3:].mean()),
        base_colour_psnr_db=float(-10 * np.log10(sums[1, 3:].mean() / n)),
        material_subset_mae=dict(zip(FIELDS[:3], (subset[0] / subset[1].clip(min=1)).tolist())),
        material_subset_pixels=dict(zip(FIELDS[:3], subset[1].astype(int).tolist())),
    )


def train(out, mode, data, median, scale, epochs, batch):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = AppearanceHead(median, use_jepa=mode == "rgb_jepa").cuda().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.02)
    rows = data.splits["train"]
    steps = epochs * ((len(rows) + batch - 1) // batch)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.0001)
    scaler = torch.amp.GradScaler("cuda", init_scale=128.0)
    weights = torch.from_numpy(1 / np.maximum(scale, 0.03)).cuda().float()[None, :, None, None]
    history = []
    skipped = 0
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(rows))
        started = time.monotonic()
        total = 0.0
        for start in range(0, len(rows), batch):
            ids = order[start : start + batch]
            rgb, tokens, label, valid = data.batch([rows[i] for i in ids])
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                pred = model(tokens, rgb)
            error = F.smooth_l1_loss(pred, label, beta=0.03, reduction="none")
            loss = (error * weights * valid).sum() / (6 * valid.sum().clamp_min(1))
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss for {mode}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            amp = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skipped += scaler.get_scale() < amp
            schedule.step()
            total += float(loss.detach()) * len(ids)
        history.append(dict(epoch=epoch, loss=total / len(rows), seconds=time.monotonic() - started))
        targets.MOVING.dump(out / f"{mode}_history.json", history)
        print(mode, history[-1], flush=True)
    checkpoint = out / f"{mode}.pt"
    geometry.save(model, str(checkpoint), dict(mode=mode, fields=FIELDS, window="16x1", epochs=epochs))
    value = torch.tensor(median, device="cuda", dtype=torch.float32)[None, :, None, None]
    return dict(
        metrics=evaluate(model, mode, data, value, batch),
        history=history,
        amp_skipped_steps=skipped,
        checkpoint=str(checkpoint),
    )


def run(manifest, out, epochs, batch):
    out.mkdir(parents=True, exist_ok=True)
    data = Dataset(manifest)
    median, scale = data.training_prior()
    value = torch.tensor(median, device="cuda", dtype=torch.float32)[None, :, None, None]
    metrics = {k: dict(metrics=evaluate(None, k, data, value, batch)) for k in ("median", "copy_rgb")}
    state = dict(
        targets=str(manifest),
        output_hw=targets.HW,
        window="16x1",
        epochs=epochs,
        batch=batch,
        train_images=len(data.splits["train"]),
        held_out_images=len(data.splits["held_out"]),
        held_out_town=data.info["held_out_town"],
        seed=SEED,
        training_medians=dict(zip(FIELDS, median.tolist())),
        material_subsets=["metallic >= .10", "absolute(specular - .5) >= .10", "roughness < .80"],
        comparison="Same randomly initialized decoder and training schedule; RGB control gets zero frozen tokens",
        metrics=metrics,
    )
    for mode in ("rgb_only", "rgb_jepa"):
        metrics[mode] = train(out, mode, data, median, scale, epochs, batch)
        targets.MOVING.dump(out / "results.json", state)
        print(mode, metrics[mode]["metrics"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=targets.OUTPUT / "dataset.json")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = True
    run(args.manifest, args.out, args.epochs, args.batch)


if __name__ == "__main__":
    main()
