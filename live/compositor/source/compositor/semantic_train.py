"""Train a dense CARLA semantic head with frozen JEPA features."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F

from . import geometry_head as geometry
from . import moving_geometry_benchmark as moving
from .raster import NATIVE_HW, LEGACY_HW, resolution_flags

CLASSES = (
    "unlabelled",
    "road",
    "sidewalk",
    "building",
    "wall",
    "fence",
    "pole",
    "traffic_light",
    "traffic_sign",
    "vegetation",
    "terrain",
    "sky",
    "pedestrian",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
    "static",
    "dynamic",
    "other",
    "water",
    "road_marking",
    "ground",
    "bridge",
    "rail_track",
    "guard_rail",
)
HW = LEGACY_HW
TOKEN_GRID = (24, 42)
SEED = 20261123


class SemanticHead(geometry.GeometryHead):
    def __init__(self, dim_in=768):
        super().__init__(dim_in=dim_in, depth=1, convs_per_stage=1)
        del self.depth_out, self.normal_out
        self.semantic = nn.Conv2d(self.config["widths"][0], len(CLASSES), 1)

    def forward(self, tokens, rgb):
        return self.semantic(self.features(tokens, rgb, resize_context=True))


def save(model, path, extra):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(dict(state=model.state_dict(), classes=CLASSES, extra=extra), tmp)
    tmp.replace(path)


def load(path, device="cuda"):
    blob = torch.load(path, map_location="cpu", weights_only=True)
    assert tuple(blob["classes"]) == CLASSES
    model = SemanticHead(dim_in=blob["state"]["project.weight"].shape[1])
    model.load_state_dict(blob["state"])
    return model.to(device).eval()


def prepare_static(out, hw=NATIVE_HW):
    source = moving.DATA / "geometry_labels"
    manifest = moving.read_json(source / "manifest.json")["views"]
    samples = moving.read_json(source / "samples.json")["samples"]
    rgb = np.load(source / "rgb.npy", mmap_mode="r")
    tokens = np.load(source / "tokens.npy", mmap_mode="r")
    choose = [(i, s) for i, s in enumerate(samples) if s["source"] == "place" and s["split"] in ("train", "val")]
    arrays = cache_arrays(out, len(choose), pixels=True, hw=hw)

    def read_sample(item):
        index, sample = item
        view = manifest[sample["view"]]
        path = Path(view["video"]).with_name("instance.png")
        with Image.open(path) as image:
            red = image.convert("RGB").getchannel("R")
            if red.size != hw[::-1]:
                if hw == NATIVE_HW:
                    raise ValueError(f"Expected native 720p semantic labels at {path}")
                red = red.resize(hw[::-1], Image.Resampling.NEAREST)
            target = np.array(red)
        if hw == NATIVE_HW:
            if (view["H"], view["W"]) != hw:
                raise ValueError(f"Expected native 720p RGB at {view['video']}")
            image = moving.labels.scaled_frames(view["video"], [sample["frame"]], hw=hw)[0]
        else:
            image = rgb[index]
        validate_tags(target)
        row = dict(
            id=sample["id"],
            split=sample["split"],
            town=view["town"],
            site=view["site"],
            frame=sample["frame"],
            source=str(path),
        )
        return row, image, target, tokens[sample["view"]]

    rows = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i, (row, image, target, features) in enumerate(moving.vj_views.ahead(pool, read_sample, choose, depth=8)):
            arrays["labels"][i] = target
            arrays["rgb"][i] = image
            arrays["tokens"][i] = features
            rows.append(row)
            if (i + 1) % 100 == 0:
                print(f"Prepared {i + 1}/{len(choose)} static reference images", flush=True)
    assert not {r["site"] for r in rows if r["split"] == "train"} & {r["site"] for r in rows if r["split"] == "val"}
    finish_cache(out, arrays, rows, "static full-view cached JEPA, exact semantic PNG reference", hw)


def validate_tags(target):
    if int(target.max()) >= len(CLASSES):
        raise ValueError(f"Unexpected semantic tags: {np.unique(target[target >= len(CLASSES)]).tolist()}")
    if not target.any():
        raise ValueError("Reference contains no labelled semantic pixels")


def cache_arrays(out, count, pixels, hw=NATIVE_HW):
    out.mkdir(parents=True, exist_ok=True)
    h, w = hw
    specs = {"tokens": ((count, math.prod(TOKEN_GRID), 768), np.float16)}
    if pixels:
        specs.update(rgb=((count, h, w, 3), np.uint8), labels=((count, h, w), np.uint8))
    return {
        name: np.lib.format.open_memmap(out / f"{name}.npy", mode="w+", dtype=dtype, shape=shape)
        for name, (shape, dtype) in specs.items()
    }


def finish_cache(out, arrays, rows, input_setup, hw=NATIVE_HW):
    for value in arrays.values():
        value.flush()
    moving.dump(
        out / "dataset.json",
        dict(samples=rows, input=input_setup, classes=CLASSES, output_hw=hw, encoder_grid=TOKEN_GRID),
    )
    print(f"Cached {len(rows)} frames at {out}", flush=True)


class Dataset:
    def __init__(self, folder):
        self.info = moving.read_json(folder / "dataset.json")
        assert tuple(self.info["classes"]) == CLASSES
        self.arrays = {key: np.load(folder / f"{key}.npy", mmap_mode="r") for key in ["rgb", "tokens", "labels"]}
        self.hw = tuple(self.arrays["labels"].shape[-2:])
        assert self.hw == tuple(self.info.get("output_hw", HW))
        assert self.arrays["rgb"].shape[1:3] == self.hw
        assert self.arrays["tokens"].shape[1:] == (math.prod(TOKEN_GRID), 768)
        self.splits = {
            split: np.array([i for i, r in enumerate(self.info["samples"]) if r["split"] == split])
            for split in ("train", "val")
        }
        assert all(len(v) > 0 for v in self.splits.values())

    def batch(self, indices):
        data = {k: torch.from_numpy(v[indices]).cuda() for k, v in self.arrays.items()}
        return data["tokens"], data["rgb"].permute(0, 3, 1, 2).float() / 255, data["labels"].long()

    def training_pixels(self):
        pixels = np.zeros(len(CLASSES), np.int64)
        for index in self.splits["train"]:
            pixels += np.bincount(self.arrays["labels"][index].ravel(), minlength=len(CLASSES))
        return pixels


@torch.inference_mode()
def evaluate(model, data, batch, split="val"):
    model.eval()
    matrix = torch.zeros(len(CLASSES) ** 2, device="cuda", dtype=torch.int64)
    for ids in np.array_split(data.splits[split], math.ceil(len(data.splits[split]) / batch)):
        tokens, rgb, target = data.batch(ids)
        with torch.autocast("cuda", dtype=torch.float16):
            pred = model(tokens, rgb)[:, 1:].argmax(dim=1) + 1
        use = target > 0
        matrix += torch.bincount(target[use] * len(CLASSES) + pred[use], minlength=matrix.numel())
    cm = matrix.view(len(CLASSES), len(CLASSES)).cpu().numpy()
    gt = cm.sum(1)
    inter = np.diag(cm)
    union = gt + cm.sum(0) - inter
    per_class = {
        CLASSES[i]: dict(pixels=int(gt[i]), iou=float(inter[i] / union[i]) if union[i] else None)
        for i in range(1, len(CLASSES))
    }
    # mIoU follows a fixed class set with ground-truth support on this split.
    active = gt > 0
    return dict(
        miou=float((inter[active] / union[active]).mean()),
        pixel_accuracy=float(inter.sum() / gt.sum()),
        image_hw=list(data.hw),
        labelled_pixels=int(gt.sum()),
        classes_scored=int(active.sum()),
        images=len(data.splits[split]),
        per_class=per_class,
        confusion=cm.tolist(),
    )


def train(cache, out, epochs, batch, source):
    out.mkdir(parents=True, exist_ok=True)
    data = Dataset(cache)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = load(source) if source else SemanticHead().cuda()
    train_pixels = data.training_pixels()
    typical = np.median(train_pixels[1:][train_pixels[1:] > 0])
    weights = (typical / np.maximum(train_pixels, 1)) ** 0.25
    weights = torch.tensor(np.clip(weights, 0.25, 4), device="cuda", dtype=torch.float32)
    weights[0] = 0
    lr = 0.0002 if source else 0.001
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    steps = epochs * math.ceil(len(data.splits["train"]) / batch)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr / 20)
    scaler = torch.amp.GradScaler("cuda", init_scale=128.0)
    source_hash = moving.metrics.digest(source) if source else None
    config = dict(
        epochs=epochs,
        batch=batch,
        learning_rate=lr,
        input=data.info["input"],
        seed=SEED,
        source_checkpoint_sha256=source_hash,
        dataset_sha256=moving.metrics.digest(cache / "dataset.json"),
        output_hw=list(data.hw),
        encoder_grid=list(TOKEN_GRID),
        training_pixels=dict(zip(CLASSES, map(int, train_pixels))),
        encoder_frozen=True,
        test_split=False,
        classes=list(CLASSES),
    )
    moving.dump(out / "config.json", config)
    before = evaluate(model, data, batch) if source else None
    best = (before["miou"], 0, before) if before else (-1.0, 0, None)
    if source:
        save(model, out / "semantic.pt", dict(config=config, epoch=0))
    history = []
    skipped = 0
    for epoch in range(1, epochs + 1):
        model.train()
        ids = rng.permutation(data.splits["train"])
        loss_sum = 0.0
        for start in range(0, len(ids), batch):
            x = ids[start : start + batch]
            tokens, rgb, target = data.batch(x)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(tokens, rgb)
                loss = F.cross_entropy(logits, target, weight=weights, ignore_index=0)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite semantic loss")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            old = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            skipped += int(scaler.get_scale() < old)
            schedule.step()
            loss_sum += float(loss.detach()) * len(x)
        val = evaluate(model, data, batch)
        history.append(
            dict(epoch=epoch, train_loss=loss_sum / len(ids), miou=val["miou"], pixel_accuracy=val["pixel_accuracy"])
        )
        if val["miou"] > best[0]:
            best = (val["miou"], epoch, val)
            save(model, out / "semantic.pt", dict(config=config, epoch=epoch))
        moving.dump(out / "history.json", history)
        print(
            f"Epoch {epoch}/{epochs}: val mIoU {val['miou']:.4f}, pixel accuracy {val['pixel_accuracy']:.4f}, best {best[1]}",
            flush=True,
        )
    if source:
        assert source_hash == moving.metrics.digest(source)
    moving.dump(
        out / "summary.json",
        dict(
            status="complete",
            images_train=len(data.splits["train"]),
            best_epoch=best[1],
            validation_before=before,
            validation_after=best[2],
            amp_skipped_steps=skipped,
            config=config,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare-static", "static", "train"])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--source", type=Path)
    resolution_flags(parser)
    args = parser.parse_args()
    torch.set_num_threads(4)
    hw = args.hw
    if args.stage in ("prepare-static", "static") and not (args.cache / "dataset.json").exists():
        prepare_static(args.cache, hw)
    if Dataset(args.cache).hw != hw:
        raise ValueError(f"Cached samples do not match the requested resolution {hw}")
    if args.stage != "prepare-static":
        if args.out is None:
            parser.error("--out is required when training")
        train(args.cache, args.out, args.epochs, args.batch, args.source)
