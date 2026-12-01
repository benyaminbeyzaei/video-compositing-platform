"""Estimate camera-relative HDR environment lighting from a 720p image."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from . import camhead
from . import semantic_targets as features


M = features.moving
ROOT = M.DATA / "heads/lighting"
POLY = ROOT / "datasets/poly_haven_20261124/manifest.json"
CACHE = ROOT / "datasets/poly_haven_20261124/features"
RUN = ROOT / "runs/poly_haven_20261124"
TEST = ROOT / "tests/poly_haven_20261124"
SEED = 20261124
HW = (720, 1280)
ENV = (32, 64)
GRID = (4, 7)
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


@lru_cache
def rays(hw):
    """Lat-long OpenGL rays, where +X is right, +Y is up, and -Z is forward."""
    h, w = hw
    phi = ((np.arange(w, dtype=np.float32) + 0.5) / w - 0.5) * (2 * np.pi)
    theta = (np.arange(h, dtype=np.float32) + 0.5) * np.pi / h
    return np.stack(
        (
            np.sin(theta)[:, None] * np.sin(phi)[None],
            np.broadcast_to(np.cos(theta)[:, None], hw),
            -np.sin(theta)[:, None] * np.cos(phi)[None],
        ),
        axis=-1,
    )


@lru_cache(maxsize=96)
def perspective(fov):
    h, w = HW
    span = np.float32(np.tan(np.deg2rad(fov / 2)))
    y, x = np.mgrid[:h, :w].astype(np.float32)
    return np.stack(((x + 0.5 - w / 2) * 2 / w * span, -(y + 0.5 - h / 2) * 2 / w * span, -np.ones_like(x)), axis=-1)


def orientation(yaw, pitch):
    sy, cy = np.sin(yaw), np.cos(yaw)
    sp, cp = np.sin(pitch), np.cos(pitch)
    forward = np.array([cp * sy, sp, -cp * cy], dtype=np.float32)
    right = np.array([cy, 0, sy], dtype=np.float32)
    return np.column_stack((right, np.cross(right, forward), -forward))


def sample_map(hdr, direction, carla=False):
    h, w = hdr.shape[:2]
    x, y, z = np.moveaxis(direction, -1, 0)
    if carla:
        u = np.arctan2(y, x) / (2 * np.pi)
        elevation = z
    else:
        u = np.arctan2(x, -z) / (2 * np.pi) + 0.5
        elevation = y
    length = np.linalg.norm(direction, axis=-1)
    v = np.arccos(np.clip(elevation / length, -1.0, 1.0)) / np.pi
    return cv2.remap(
        hdr,
        (np.mod(u, 1) * w - 0.5).astype(np.float32),
        np.clip(v * h - 0.5, 0, h - 1).astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_WRAP,
    )


def resize_target(hdr, transform, carla=False):
    # Sample a denser grid first to keep the energy from small bright sources.
    size = (ENV[0] * 8, ENV[1] * 8)
    raw = sample_map(hdr, rays(size) @ transform.T, carla)
    area = np.sin((np.arange(size[0], dtype=np.float32) + 0.5) * np.pi / size[0])[:, None]
    weighted = cv2.resize(raw * area[..., None], ENV[::-1], interpolation=cv2.INTER_AREA)
    weights = cv2.resize(np.broadcast_to(area, size), ENV[::-1], interpolation=cv2.INTER_AREA)
    return np.log1p(np.clip(weighted / weights[..., None], 0, 65504)).astype(np.float16)


def srgb(linear):
    linear = np.maximum(linear, 0)
    return np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)


def display(hdr):
    return np.rint(np.clip(srgb(hdr / (1 + hdr)), 0, 1) * 255).astype(np.uint8)


def read_hdr(path):
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    bgr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] < 3 or bgr.dtype.kind != "f":
        raise ValueError(f"Expected a linear RGB HDR image at {path}")
    if bgr.shape[1] != bgr.shape[0] * 2 or not np.isfinite(bgr).all() or not (bgr > 0).any():
        raise ValueError(f"Invalid equirectangular radiance at {path}")
    return np.ascontiguousarray(bgr[..., 2::-1].clip(0, 65504), dtype=np.float32)


def project_coordinates(fov, hw):
    h, w = hw
    x, y, z = np.moveaxis(rays(ENV), -1, 0)
    span = np.float32(np.tan(np.deg2rad(fov / 2)))
    d = np.maximum(-z, 1e-4)
    u = w / 2 + x / d * (w / 2 / span) - 0.5
    v = h / 2 - y / d * (w / 2 / span) - 0.5
    seen = (z < 0) & (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
    return u, v, seen


def project_image(image, fov):
    u, v, seen = project_coordinates(fov, image.shape[:2])
    pixels = cv2.remap(image, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR)
    rgb = (pixels.astype(np.float32) / 255) * seen[..., None]
    return np.concatenate((rgb, seen[..., None]), axis=-1)


def camera_transform(row):
    if row.get("format", "camera") == "camera":
        return np.eye(3, dtype=np.float32), False
    if row["format"] == "carla_world":
        # Map OpenGL R/U/back into CARLA's local forward/right/up basis.
        to_carla = np.array([[0, 0, -1], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
        pose = row["camera_pose"]
        if len(pose) != 6 or not np.isfinite(pose).all():
            raise ValueError("CARLA pose must be six finite values")
        rotation = M.takes.CC.pose_matrix(pose)[:3, :3].astype(np.float32)
        return rotation @ to_carla, True
    raise ValueError(f"Unknown panorama format {row['format']}")


def generate(source, row, index):
    if "envmap" in row:
        hdr = read_hdr(source.parent / row["envmap"])
        gain = float(row.get("hdr_gain", 1.0))
        if not np.isfinite(gain) or gain <= 0:
            raise ValueError("HDR gain must be finite and positive")
        if ("image" in row) == ("rgb_video" in row):
            raise ValueError("A paired sample requires exactly one image or RGB video")
        if "image" in row:
            bgr = cv2.imread(str(source.parent / row["image"]))
            if bgr is None or bgr.shape[:2] != HW:
                raise ValueError(f"Expected a 1280×720 image at {row['image']}")
            image = bgr[..., ::-1].copy()
        else:
            frame = row["frame"]
            if not isinstance(frame, int) or frame < 0:
                raise ValueError("Frame must be a nonnegative zero-based video index")
            image = M.labels.scaled_frames(str(source.parent / row["rgb_video"]), [frame], hw=HW)[0]
        fov = float(row["horizontal_fov_deg"])
        if not 0 < fov < 180:
            raise ValueError("Horizontal FOV must lie between 0 and 180 degrees")
        transform, carla = camera_transform(row)
        target = resize_target(hdr * gain, transform, carla)
        yield image, target, fov, row["id"]
    else:
        hdr = read_hdr(source.parent / row["file"])
        # Train in relative exposure units. HDRI files do not share a calibration.
        gain = 0.55 / max(float(np.percentile(hdr @ LUMA, 90)), 1e-5)
        rng = np.random.default_rng(SEED + index)
        count = 32 if row["split"] == "train" else 12
        start = rng.uniform(0, 2 * np.pi)
        for j in range(count):
            yaw = start + 2 * np.pi * j / count
            pitch = np.deg2rad(rng.uniform(-24, 18))
            fov = int(rng.integers(60, 96))
            transform = orientation(yaw, pitch)
            light = np.clip(hdr * (gain * 2 ** rng.uniform(-0.75, 0.75)), 0, 65504)
            image = display(sample_map(light, perspective(fov) @ transform.T))
            yield image, resize_target(light, transform), fov, f"{row['id']}:{j:02d}"


@torch.inference_mode()
def encode(encoder, grid, images):
    base = np.stack([cv2.resize(x, M.vj_views.BASE[::-1], interpolation=cv2.INTER_AREA) for x in images])
    clip = torch.from_numpy(base[:, None])
    tokens = M.vj_views.encode(encoder, clip, grid.expand(len(clip), -1, -1, -1), "cuda", pool=False)
    return camhead.pool_tokens(tokens, 24, 42, grid=GRID).half().cpu().numpy()


def prepared_rows(source):
    doc = M.read_json(source)
    rows = doc.get("assets", doc.get("samples"))
    if not rows:
        raise ValueError("Expected assets or paired samples in the input manifest")
    sites = {}
    ids = set()
    for r in rows:
        split = r["split"]
        if split not in ("train", "val", "test"):
            raise ValueError("Split must be train, val or test")
        site = r.get("scene_id", r["id"])
        if sites.setdefault(site, split) != split or r["id"] in ids:
            raise ValueError("Duplicate ID or a scene shared across splits")
        ids.add(r["id"])
    return rows


def prepare(source, out, batch, *, encode_images=None, encoder_id=None):
    if (encode_images is None) != (encoder_id is None):
        raise ValueError("Provide an encoder and its cache identity together")
    rows = prepared_rows(source)
    n = sum(1 if "envmap" in r else 32 if r["split"] == "train" else 12 for r in rows)
    protocol = dict(
        source=str(source.resolve()),
        source_sha256=M.metrics.digest(source),
        input_hw=list(HW),
        env_hw=list(ENV),
        features_grid=list(GRID),
        encoder=encoder_id or str(M.ENCODER_CKPT),
    )
    out.mkdir(parents=True, exist_ok=True)
    receipt = out / "samples.json"
    if receipt.exists():
        if M.read_json(receipt)["protocol"] != protocol:
            raise ValueError(f"Different source for {out}")
        return
    shapes = dict(tokens=(n, GRID[0] * GRID[1], 768), projection=(n, *ENV, 4), target=(n, *ENV, 3))
    paths = {k: out / (k + ".part.npy") for k in shapes}
    arrays = {
        k: np.lib.format.open_memmap(paths[k], mode="w+", dtype=np.float16, shape=shape) for k, shape in shapes.items()
    }
    if encode_images is None:
        encoder, grid = features.load_encoder()

        def encode_images(images):
            return encode(encoder, grid, images)

    frames = []
    records = []

    def write_batch():
        start = len(records) - len(frames)
        arrays["tokens"][start : len(records)] = encode_images(frames)
        frames.clear()

    def work(job):
        i, row = job
        return row, list(generate(source, row, i))

    with ThreadPoolExecutor(max_workers=3) as pool:
        for num, (row, views) in enumerate(M.vj_views.ahead(pool, work, enumerate(rows), depth=3), 1):
            for image, target, fov, key in views:
                idx = len(records)
                arrays["projection"][idx] = project_image(image, fov)
                arrays["target"][idx] = target
                records.append(
                    dict(
                        id=key,
                        scene_id=row.get("scene_id", row["id"]),
                        split=row["split"],
                        group=row.get("group", "carla"),
                        horizontal_fov_deg=fov,
                    )
                )
                frames.append(image)
                if len(frames) == batch:
                    write_batch()
            if num % 10 == 0 or num == len(rows):
                print(f"Encoded {num}/{len(rows)} scenes, {len(records)} views", flush=True)
    if frames:
        write_batch()
    if len(records) != n:
        raise ValueError("Unexpected number of lighting views")
    for k, a in arrays.items():
        a.flush()
        paths[k].replace(out / (k + ".npy"))
    M.dump(receipt, dict(protocol=protocol, counts=dict(Counter(r["split"] for r in records)), samples=records))


class LightingHead(nn.Module):
    """Attend from each light direction to a small grid of frozen image features."""

    def __init__(self, feature_only=False):
        super().__init__()
        self.feature_only = feature_only
        dim = 96
        self.register_buffer("directions", torch.from_numpy(rays(ENV).reshape(-1, 3).copy()))
        self.register_buffer("positions", camhead.position_code(*GRID, dim))
        self.context = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, dim))
        self.query = nn.Sequential(nn.Linear(5 if feature_only else 8, dim), nn.GELU(), nn.Linear(dim, dim))
        self.attention = nn.MultiheadAttention(dim, 4, batch_first=True)
        self.output = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 3))

    def forward(self, tokens, projection, fov):
        if projection.shape[-1] != (1 if self.feature_only else 4):
            raise ValueError("Lighting projection does not match the checkpoint RGB mode")
        b = len(tokens)
        directions = self.directions[None].expand(b, -1, -1)
        span = torch.tan(fov[:, None, None] * np.pi / 360).expand(b, directions.shape[1], 1)
        local = projection.flatten(1, 2)
        query = self.query(torch.cat((directions, local, span), dim=-1))
        context = self.context(tokens.float()) + self.positions
        mixed = self.attention(query, context, context, need_weights=False)[0]
        return F.softplus(self.output(query + mixed).float() - 1).view(b, *ENV, 3)


class Dataset:
    def __init__(self, folders, *, feature_only=False):
        pieces = defaultdict(list)
        self.rows = []
        scenes = {}
        identifiers = set()
        for folder in folders:
            manifest = M.read_json(folder / "samples.json")
            rows = manifest["samples"]
            protocol = manifest["protocol"]
            if (tuple(protocol["input_hw"]), tuple(protocol["env_hw"]), tuple(protocol["features_grid"])) != (
                HW,
                ENV,
                GRID,
            ):
                raise ValueError(f"Incompatible lighting features at {folder}")
            for r in rows:
                if scenes.setdefault(r["scene_id"], r["split"]) != r["split"] or r["id"] in identifiers:
                    raise ValueError("Duplicate views or scene overlap across splits")
                identifiers.add(r["id"])
            self.rows.extend(rows)
            for field in ("tokens", "projection", "target"):
                a = np.load(folder / (field + ".npy"), mmap_mode="r")
                if len(a) != len(rows):
                    raise ValueError(f"Mismatched cached {field} at {folder}")
                if feature_only and field == "projection":
                    a = a[..., -1:]
                pieces[field].append(a)
        self.tensors = {k: torch.from_numpy(np.concatenate(v)).cuda() for k, v in pieces.items()}
        self.fov = torch.tensor([r["horizontal_fov_deg"] for r in self.rows], device="cuda")
        self.indices = {
            s: np.array([i for i, r in enumerate(self.rows) if r["split"] == s]) for s in ("train", "val", "test")
        }
        if any(len(i) == 0 for i in self.indices.values()):
            raise ValueError("Training and both held-out splits must contain data")

    def batch(self, ids):
        x = self.tensors
        return x["tokens"][ids], x["projection"][ids].float(), self.fov[ids], x["target"][ids].float()


def weights():
    area = np.sin((np.arange(ENV[0], dtype=np.float32) + 0.5) * np.pi / ENV[0])
    area = np.broadcast_to(area[:, None], ENV).copy()
    normal = np.concatenate((np.eye(3), -np.eye(3)), axis=0).astype(np.float32)
    k = np.maximum(normal @ rays(ENV).reshape(-1, 3).T, 0) * area.ravel()
    k /= k.sum(axis=1, keepdims=True)
    area /= area.sum()
    return torch.from_numpy(area).cuda(), torch.from_numpy(k).cuda()


def irradiance(env, kernel):
    linear = torch.expm1(env.float().clamp(0, float(np.log1p(65504))))
    return torch.log1p(kernel @ linear.flatten(1, 2))


@torch.inference_mode()
def evaluate(model, data, indices, area, kernel, prior, batch):
    if model is not None:
        model.eval()
    totals = defaultdict(lambda: np.zeros(4, dtype=np.float64))
    for start in range(0, len(indices), batch):
        ids = indices[start : start + batch]
        token, projected, fov, target = data.batch(ids)
        pred = prior.expand_as(target) if model is None else model(token, projected, fov)
        delta = (pred - target).abs().mean(dim=-1)
        outside = area * (1 - projected[..., -1])
        maps = [
            (delta * area).sum(dim=(1, 2)),
            (delta * outside).sum(dim=(1, 2)) / outside.sum(dim=(1, 2)).clamp_min(1e-5),
            (irradiance(pred, kernel) - irradiance(target, kernel)).abs().mean(dim=(1, 2)),
        ]
        values = torch.stack(maps, dim=1).cpu().numpy()
        for i, val in zip(ids, values, strict=True):
            for name in ("all", data.rows[i]["group"]):
                totals[name][:3] += val
                totals[name][3] += 1
    return {
        k: dict(
            views=int(count),
            log_rgb_mae=float(color / count),
            outside_fov_log_rgb_mae=float(outside / count),
            log_irradiance_mae=float(irr / count),
        )
        for k, (color, outside, irr, count) in totals.items()
    }


def load(path, device="cuda"):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = LightingHead(feature_only=saved.get("protocol", {}).get("feature_only", False))
    model.load_state_dict(saved["state"])
    return model.to(device).eval()


def train(folders, out, tests, epochs, batch, initial, *, feature_only=False):
    out.mkdir(parents=True, exist_ok=True)
    tests.mkdir(parents=True, exist_ok=True)
    data = Dataset(folders, feature_only=feature_only)
    area, kernel = weights()
    prior = data.tensors["target"][data.indices["train"]].float().mean(dim=0)[None]
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = LightingHead(feature_only=feature_only)
    if initial:
        prior_head = load(initial, "cpu")
        state = prior_head.state_dict()
        if feature_only and not prior_head.feature_only:
            state["query.0.weight"] = state["query.0.weight"][:, [0, 1, 2, 6, 7]]
        model.load_state_dict(state)
    model = model.cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00008)
    best = float("inf")
    history = []
    protocol = dict(
        env_hw=list(ENV),
        input_hw=list(HW),
        epochs=epochs,
        batch=batch,
        seed=SEED,
        caches=[str(f.resolve()) for f in folders],
        split_counts={k: len(v) for k, v in data.indices.items()},
        scene_counts={k: len({data.rows[i]["scene_id"] for i in v}) for k, v in data.indices.items()},
        intensity="relative linear radiance",
        coordinates="camera right, up and back",
        initial=str(initial) if initial else None,
    )
    if feature_only:
        protocol["feature_only"] = True
    config = out / "config.json"
    if config.exists() and M.read_json(config) != protocol:
        raise ValueError(f"Choose a new output directory for different training inputs: {out}")
    M.dump(config, protocol)
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(data.indices["train"])
        total = 0.0
        for start in range(0, len(order), batch):
            ids = order[start : start + batch]
            token, projected, fov, target = data.batch(ids)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(token, projected, fov)
            loss = ((pred - target).abs().mean(dim=-1) * area).sum(dim=(1, 2)).mean()
            loss = loss + 0.25 * F.l1_loss(irradiance(pred, kernel), irradiance(target, kernel))
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite lighting loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach()) * len(ids)
        schedule.step()
        val = evaluate(model, data, data.indices["val"], area, kernel, prior, batch)["all"]
        score = val["log_rgb_mae"] + 0.25 * val["log_irradiance_mae"]
        history.append(dict(epoch=epoch, train_loss=total / len(order), validation=val))
        if score < best:
            best = score
            chosen = epoch
            temp = out / "lighting.part.pt"
            torch.save(dict(state=model.state_dict(), protocol=protocol, epoch=epoch), temp)
            temp.replace(out / "lighting.pt")
        M.dump(out / "history.json", history)
        if epoch == 1 or epoch % 5 == 0:
            print(f"Epoch {epoch}/{epochs}: val log RGB MAE {val['log_rgb_mae']:.4f}, best {chosen}", flush=True)
    selected = load(out / "lighting.pt")
    result = dict(
        protocol=protocol,
        best_epoch=chosen,
        checkpoint=str(out / "lighting.pt"),
        test=evaluate(selected, data, data.indices["test"], area, kernel, prior, batch),
        prior=evaluate(None, data, data.indices["test"], area, kernel, prior, batch),
    )
    M.dump(tests / "results.json", result)
    print(result, flush=True)


def renderer_conditions(hdr, height, width):
    """Prepare identity-pose Cosmos renderer conditions by direct lat-long sampling."""
    y, x = np.meshgrid(
        np.linspace(1 / height, 1 - 1 / height, height, dtype=np.float32),
        np.linspace(-1 + 1 / width, 1 - 1 / width, width, dtype=np.float32),
        indexing="ij",
    )
    direction = np.stack(
        (np.sin(np.pi * y) * np.sin(np.pi * x), np.cos(np.pi * y), -np.sin(np.pi * y) * np.cos(np.pi * x)), axis=-1
    )
    direction = -np.flip(direction, axis=(0, 1)).copy()
    # NVIDIA's no-flip, no-rotation convention, without intermediate cubemap sampling.
    radiance = sample_map(hdr, direction)
    ldr = srgb(np.clip(radiance * (1 + radiance / 256) / (1 + radiance), 0, 1))
    logarithmic = np.clip(srgb(np.log1p(radiance) / np.log1p(10000)), 0, 1)

    def pack(x):
        return x.transpose(2, 0, 1)[None, :, None].astype(np.float32)

    return dict(env_ldr=pack(2 * ldr - 1), env_log=pack(2 * logarithmic - 1), env_nrm=pack(direction))


def validate_view(image, fov):
    if image.shape != (*HW, 3) or not 0 < fov < 180:
        raise ValueError("Expected native 720p RGB and a horizontal FOV in degrees")


def estimate_pooled(model, tokens, image, fov):
    projection = (
        project_coordinates(fov, HW)[2][..., None].astype(np.float32)
        if model.feature_only
        else project_image(image, fov)
    )
    proj = torch.from_numpy(projection)[None].to(tokens.device)
    fields = model(tokens, proj, torch.tensor([fov], dtype=torch.float32, device=tokens.device))
    return torch.expm1(fields.clamp_max(float(np.log1p(65504))))[0].cpu().numpy()


@torch.inference_mode()
def estimate(model, encoder, grid, image, fov):
    validate_view(image, fov)
    tok = torch.from_numpy(encode(encoder, grid, [image])).cuda()
    return estimate_pooled(model, tok, image, fov)


@torch.inference_mode()
def estimate_from_anchor(model, tokens, image, fov):
    if image is not None or not model.feature_only:
        validate_view(image, fov)
    elif not 0 < fov < 180:
        raise ValueError("Expected a horizontal FOV in degrees")
    pooled = camhead.pool_tokens(tokens, 24, 42, grid=GRID).half()
    return estimate_pooled(model, pooled, image, fov)


def write_hdr(path, hdr):
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    if path.suffix.lower() != ".exr":
        raise ValueError("Use an .exr filename for the exported HDR panorama")
    path.parent.mkdir(parents=True, exist_ok=True)
    output = cv2.resize(hdr, (512, 256), interpolation=cv2.INTER_LINEAR)
    if not cv2.imwrite(str(path), np.ascontiguousarray(output[..., ::-1])):
        raise ValueError(f"Unable to write {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", choices=("prepare", "train", "predict"), default="prepare")
    parser.add_argument("--manifest", type=Path, default=POLY)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cache", type=Path, action="append")
    parser.add_argument("--tests", type=Path)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--feature-only", action="store_true")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=RUN / "lighting.pt")
    parser.add_argument("--fov", type=float, default=80.0)
    parser.add_argument("--renderer-npz", type=Path)
    args = parser.parse_args()
    if (args.batch is not None and args.batch < 1) or args.epochs < 1:
        parser.error("Batch size and epochs must be positive")
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    if args.stage == "prepare":
        prepare(args.manifest, args.out or CACHE, args.batch or 12)
    elif args.stage == "train":
        out = args.out or RUN
        train(
            args.cache or [CACHE],
            out,
            args.tests or ROOT / "tests" / out.name,
            args.epochs,
            args.batch or 32,
            args.initial,
            feature_only=args.feature_only,
        )
    else:
        if args.image is None or args.out is None:
            parser.error("Prediction requires --image and --out")
        bgr = cv2.imread(str(args.image))
        if bgr is None:
            raise ValueError(f"Unable to read {args.image}")
        encoder, grid = features.load_encoder()
        hdr = estimate(load(args.checkpoint), encoder, grid, bgr[..., ::-1].copy(), args.fov)
        write_hdr(args.out, hdr)
        if args.renderer_npz:
            args.renderer_npz.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.renderer_npz, **renderer_conditions(read_hdr(args.out), *HW))


if __name__ == "__main__":
    main()
