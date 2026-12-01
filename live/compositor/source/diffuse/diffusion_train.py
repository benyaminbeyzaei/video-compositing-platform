"""Train and evaluate the RGB, RGB+JEPA or G-buffer diffusion compositor."""

import argparse
from copy import deepcopy
from dataclasses import dataclass
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F

from compositor.video import Writer

from .conditioning import (
    COMBINED_VARIANTS,
    GEOMETRY_VARIANTS,
    JEPA_VARIANTS,
    LAYER_CHANNELS,
    VARIANTS,
    combine_gbuffers,
)
from .diffusion_data import GBUFFER_CHANNELS, VERSION, atomic_json, read_clip, stream_info
from .diffusion_model import ResidualDiffusion, VideoDenoiser, combined_input_weights
from .jepa import DEFAULT_CHECKPOINT as JEPA_CHECKPOINT, DEFAULT_REPO as JEPA_REPO, FrameJEPA
from .lighting import LightingCache, NATIVE_SIZE


class Clips:
    def __init__(self, manifest, frames, variant, lighting_cache=None, *, jepa_encoder=None):
        source = manifest.read_bytes()
        self.digest = sha256(source).hexdigest()
        self.info = json.loads(source)
        if self.info["version"] != VERSION:
            raise ValueError(f"Unsupported manifest version in {manifest}. Index the source streams again.")
        self.informed = variant in GEOMETRY_VARIANTS
        self.combined_geometry = variant in COMBINED_VARIANTS
        if self.informed and not self.info["has_gbuffer"]:
            raise ValueError("The G-buffer variant needs a manifest with geometry streams")
        self.frames = frames
        self.size = self.info["width"], self.info["height"]
        self.stride = self.info["stride"]
        self.views = self.info["views"]
        self.jepa_encoder = jepa_encoder
        if (variant in JEPA_VARIANTS) != (jepa_encoder is not None):
            raise ValueError("JEPA conditioning requires a frozen image encoder")
        if jepa_encoder is not None and (self.size != NATIVE_SIZE or self.frames != 1):
            raise ValueError("JEPA conditioning requires single-frame 1280×720 inputs")
        self.lighting = None
        if lighting_cache is not None:
            if not self.informed or self.size != NATIVE_SIZE:
                raise ValueError("Lighting conditioning requires the native 720p G-buffer variant")
            self.lighting = LightingCache(lighting_cache, self.digest, self.views)
        self.windows = {split: [] for split in ("train", "validation", "test")}
        for i, view in enumerate(self.views):
            sources = list(view["core"].values())
            if self.informed:
                sources.extend(stream for layer in view["gbuffer"] for stream in layer)
            for stream in sources:
                if stream_info(Path(stream["path"])) != stream:
                    raise ValueError(f"Source changed since indexing: {stream['path']}")
            split = view["split"]
            hop = 1 if split == "train" else frames
            self.windows[split].extend((i, start) for start in range(0, view["frames"] - frames + 1, hop))
        if not all(self.windows.values()):
            raise ValueError(f"The manifest needs clips of {frames} frames in each split")

    def batch(self, windows, device):
        clips = [
            read_clip(self.views[view], self.size, self.stride, start, self.frames, self.informed)
            for view, start in windows
        ]

        def upload(index):
            arrays = [clip[index] for clip in clips]
            stacked = arrays[0][None] if len(arrays) == 1 else np.stack(arrays)
            return torch.from_numpy(stacked).to(device).permute(0, 4, 1, 2, 3)

        return upload(0), upload(1) if self.informed else None

    def prepare_batch(self, windows, device, radius, augmentation=None):
        lighting = self.lighting.batch(windows, self.frames, device) if self.lighting is not None else None
        batch = make_batch(
            *self.batch(windows, device),
            radius,
            augmentation=augmentation,
            lighting=lighting,
            combined_geometry=self.combined_geometry,
        )
        if self.jepa_encoder is not None:
            batch.jepa = self.jepa_encoder(batch.pasted)
        return batch

    def fixed_windows(self, split, limit):
        windows = self.windows[split]
        indices = np.linspace(0, len(windows) - 1, min(limit, len(windows)), dtype=int)
        return [windows[index] for index in indices]


@dataclass
class Batch:
    condition: torch.Tensor
    pasted: torch.Tensor
    target: torch.Tensor
    fg: torch.Tensor
    visible: torch.Tensor
    edit: torch.Tensor
    lighting: torch.Tensor | None = None
    jepa: torch.Tensor | None = None


def make_batch(core, geometry, radius, augmentation=None, *, lighting=None, combined_geometry=False):
    bg, fg_rgb, target, fg, visible = core.float().split((3, 3, 3, 1, 1), dim=1)
    bg, fg_rgb, target = bg / 255, fg_rgb / 255, target / 255
    if augmentation is not None:
        # One appearance change per clip keeps brightness and colour stable across frames.
        gain = torch.rand((len(bg), 1, 1, 1, 1), device=bg.device, generator=augmentation) * 0.5 + 0.75
        tint = torch.rand((len(bg), 3, 1, 1, 1), device=bg.device, generator=augmentation) * 0.08 - 0.04
        fg_rgb = (fg_rgb * gain + tint).clamp(0, 1)
    pasted = torch.where(fg.bool(), fg_rgb, bg)
    condition, edit = make_condition(pasted, fg, geometry, radius, combined_geometry=combined_geometry)
    return Batch(condition, pasted, target, fg, visible, edit, lighting)


def make_condition(pasted, fg, geometry, radius, *, combined_geometry=False):
    diameter = 2 * radius + 1
    edit = F.max_pool3d(fg, (1, 1, diameter), stride=1, padding=(0, 0, radius))
    edit = F.max_pool3d(edit, (1, diameter, 1), stride=1, padding=(0, radius, 0))
    if combined_geometry:
        if geometry is None:
            raise ValueError("Combined geometry conditioning requires a G-buffer")
        if (
            geometry.ndim != 5
            or geometry.dtype != torch.uint8
            or geometry.shape[0] != fg.shape[0]
            or geometry.shape[2:] != fg.shape[2:]
        ):
            raise ValueError("Expected a packed uint8 G-buffer aligned to the foreground matte")
        if geometry.shape[1] != LAYER_CHANNELS:
            geometry = combine_gbuffers(geometry, fg)
        geometry = geometry.float() * (2 / 255) - 1
    elif geometry is None:
        geometry = pasted.new_zeros((len(pasted), GBUFFER_CHANNELS, *pasted.shape[2:]))
    else:
        bg_geometry, fg_geometry = (geometry.float() * (2 / 255) - 1).chunk(2, dim=1)
        geometry = torch.cat((bg_geometry, fg_geometry * fg), dim=1)
    condition = torch.cat((pasted * 2 - 1, fg, edit, geometry), dim=1)
    return condition, edit


def diffusion_loss(model, diffusion, batch, generator):
    residual = (batch.target - batch.pasted) * batch.edit
    # A single-frame checkpoint learns to predict the clean residual in one pass.
    noisy, time_index = diffusion.training_pair(residual, batch.edit, generator, terminal=residual.shape[2] == 1)
    pred = model(noisy, batch.condition, time_index, lighting=batch.lighting, jepa=batch.jepa).float()
    weight = batch.edit + 3 * batch.fg
    return ((pred - residual).square() * weight).sum() / (3 * weight.sum()).clamp_min(1)


def generator(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


def autocast(device):
    return torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda" and torch.cuda.is_bf16_supported()
    )


def save_checkpoint(path, state):
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as file:
        temp = Path(file.name)
    try:
        torch.save(state, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


@torch.inference_mode()
def validation_loss(model, diffusion, clips, radius, device, seed, samples=9):
    noise = generator(device, seed)
    values = []
    for window in clips.fixed_windows("validation", samples):
        batch = clips.prepare_batch([window], device, radius)
        with autocast(device):
            values.append(float(diffusion_loss(model, diffusion, batch, noise)))
    return float(np.mean(values))


def update_early_stopping(previous, loss, step, min_delta):
    """Advance the validation-patience state at a completed checkpoint."""
    if not np.isfinite(loss):
        raise FloatingPointError(f"Nonfinite validation loss at step {step}")
    improved = previous is None or loss < previous["best_loss"] - min_delta
    if improved:
        return {"best_loss": loss, "best_step": step, "wait": 0}, True
    return {**previous, "wait": previous["wait"] + 1}, False


def frame_encoder(args, device, variant):
    if variant in JEPA_VARIANTS:
        return FrameJEPA(device, repo=args.jepa_repo or JEPA_REPO, checkpoint=args.jepa_checkpoint or JEPA_CHECKPOINT)
    if args.jepa_repo is not None or args.jepa_checkpoint is not None:
        raise ValueError("JEPA encoder paths require a JEPA-conditioned diffusion checkpoint")
    return None


def initialize_weights(model, initial, settings):
    variant = settings["variant"]
    sources = {"rgb_jepa": "rgb", "gbuffer_combined": "gbuffer", "gbuffer_combined_jepa": "rgb_jepa"}
    initial_settings = initial["settings"]
    initial_variant = initial_settings["variant"]
    if initial_variant not in (variant, sources.get(variant)) or any(
        initial_settings[key] != settings[key] for key in ("frames", "width", "raster")
    ):
        raise ValueError("The initial checkpoint must have a compatible variant, width, clip length, and raster")
    if initial_variant in JEPA_VARIANTS and initial_settings.get("jepa_encoder_sha256") != settings.get(
        "jepa_encoder_sha256"
    ):
        raise ValueError("The initial JEPA checkpoint requires the same frozen encoder")
    weights = dict(initial["ema"])
    if variant in COMBINED_VARIANTS and initial_variant not in COMBINED_VARIANTS:
        weights["input.weight"] = combined_input_weights(
            weights["input.weight"], rgb_seed=initial_variant == "rgb_jepa"
        )
    added = set()
    if model.lighting_projection is not None and "lighting_cache_sha256" not in initial_settings:
        added.update(f"lighting_projection.{name}" for name in model.lighting_projection.state_dict())
    if model.jepa_projection is not None and initial_variant not in JEPA_VARIANTS:
        added.update(f"jepa_projection.{name}" for name in model.jepa_projection.state_dict())
    missing, unexpected = model.load_state_dict(weights, strict=False)
    if unexpected or set(missing) != added:
        raise ValueError("The initial checkpoint is incompatible with this model")


def train(args, device):
    encoder = frame_encoder(args, device, args.variant)
    clips = Clips(args.manifest, args.frames, args.variant, args.lighting_cache, jepa_encoder=encoder)
    if args.radius is None:
        args.radius = round(clips.size[1] / 12)
    settings = {key: getattr(args, key) for key in ("variant", "frames", "width", "radius", "batch", "lr", "seed")}
    settings["raster"] = list(clips.size)
    use_lighting = clips.lighting is not None
    if use_lighting:
        settings["lighting_cache_sha256"] = clips.lighting.digest
    if encoder is not None:
        settings["jepa_encoder_sha256"] = encoder.digest
    if args.early_stopping_patience:
        settings["early_stopping"] = dict(
            patience=args.early_stopping_patience,
            min_delta=args.early_stopping_min_delta,
            validation_samples=args.validation_samples,
            checkpoint_every=args.checkpoint_every,
        )
    elif args.validation_samples != 9:
        settings["validation_samples"] = args.validation_samples
    torch.manual_seed(args.seed)
    model = VideoDenoiser(
        args.width, lighting=use_lighting, jepa=encoder is not None, combined_geometry=clips.combined_geometry
    ).to(device)
    if args.initial is not None:
        initial = torch.load(args.initial, map_location="cpu", weights_only=True)
        initialize_weights(model, initial, settings)
        print(f"Warm start from {initial['settings']['variant']} step {initial['step']}", flush=True)
    ema = deepcopy(model).requires_grad_(False).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    diffusion = ResidualDiffusion(device)
    path = args.output / "last.pt"
    start = 0
    early = None
    if args.resume:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["settings"] != settings or saved["manifest_sha256"] != clips.digest:
            raise ValueError("Resume requires the same training settings and source manifest")
        model.load_state_dict(saved["model"])
        ema.load_state_dict(saved["ema"])
        opt.load_state_dict(saved["optimizer"])
        start = saved["step"]
        early = saved.get("early_stopping")
        if early is not None and early["wait"] >= args.early_stopping_patience:
            print(f"Early stopping completed at step {start}, best step {early['best_step']}", flush=True)
            return
    elif path.exists():
        raise FileExistsError(f"{path} already exists. Use --resume to continue this run.")
    if args.steps <= start:
        raise ValueError(f"--steps must exceed the saved step ({start})")

    count = sum(p.numel() for p in model.parameters())
    print(
        f"{args.variant} | {clips.size[0]}×{clips.size[1]} | {count:,} parameters | {device} | "
        f"{len(clips.windows['train']):,} train windows",
        flush=True,
    )
    clock = time.perf_counter()
    rolling_loss = torch.zeros((), device=device)
    since = 0
    for step in range(start + 1, args.steps + 1):
        rng = np.random.default_rng([args.seed, step])
        windows = clips.windows["train"]
        rows = [windows[i] for i in rng.integers(len(windows), size=args.batch)]
        noise = generator(device, args.seed + step)
        batch = clips.prepare_batch(rows, device, args.radius, augmentation=noise)
        opt.zero_grad(set_to_none=True)
        with autocast(device):
            loss = diffusion_loss(model, diffusion, batch, noise)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            update = max(0.005, 10 / (step + 10))
            for average, current in zip(ema.parameters(), model.parameters(), strict=True):
                average.lerp_(current, update)
            rolling_loss += loss.detach()
        since += 1
        checkpoint = step % args.checkpoint_every == 0 or step == args.steps
        log = step % args.log_every == 0 or checkpoint
        if log:
            mean = float(rolling_loss / since)
            if not np.isfinite(mean):
                raise FloatingPointError(f"Nonfinite training loss at step {step}")
            elapsed = time.perf_counter() - clock
            row = {"step": step, "train_loss": mean, "steps_per_second": since / elapsed}
            stop = False
            if checkpoint:
                row["validation_loss"] = validation_loss(
                    ema, diffusion, clips, args.radius, device, args.seed + 41, args.validation_samples
                )
                saved = {
                    "step": step,
                    "settings": settings,
                    "manifest_sha256": clips.digest,
                    "model": model.state_dict(),
                    "ema": ema.state_dict(),
                    "optimizer": opt.state_dict(),
                    "parameters": count,
                }
                if args.early_stopping_patience:
                    early, improved = update_early_stopping(
                        early, row["validation_loss"], step, args.early_stopping_min_delta
                    )
                    saved["early_stopping"] = early
                    row["early_stopping"] = early
                    if improved:
                        save_checkpoint(args.output / "best.pt", saved)
                    stop = early["wait"] >= args.early_stopping_patience
                save_checkpoint(path, saved)
                with (args.output / "metrics.jsonl").open("a") as file:
                    file.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
            if stop:
                print(f"Early stopping at step {step}, best step {early['best_step']}", flush=True)
                break
            rolling_loss.zero_()
            since = 0
            clock = time.perf_counter()


def write_preview(path, tensors, fps):
    video = torch.cat(tensors, dim=-1)[0].permute(1, 2, 3, 0)
    video = (video.clamp(0, 1) * 255).round().byte().cpu().numpy()
    writer = Writer(path, video.shape[2], video.shape[1], fps)
    try:
        for frame in video:
            writer.write(frame)
    finally:
        writer.close()


def add_errors(totals, name, error, mask):
    total = totals.setdefault(name, [0.0, 0])
    total[0] += float((error * mask).sum())
    total[1] += 3 * int(mask.sum())


@torch.inference_mode()
def evaluate(args, device):
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    settings = saved["settings"]
    steps = args.sample_steps if args.sample_steps is not None else (1 if settings["frames"] == 1 else 16)
    encoder = frame_encoder(args, device, settings["variant"])
    clips = Clips(args.manifest, settings["frames"], settings["variant"], args.lighting_cache, jepa_encoder=encoder)
    if clips.digest != saved["manifest_sha256"]:
        raise ValueError("Evaluation requires the source manifest used by the training run")
    expected_lighting = settings.get("lighting_cache_sha256")
    if expected_lighting != (clips.lighting.digest if clips.lighting is not None else None):
        raise ValueError("Evaluation requires the lighting cache used by the training run")
    if settings.get("jepa_encoder_sha256") != (encoder.digest if encoder is not None else None):
        raise ValueError("Evaluation requires the frozen JEPA encoder used by the training run")
    model = (
        VideoDenoiser(
            settings["width"],
            lighting=expected_lighting is not None,
            jepa=encoder is not None,
            combined_geometry=clips.combined_geometry,
        )
        .to(device)
        .eval()
    )
    model.load_state_dict(saved["ema"])
    diffusion = ResidualDiffusion(device)
    rows = clips.fixed_windows(args.split, args.samples)
    args.output.mkdir(parents=True, exist_ok=True)
    totals = {"paste": {}, "diffusion": {}}
    windows = []
    for index, (view, start) in enumerate(rows):
        batch = clips.prepare_batch([(view, start)], device, settings["radius"])
        with autocast(device):
            prediction = diffusion.sample(
                model,
                batch.condition,
                batch.pasted,
                batch.edit,
                steps,
                generator(device, args.seed + index),
                lighting=batch.lighting,
                jepa=batch.jepa,
            )
        masks = {
            "frame_mae": torch.ones_like(batch.edit),
            "edit_mae": batch.edit,
            "visible_fg_mae": batch.visible,
            "occluded_fg_mae": batch.fg * (1 - batch.visible),
        }
        for name, result in (("paste", batch.pasted), ("diffusion", prediction)):
            error = (result - batch.target).abs()
            for region, mask in masks.items():
                add_errors(totals[name], region, error, mask)
            temporal_error = (
                (result[:, :, 1:] - result[:, :, :-1]) - (batch.target[:, :, 1:] - batch.target[:, :, :-1])
            ).abs()
            temporal_mask = torch.maximum(batch.edit[:, :, 1:], batch.edit[:, :, :-1])
            add_errors(totals[name], "edit_frame_delta_mae", temporal_error, temporal_mask)
        view_info = clips.views[view]
        windows.append({"id": view_info["id"], "source_start_frame": start * clips.info["stride"]})
        if index < args.previews:
            write_preview(args.output / f"clip_{index:03d}.mp4", (prediction,), view_info["fps"])
            write_preview(
                args.output / f"clip_{index:03d}_comparison.mp4",
                (batch.pasted, prediction, batch.target),
                view_info["fps"],
            )
    scores = {
        name: {key: error / count if count else None for key, (error, count) in regions.items()}
        for name, regions in totals.items()
    }
    result = {
        "variant": settings["variant"],
        "checkpoint_step": saved["step"],
        "split": args.split,
        "manifest_sha256": clips.digest,
        "seed": args.seed,
        "sample_steps": steps,
        "raster": list(clips.size),
        "samples": len(windows),
        "scores": scores,
        "windows": windows,
    }
    if expected_lighting is not None:
        result["lighting_cache_sha256"] = expected_lighting
    if encoder is not None:
        result["jepa_encoder_sha256"] = encoder.digest
    path = args.output / "scores.json"
    atomic_json(path, result)
    print(json.dumps(scores, indent=2), flush=True)
    print(path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    fit = sub.add_parser("train", help="Train one variant")
    fit.add_argument("--variant", required=True, choices=VARIANTS)
    fit.add_argument("--steps", type=int, default=4000)
    fit.add_argument("--batch", type=int, default=1)
    fit.add_argument("--frames", type=int, default=8)
    fit.add_argument("--width", type=int, default=48, help="Base denoiser channels")
    fit.add_argument("--radius", type=int, help="Edit mask padding in pixels (60 at 720p by default)")
    fit.add_argument("--lr", type=float, default=2e-4)
    fit.add_argument("--seed", type=int, default=20261124)
    fit.add_argument("--log-every", type=int, default=50)
    fit.add_argument("--checkpoint-every", type=int, default=500)
    fit.add_argument("--validation-samples", type=int, default=9)
    fit.add_argument(
        "--early-stopping-patience",
        type=int,
        default=0,
        help="Stop after this many validation checks without sufficient improvement",
    )
    fit.add_argument("--early-stopping-min-delta", type=float, default=1e-5)
    fit.add_argument("--resume", action="store_true")
    fit.add_argument("--initial", type=Path, help="Start a new run from a compatible checkpoint's EMA weights")
    score = sub.add_parser("evaluate", help="Sample held-out clips and compare them with the input paste")
    score.add_argument("--checkpoint", type=Path, required=True)
    score.add_argument("--split", default="test", choices=("validation", "test"))
    score.add_argument("--samples", type=int, default=24)
    score.add_argument("--sample-steps", type=int, help="Default: one for single-frame checkpoints, 16 for clips")
    score.add_argument("--previews", type=int, default=3)
    score.add_argument("--seed", type=int, default=940)
    for command in (fit, score):
        command.add_argument("--manifest", type=Path, required=True)
        command.add_argument("--lighting-cache", type=Path, help="Predicted HDR maps from diffuse.lighting")
        command.add_argument("--jepa-repo", type=Path, help="V-JEPA 2.1 source repository for JEPA conditioning")
        command.add_argument(
            "--jepa-checkpoint", type=Path, help="Frozen V-JEPA 2.1 ViT-B weights for JEPA conditioning"
        )
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.action == "train":
        if args.variant in JEPA_VARIANTS and args.frames != 1:
            fit.error("JEPA-conditioned variants use --frames 1")
        if args.lighting_cache is not None and args.variant not in GEOMETRY_VARIANTS:
            fit.error("Lighting conditioning is available for the G-buffer variant")
        if args.initial is not None and args.resume:
            fit.error("--initial and --resume are mutually exclusive")
        if args.initial is not None and args.variant == "gbuffer" and args.lighting_cache is None:
            fit.error("Use --initial with --lighting-cache for a new G-buffer training run")
        if (
            args.validation_samples < 1
            or args.early_stopping_patience < 0
            or not np.isfinite(args.early_stopping_min_delta)
            or args.early_stopping_min_delta < 0
        ):
            fit.error("Use positive validation samples and nonnegative early-stopping patience and minimum improvement")
        if (
            min(args.steps, args.batch, args.log_every, args.checkpoint_every, args.frames) < 1
            or args.width < 8
            or args.width % 8
            or (args.radius is not None and args.radius < 0)
            or not 0 < args.lr < 1
            or args.seed < 0
        ):
            fit.error(
                "Use positive batch, steps, frames, and intervals, a positive width divisible by 8, "
                "nonnegative radius and seed, and a learning rate in (0, 1)"
            )
    elif (
        args.samples < 1
        or (args.sample_steps is not None and not 1 <= args.sample_steps <= 1000)
        or min(args.previews, args.seed) < 0
    ):
        score.error("Use at least one sample, 1–1000 sample steps, and a nonnegative preview count and seed")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 8))
    if args.action == "train":
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / ".train.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                fit.error(f"Training already active in {args.output}")
            train(args, device)
    else:
        evaluate(args, device)


if __name__ == "__main__":
    main()
