"""Runs DiffusionHarmonizer (gen/README.md) over recorded walks: every <case>/<variant>/ frame folder of the inputs, once
on the full frame and once on a square crop around the object and its shadow, pasted back with a soft edge.
Seconds per frame (model loading excluded), peak GPU memory and the GPU's name go to <out>/timing.json.
  python gen/harmonize.py <inputs> <out> [--model harmonizer|identity] [--test N]
<inputs>/<case>/track.json gives the object's foot and head pixel per frame (the clip's track). Outputs:
<out>/<case>/<variant>-full/ and <variant>-crop/, frames named as the inputs. --test N first runs the first N frames
of the first folder in both modes into <out>/test/, checks them (sane()) and exits 1 if they are wrong, else goes on.
The identity stand-in returns its input, for tests without the model or a GPU."""
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np
from PIL import Image

CROP = 576  # the crop's side on the model's input (its training height); the full frame goes in at 1024x576
FULL = (1024, 576)


def crop_box(foot, head, width, height):
    """(left, top, side): a square three object heights wide around the foot, mostly below the head (shadows lie on the
    ground), moved inside the picture."""
    size = foot[1] - head[1]
    side = min(int(round(3 * size)), width, height)
    left = int(round(foot[0] - side / 2))
    top = int(round(foot[1] - 1.75 * size))
    return min(max(left, 0), width - side), min(max(top, 0), height - side), side


def feather(side):
    """side x side weights: 1 inside, falling linearly to 0 over the outer eighth, so the pasted crop has no seam."""
    ramp = np.clip((np.minimum(np.arange(side), np.arange(side)[::-1]) + 0.5) / max(side / 8, 1), 0, 1)
    return np.minimum.outer(ramp, ramp)[..., None]


def paste(frame, crop, left, top):
    """frame with crop blended in at (left, top) through feather(); an unchanged crop gives the frame back exactly."""
    out = frame.copy()
    side = crop.shape[0]
    region = frame[top:top + side, left:left + side].astype(np.float32)
    region += feather(side) * (crop.astype(np.float32) - region)
    out[top:top + side, left:left + side] = np.round(region).astype(np.uint8)
    return out


class Identity:
    """The stand-in: returns its input."""
    gpu = "none (identity stand-in)"

    def reset(self):
        pass

    def __call__(self, image, size):
        return image

    def peak_mb(self):
        return None


class Harmonizer:
    """The model as the repository's inference_pix2pix_turbo_harmonizer.py runs it: one step at timestep 250, the frame
    plus its four previous outputs as references once there are four (fewer: the frame alone). The references are kept
    as the model's output tensors instead of the saved and reloaded 8-bit pictures the repository uses.
    Needs the repository's src/ as the working directory (it loads its checkpoints from there): $HARMONIZER_SRC."""

    def __init__(self):
        import torch
        os.chdir(os.environ["HARMONIZER_SRC"])
        sys.path.insert(0, ".")
        from pix2pix_turbo_harmonizer import Pix2Pix_Turbo
        self.torch = torch
        self.model = Pix2Pix_Turbo(pretrained_path="../models/diffusion_harmonizer.pkl", timestep=250,
                                   train_full_unet=True, freeze_vae=False, use_sched=True,
                                   device="cuda", dtype=torch.bfloat16)
        self.model.set_eval()
        self.model = self.model.to(device="cuda", dtype=torch.bfloat16)
        self.gpu = torch.cuda.get_device_name(0)
        self.history = []

    def reset(self):
        self.history = []
        self.torch.cuda.reset_peak_memory_stats()

    def __call__(self, image, size):
        torch = self.torch
        small = Image.fromarray(image).resize(size, Image.BILINEAR)
        x = torch.from_numpy(np.asarray(small)).permute(2, 0, 1).float().div(127.5).sub(1)
        x = x[None, :, None].to("cuda", torch.bfloat16)  # (1, 3, 1, H, W): batch, colour, frames, height, width
        if len(self.history) >= 4:
            x = torch.cat([x] + self.history[-4:][::-1], dim=2)  # the frame, then outputs -1, -2, -3, -4
        with torch.no_grad():
            y = self.model(x)[:, :, :1].float()
        self.history = self.history[-3:] + [y.to(torch.bfloat16)]
        y = ((y[0, :, 0].clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
        return np.asarray(Image.fromarray(y).resize((image.shape[1], image.shape[0]), Image.BILINEAR))

    def peak_mb(self):
        return round(self.torch.cuda.max_memory_allocated() / 2**20)


def run(model, frames, out, mode, track):
    """One folder in one mode; returns its timing entry."""
    out.mkdir(parents=True, exist_ok=True)
    model.reset()
    seconds = []
    for i, path in enumerate(frames):
        frame = np.asarray(Image.open(path).convert("RGB"))
        start = time.perf_counter()
        if mode == "full":
            result = model(frame, FULL)
        else:
            f = track[i]
            left, top, side = crop_box(f["foot"], f["head"], frame.shape[1], frame.shape[0])
            result = paste(frame, model(frame[top:top + side, left:left + side], (CROP, CROP)), left, top)
        seconds.append(time.perf_counter() - start)
        Image.fromarray(result).save(out / path.name)
    rest = seconds[1:] or seconds  # the first frame warms the GPU up
    return {"frames": len(frames), "seconds_per_frame": round(float(np.mean(rest)), 4),
            "seconds_per_frame_median": round(float(np.median(rest)), 4), "first_frame_seconds": round(seconds[0], 4),
            "peak_gpu_mb": model.peak_mb()}


def sane(inputs, outputs):
    """Problems of an output folder against its inputs: wrong size, black, constant, or far from the input."""
    problems = []
    for a, b in zip(inputs, outputs):
        x, y = np.asarray(Image.open(a).convert("RGB")), np.asarray(Image.open(b).convert("RGB")).astype(np.float32)
        diff = np.abs(y - x).mean()
        if y.shape != x.shape or y.mean() < 10 or y.std() < 5 or diff > 40:
            problems.append(f"{b}: size {y.shape}, mean {y.mean():.1f}, std {y.std():.1f}, mean difference {diff:.1f}")
    return problems


def main():
    p = argparse.ArgumentParser()
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--model", choices=["harmonizer", "identity"], default="harmonizer")
    p.add_argument("--test", type=int)
    a = p.parse_args()
    inputs, out = a.inputs.resolve(), a.out.resolve()  # absolute: the model changes the working directory
    folders = sorted(d for d in inputs.glob("*/*") if d.is_dir())
    start = time.perf_counter()
    model = Harmonizer() if a.model == "harmonizer" else Identity()
    print(f"GPU {model.gpu}; model loaded in {time.perf_counter() - start:.0f} s", flush=True)
    if a.test:  # the small test first, in the same process: the job ends here if its frames are wrong
        folder = folders[0]
        frames = sorted(folder.glob("[0-9][0-9][0-9][0-9].png"))[:a.test]
        test = {"gpu": model.gpu, "runs": {}}
        for mode in ("full", "crop"):
            name = f"{folder.parent.name}/{folder.name}-{mode}"
            test["runs"][name] = run(model, frames, out / "test" / name, mode, track_of(folder))
            problems = sane(frames, [out / "test" / name / f.name for f in frames])
            print("TEST", name, json.dumps(test["runs"][name]), "passed" if not problems else
                  "FAILED:\n  " + "\n  ".join(problems), flush=True)
            (out / "test" / "timing.json").write_text(json.dumps(test, indent=1))
            if problems:
                sys.exit(1)
    timing = {"gpu": model.gpu, "runs": {}}
    for folder in folders:
        frames = sorted(folder.glob("[0-9][0-9][0-9][0-9].png"))
        for mode in ("full", "crop"):
            name = f"{folder.parent.name}/{folder.name}-{mode}"
            timing["runs"][name] = run(model, frames, out / name, mode, track_of(folder))
            print("RUN", name, json.dumps(timing["runs"][name]), flush=True)
            (out / "timing.json").write_text(json.dumps(timing, indent=1))


def track_of(folder):
    return json.loads((folder.parent / "track.json").read_text())["frames"]

if __name__ == "__main__":
    main()
