"""Estimate and cache camera-relative HDR lighting for G-buffer diffusion."""

import argparse
from contextlib import closing
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np
import torch

from .diffusion_data import decode, read_json, stream_info


LIGHTING_SHAPE = (32, 64, 3)
DEFAULT_HEAD = Path("data/heads/lighting/checkpoints/lighting.pt")
NATIVE_SIZE = (1280, 720)


class LightingEstimator:
    """Run the frozen lighting head on a clean, native-resolution background."""

    def __init__(self, checkpoint=DEFAULT_HEAD):
        from compositor import lighting_head

        self.head = lighting_head
        self.model = lighting_head.load(checkpoint)
        self.encoder, self.grid = lighting_head.features.load_encoder()

    def estimate(self, background, fov_deg):
        if background.shape != (720, 1280, 3) or background.dtype != np.uint8:
            raise ValueError("The lighting head requires a clean 1280×720 uint8 RGB background")
        hdr = self.head.estimate(self.model, self.encoder, self.grid, background, fov_deg)
        if hdr.shape != LIGHTING_SHAPE or not np.isfinite(hdr).all() or (hdr < 0).any():
            raise ValueError("Lighting head returned an invalid HDR map")
        return hdr


def offsets_for(views, every):
    return np.cumsum([0, *((view["frames"] + every - 1) // every for view in views)])


class LightingCache:
    def __init__(self, path, manifest_sha256, views):
        raw = path.read_bytes()
        self.digest = sha256(raw).hexdigest()
        with np.load(BytesIO(raw), allow_pickle=False) as cache:
            if cache["manifest_sha256"].item() != manifest_sha256 or cache["view_ids"].tolist() != [
                view["id"] for view in views
            ]:
                raise ValueError(f"Lighting cache {path} belongs to a different source manifest")
            self.every = int(cache["every"].item())
            self.maps = cache["maps"]
        if self.every < 1:
            raise ValueError(f"Invalid sampling interval in {path}")
        self.offsets = offsets_for(views, self.every)
        if (
            self.maps.shape != (self.offsets[-1], *LIGHTING_SHAPE)
            or self.maps.dtype.kind != "f"
            or not np.isfinite(self.maps).all()
            or (self.maps < 0).any()
        ):
            raise ValueError(f"Invalid HDR maps in {path}")

    def batch(self, windows, frames, device):
        indices = [self.offsets[view] + (start + np.arange(frames)) // self.every for view, start in windows]
        return torch.from_numpy(self.maps[indices]).to(device)


def cache_lighting(manifest, output, checkpoint, every):
    raw = manifest.read_bytes()
    info = json.loads(raw)
    if (info["width"], info["height"]) != NATIVE_SIZE or not info["has_gbuffer"]:
        raise ValueError("Lighting conditioning needs a native 720p G-buffer manifest")
    views = info["views"]
    offsets = offsets_for(views, every)
    estimates = np.empty((offsets[-1], *LIGHTING_SHAPE), dtype=np.float16)
    encoder = LightingEstimator(checkpoint)
    for i, view in enumerate(views):
        background = view["core"]["background"]
        path = Path(background["path"])
        if stream_info(path) != background:
            raise ValueError(f"Background has changed since indexing: {path}")
        intrinsics = read_json(Path(view["take"]) / "meta.json")["intrinsics"][view["camera"]]
        if intrinsics["model"] != "pinhole":
            raise ValueError(f"Lighting estimation requires a pinhole camera for {view['id']}")
        fov = float(intrinsics["fov_deg"])
        count = int(offsets[i + 1] - offsets[i])
        with closing(decode(path, NATIVE_SIZE, count, info["stride"] * every, fps=view["source_fps"])) as images:
            for j, frame in enumerate(images):
                estimates[offsets[i] + j] = encoder.estimate(frame, fov)
        if (i + 1) % 10 == 0 or i + 1 == len(views):
            print(f"Estimated lighting for {i + 1}/{len(views)} views ({offsets[i + 1]} maps)", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".npz", delete=False) as file:
        temp = Path(file.name)
    try:
        np.savez_compressed(
            temp,
            maps=estimates,
            every=every,
            manifest_sha256=sha256(raw).hexdigest(),
            view_ids=[v["id"] for v in views],
            head_sha256=sha256(checkpoint.read_bytes()).hexdigest(),
        )
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_HEAD)
    parser.add_argument("--every", type=int, default=30, help="Estimate lighting every N sampled frames per view")
    args = parser.parse_args()
    if args.every < 1 or args.output.suffix != ".npz" or args.output.exists():
        parser.error("Use a positive interval and a new .npz output path")
    cv2.setNumThreads(1)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    cache_lighting(args.manifest, args.output, args.checkpoint, args.every)


if __name__ == "__main__":
    main()
