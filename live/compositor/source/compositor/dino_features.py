"""Frozen DINO image patch features for the compositor's 24×42 grid."""

import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from .raster import NATIVE_HW

GRID = (24, 42)
INPUT = (336, 588)
V3_INPUT = (384, 672)
WIDTHS = {"s": 384, "b": 768, "l": 1024}
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class DinoEncoder:
    input_hw = INPUT

    def __init__(self, source, weights, size, device="cuda"):
        self.device = torch.device(device)
        self.size = size
        self.width = WIDTHS[size]
        os.environ.setdefault("XFORMERS_DISABLED", "1")
        self.model = self.load_model(source, weights, size).requires_grad_(False).to(self.device).eval()
        self.mean = torch.tensor(MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=self.device).view(1, 3, 1, 1)

    def prepare(self, frames):
        if frames.ndim != 4 or frames.shape[1:] != (*NATIVE_HW, 3) or frames.dtype != np.uint8:
            raise ValueError("DINO expects batch of native 720p RGB frames")
        values = np.stack([cv2.resize(rgb, self.input_hw[::-1], interpolation=cv2.INTER_AREA) for rgb in frames])
        rgb = torch.from_numpy(values).to(self.device).permute(0, 3, 1, 2).float().div_(255)
        return (rgb - self.mean) / self.std

    def load_model(self, source, weights, size):
        model = torch.hub.load(str(source), f"dinov2_vit{size}14_reg", source="local", pretrained=False)
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        return model

    def patch_tokens(self, rgb):
        return self.model.forward_features(rgb)["x_norm_patchtokens"]

    @property
    def patch_embedding(self):
        return self.model.patch_embed

    @torch.inference_mode()
    def forward(self, rgb):
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"):
            patch = self.patch_tokens(rgb)
        if patch.shape[1:] != (GRID[0] * GRID[1], self.width):
            raise ValueError("DINO patch feature size changed")
        return patch.half()

    def encode(self, frames):
        return self.forward(self.prepare(frames))


class DinoV3Encoder(DinoEncoder):
    """DINOv3 ViT/16 with the same number of spatial tokens as ViT/14."""

    input_hw = V3_INPUT

    def load_model(self, source, weights, size):
        from transformers import DINOv3ViTModel

        if weights != Path(source) / "model.safetensors":
            raise ValueError("Expected an offline DINOv3 Hugging Face snapshot")
        model = DINOv3ViTModel.from_pretrained(source, local_files_only=True, attn_implementation="sdpa")
        config = model.config
        if (config.patch_size, config.hidden_size, config.num_register_tokens) != (16, WIDTHS[size], 4):
            raise ValueError("Unexpected DINOv3 size or patch configuration")
        return model

    def patch_tokens(self, rgb):
        return self.model(pixel_values=rgb).last_hidden_state[:, 1 + self.model.config.num_register_tokens :]

    @property
    def patch_embedding(self):
        return self.model.embeddings.patch_embeddings


def weights_path(root, size):
    return Path(root) / f"dinov2_vit{size}14_reg4_pretrain.pth"


def v3_path(root, size):
    return Path(root) / f"vit{size}"


@dataclass(frozen=True)
class ImageFeatures:
    blocks: torch.Tensor

    @property
    def anchor(self):
        return self.blocks[:, 0]

    def concatenated(self):
        return self.anchor

    def one_grid(self):
        return self.anchor


class ImageHistory:
    """Encode each current image independently with one DINO pass."""

    def __init__(self, encoder, forward=None):
        self.encoder = encoder
        self.forward = forward

    def encode_window(self, anchor, images):
        if len(images) != 1:
            raise ValueError("DINO expects one current image")
        return self.push(images[-1])

    def push(self, image):
        frames = image[None]
        tokens = self.encoder.encode(frames) if self.forward is None else self.forward(self.encoder.prepare(frames))
        return ImageFeatures(tokens[:, None])

    def reset(self):
        """Single-image inference carries no state between streams."""
