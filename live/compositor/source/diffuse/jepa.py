"""Frozen V-JEPA 2.1 image tokens for the current 720p diffusion input."""

from hashlib import sha256
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from compositor.raster import NATIVE_HW


GRID = (24, 42)
DIM = 768
INPUT_HW = (384, 672)
ROOT = Path(__file__).resolve().parents[1] / "data/vjepa21_probe"
DEFAULT_REPO = ROOT / "src/vjepa2"
DEFAULT_CHECKPOINT = ROOT / "ckpt/vjepa2_1_vitb_dist_vitG_384.pt"


class FrameJEPA(nn.Module):
    """Encode the rough composite with the ViT-B single-image patch embedder."""

    def __init__(self, device, *, repo=DEFAULT_REPO, checkpoint=DEFAULT_CHECKPOINT):
        super().__init__()
        from compositor.vjepa.vj_load import load_encoder

        encoder, _, _ = load_encoder(str(repo), str(checkpoint), device="cpu")
        digest = sha256()
        for name, tensor in sorted(encoder.state_dict().items()):
            digest.update(f"{name} {tensor.dtype} {tuple(tensor.shape)}\n".encode())
            digest.update(memoryview(tensor.detach().contiguous().numpy()).cast("B"))
        self.digest = digest.hexdigest()
        self.encoder = encoder.to(device)
        self.register_buffer("mean", torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1))

    @torch.no_grad()
    def forward(self, pasted):
        if pasted.shape[1:] != (3, 1, *NATIVE_HW):
            raise ValueError("JEPA conditioning requires one 1280×720 RGB frame per sample")
        image = F.interpolate(pasted[:, :, 0], size=INPUT_HW, mode="bilinear", align_corners=False, antialias=True)
        image = ((image - self.mean) / self.std)[:, :, None]
        with torch.autocast(image.device.type, dtype=torch.float16, enabled=image.is_cuda):
            tokens = self.encoder(image)
        expected = (len(pasted), GRID[0] * GRID[1], DIM)
        if tokens.shape != expected:
            raise ValueError(f"JEPA encoder returned {tuple(tokens.shape)}, expected {expected}")
        return tokens
