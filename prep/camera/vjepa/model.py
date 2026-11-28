# Adapted from a teammate's standalone compositor (camhead.py, vjepa/vj_views.py, vjepa/vj_load.py): the frozen
# V-JEPA 2.1 ViT-B encoder and the small head that reads four camera numbers off its features. Inference only.
import os, sys

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
INPUT = (384, 672)               # the encoder's picture (rows, columns): 24 x 42 blocks of 16 px
GRID = (12, 21)                  # the head's grid: the blocks pooled 2 x 2
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class Head(nn.Module):
    """Feature grid [B, 252, 768] -> the four numbers [B, 4]: (v0 - H/2) / H, roll, log(f / H), log(h)."""

    def __init__(self, dim_in=768, dim=192, depth=2, heads=4, grid=GRID, dropout=0.1, token_drop=0.2):
        super().__init__()
        self.norm = nn.LayerNorm(dim_in)
        self.proj = nn.Linear(dim_in, dim)
        self.register_buffer("pos", torch.zeros(grid[0] * grid[1], dim))  # the fixed position code, filled by the load
        layer = nn.TransformerEncoderLayer(dim, heads, 2 * dim, dropout, batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.query = nn.Parameter(torch.zeros(1, 1, dim))
        self.pool = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 4))
        self.register_buffer("mean", torch.zeros(4))  # of the training targets
        self.register_buffer("std", torch.ones(4))

    def forward(self, tokens):
        x = self.blocks(self.proj(self.norm(tokens.to(self.proj.weight.dtype))) + self.pos)
        q = self.pool(self.query.expand(x.shape[0], -1, -1), x, x, need_weights=False)[0][:, 0]
        return self.out(q) * self.std + self.mean


def load_head(path, device):
    blob = torch.load(path, map_location="cpu", weights_only=True)
    head = Head(**blob["config"])
    head.load_state_dict(blob["state"])
    return head.to(device).eval()


def pool_tokens(tokens, rows, cols):
    """Encoder tokens [B, rows * cols, D] -> the head's grid [B, 252, D] by averaging blocks."""
    B, _, D = tokens.shape
    x = F.adaptive_avg_pool2d(tokens.reshape(B, rows, cols, D).permute(0, 3, 1, 2).float(), GRID)
    return x.permute(0, 2, 3, 1).reshape(B, GRID[0] * GRID[1], D)


def load_encoder(code, ckpt, device):
    """V-JEPA 2.1 ViT-B/16 from the official code in folder `code` and the checkpoint `ckpt`, frozen."""
    for p in (os.path.join(HERE, "shims"), code):  # the code's `app` package before this repository's app/ folder
        if p not in sys.path:
            sys.path.insert(0, p)
    from app.vjepa_2_1.models import vision_transformer
    enc = vision_transformer.vit_base(
        patch_size=16, img_size=(384, 384), num_frames=64, tubelet_size=2, use_sdpa=True, use_SiLU=False,
        wide_SiLU=True, uniform_power=False, use_rope=True, img_temporal_dim_size=1, interpolate_rope=True,
        n_output_distillation=1)
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)["ema_encoder"]
    enc.load_state_dict({k.replace("module.", "").replace("backbone.", ""): v for k, v in sd.items()}, strict=True)
    enc = enc.to(device).eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    return enc


def encode(encoder, clip_u8, device, pool=True):
    """One clip, uint8 [16, 480, 840, 3] (R, G, B), -> features FP32 [1, 252, 768] (pool=False: [1, 1008, 768], the
    encoder's blocks unpooled), averaged over time. Also returns
    the encoder's input and output shapes and dtype, for the log."""
    x = torch.as_tensor(clip_u8).to(device).permute(0, 3, 1, 2).float() / 255.0
    # resized by sampling at each output pixel's centre, as the original does: F.interpolate differs by up to 7e-5
    rows, cols = [(torch.arange(n, dtype=torch.float64, device=device) + 0.5) / n * 2 - 1 for n in INPUT]
    gy, gx = torch.meshgrid(rows, cols, indexing="ij")
    grid = torch.stack([gx, gy], dim=-1).float()[None].expand(len(x), -1, -1, -1)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    x = (x - torch.tensor(MEAN, device=device).view(1, 3, 1, 1)) / torch.tensor(STD, device=device).view(1, 3, 1, 1)
    x = x.transpose(0, 1)[None]  # [1, 3, T, H, W]
    with torch.no_grad(), torch.autocast(device.split(":")[0], dtype=torch.float16, enabled=device.startswith("cuda")):
        tokens = encoder(x)
    rows, cols = INPUT[0] // 16, INPUT[1] // 16
    info = {"in": list(x.shape), "out": list(tokens.shape), "dtype": str(tokens.dtype).replace("torch.", "")}
    tokens = tokens.float().reshape(1, -1, rows * cols, tokens.shape[-1]).mean(dim=1)
    return (pool_tokens(tokens, rows, cols) if pool else tokens), info
