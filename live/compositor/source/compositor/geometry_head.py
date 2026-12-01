"""Dense depth and camera-normal decoder using frozen JEPA features plus RGB."""

import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .camhead import position_code
from .occhead import _conv, MEAN, STD
from .raster import NATIVE_HW

STEP = 100 / 255
_DEFAULT_HW = object()


class GeometryHead(nn.Module):
    def __init__(
        self,
        dim_in=768,
        dim=128,
        grid=(24, 42),
        widths=(24, 48, 64, 96),
        depth=2,
        heads=4,
        far_head=False,
        convs_per_stage=2,
        semantic_classes=0,
        semantic_dim=8,
        output_hw=_DEFAULT_HW,
    ):
        super().__init__()
        c0, c1, c2, c3 = widths
        self.grid = tuple(grid)
        self.dim = dim
        self.norm = nn.LayerNorm(dim_in)
        self.project = nn.Linear(dim_in, dim)
        self.register_buffer("position", position_code(*grid, dim))
        layer = nn.TransformerEncoderLayer(dim, heads, 2 * dim, 0.1, batch_first=True, norm_first=True)
        self.context = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        if convs_per_stage < 1:
            raise ValueError("convs_per_stage must be positive")

        def block(cin, cout, stride=1):
            return nn.Sequential(_conv(cin, cout, stride), *[_conv(cout, cout) for _ in range(convs_per_stage - 1)])

        if semantic_classes < 0 or (semantic_classes and semantic_dim < 1):
            raise ValueError("Invalid semantic geometry dimensions")
        self.semantic_embedding = nn.Embedding(semantic_classes, semantic_dim) if semantic_classes else None
        self.stem = block(5 + (semantic_dim if semantic_classes else 0), c0)
        self.down1 = block(c0, c1, 2)
        self.down2 = block(c1, c2, 2)
        self.down3 = block(c2, c3, 2)
        self.down4 = block(c3, dim, 2)
        self.fuse = block(2 * dim, dim)
        self.up3 = block(dim + c3, c3)
        self.up2 = block(c3 + c2, c2)
        self.up1 = block(c2 + c1, c1)
        self.up0 = block(c1 + c0, c0)
        self.depth_out = nn.Conv2d(c0, 1, 1)
        self.normal_out = nn.Conv2d(c0, 3, 1)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))
        self.config = dict(
            dim_in=dim_in,
            dim=dim,
            grid=list(grid),
            widths=list(widths),
            depth=depth,
            heads=heads,
            far_head=far_head,
            convs_per_stage=convs_per_stage,
        )
        if output_hw is _DEFAULT_HW:
            output_hw = NATIVE_HW if self.grid == (24, 42) else None
        self.output_hw = tuple(output_hw) if output_hw is not None else None
        if self.output_hw is not None:
            if len(self.output_hw) != 2 or min(self.output_hw) < 1:
                raise ValueError("Geometry output requires a positive height and width")
            self.config["output_hw"] = list(self.output_hw)
        if semantic_classes:
            self.config.update(semantic_classes=semantic_classes, semantic_dim=semantic_dim)
        self.initialize_outputs(15.0, [0.0, -1.0, 0.0])
        if far_head:
            self.add_far_head()

    def add_far_head(self):
        if hasattr(self, "far_out"):
            return
        channels = self.config["widths"][0]
        self.far_out = nn.Sequential(_conv(channels, 16), nn.Conv2d(16, 1, 1)).to(self.depth_out.weight.device)
        nn.init.zeros_(self.far_out[-1].weight)
        nn.init.constant_(self.far_out[-1].bias, -3.0)
        # Disabled until a threshold is calibrated using validation data only.
        self.register_buffer("far_threshold", torch.tensor(2.0, device=self.depth_out.weight.device))
        self.config["far_head"] = True

    def initialize_outputs(self, metres, normal):
        p = float(np.clip((metres - 0.05) / 99.95, 0.001, 0.999))
        nn.init.zeros_(self.depth_out.weight)
        nn.init.constant_(self.depth_out.bias, math.log(p / (1 - p)))
        nn.init.zeros_(self.normal_out.weight)
        n = torch.as_tensor(normal, dtype=self.normal_out.bias.dtype)
        n = F.normalize(n, dim=0)
        with torch.no_grad():
            self.normal_out.bias.copy_(n)

    def features(self, tokens, rgb, *, resize_context=False, segmentation=None):
        return self.decode_features(
            self.scene_features(tokens), rgb, resize_context=resize_context, segmentation=segmentation
        )

    def scene_features(self, tokens):
        context = self.mix_context(self.project(self.norm(tokens.float())) + self.position)
        return context.transpose(1, 2).reshape(tokens.shape[0], self.dim, *self.grid)

    def mix_context(self, projected):
        return self.context(projected)

    def decode_features(self, c, rgb, *, resize_context=False, segmentation=None):
        z, f0 = self.decode_half_features(c, rgb, resize_context=resize_context, segmentation=segmentation)
        return self.up0(torch.cat([F.interpolate(z, size=f0.shape[-2:], mode="bilinear", align_corners=False), f0], 1))

    def decode_half_features(self, c, rgb, *, resize_context=False, segmentation=None):
        b, _, h, w = rgb.shape
        if not resize_context and (h, w) != (self.grid[0] * 16, self.grid[1] * 16):
            raise ValueError("RGB size must be 16 times the token grid")
        y, x = torch.meshgrid(
            torch.linspace(-1, 1, h, device=rgb.device), torch.linspace(-1, 1, w, device=rgb.device), indexing="ij"
        )
        inputs = [(rgb - self.mean) / self.std, x[None, None].expand(b, 1, -1, -1), y[None, None].expand(b, 1, -1, -1)]
        if self.semantic_embedding is not None:
            if segmentation is None or segmentation.shape != (b, h, w):
                raise ValueError("Expected a semantic class map aligned to RGB [B, H, W]")
            inputs.append(self.semantic_embedding(segmentation.long()).permute(0, 3, 1, 2))
        elif segmentation is not None:
            raise ValueError("This geometry head has no semantic input")
        f0 = self.stem(torch.cat(inputs, 1))
        f1 = self.down1(f0)
        f2 = self.down2(f1)
        f3 = self.down3(f2)
        f4 = self.down4(f3)
        if resize_context and c.shape[-2:] != f4.shape[-2:]:
            c = F.interpolate(c, size=f4.shape[-2:], mode="bilinear", align_corners=False)
        z = self.fuse(torch.cat([f4, c], 1))
        for up, skip in [(self.up3, f3), (self.up2, f2), (self.up1, f1)]:
            z = up(torch.cat([F.interpolate(z, size=skip.shape[-2:], mode="bilinear", align_corners=False), skip], 1))
        return z, f0

    def forward(self, tokens, rgb, *, segmentation=None):
        if self.output_hw is not None and rgb.shape[-2:] != self.output_hw:
            raise ValueError(f"Expected RGB image size {self.output_hw}")
        z = self.features(tokens, rgb, segmentation=segmentation, resize_context=self.output_hw is not None)
        return self.geometry_outputs(z)

    def geometry_outputs(self, z):
        depth = 0.05 + 99.95 * self.depth_out(z).float().sigmoid()
        normal = F.normalize(self.normal_out(z).float(), dim=1, eps=1e-6)
        out = dict(depth=depth, normals=normal)
        if hasattr(self, "far_out"):
            probability = self.far_out(z).float().sigmoid()
            out.update(raw_depth=depth, far_probability=probability)
            out["depth"] = torch.where(probability >= self.far_threshold, torch.full_like(depth, 100.0), depth)
        return out


def depth_interval_loss(prediction, q):
    low = ((q - 0.5) * STEP).clamp_min(0.05)
    high = ((q + 0.5) * STEP).clamp_min(0.05)
    log_pred = prediction.clamp_min(0.0001).log()
    error = F.relu(low.log() - log_pred) + torch.where(q < 255, F.relu(log_pred - high.log()), 0.0)
    dw = (q > 0).float() * torch.where(q == 255, 0.25, 1.0)
    return (F.smooth_l1_loss(error, torch.zeros_like(error), beta=0.1, reduction="none") * dw).flatten(1).sum(
        1
    ) / dw.flatten(1).sum(1).clamp_min(1)


def per_image_losses(pred, batch):
    dl = depth_interval_loss(pred["depth"], batch["depth"])
    normal_error = 1 - (pred["normals"] * batch["normals"]).sum(1, keepdim=True).clamp(-1, 1)
    nw = batch["normal_valid"]
    nl = (normal_error * nw).flatten(1).sum(1) / nw.flatten(1).sum(1).clamp_min(1)
    has_normal = nw.flatten(1).sum(1) > 0
    return dl, nl, has_normal


def losses(pred, batch):
    dl, nl, has = per_image_losses(pred, batch)
    sw = batch.get("sample_weight", torch.ones_like(dl))
    d = (dl * sw).sum() / sw.sum().clamp_min(1e-6)
    weights = sw * has
    n = (nl * weights).sum() / weights.sum().clamp_min(1e-6)
    return d, n


def save(model, path, extra=None):
    torch.save(dict(config=model.config, state=model.state_dict(), extra=extra or {}), path + ".tmp")
    import os

    os.replace(path + ".tmp", path)


def load(path, device="cpu", *, output_hw=_DEFAULT_HW):
    blob = torch.load(path, map_location="cpu", weights_only=True)
    config = dict(blob["config"])
    if output_hw is _DEFAULT_HW:
        # A legacy checkpoint without a raster used the encoder grid at 16 pixels per cell.
        config.setdefault("output_hw", None)
    else:
        config["output_hw"] = output_hw
    model = GeometryHead(**config)
    model.load_state_dict(blob["state"])
    return model.to(device).eval(), blob.get("extra", {})
