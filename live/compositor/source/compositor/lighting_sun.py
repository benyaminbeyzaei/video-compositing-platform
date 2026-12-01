"""Inference for the accepted joint JEPA environment and direct-sun head."""

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from . import lighting_head as hdr

SUN_RADIUS_DEG = 0.266

REFERENCE_FOV = 80.0


class SunLightingHead(hdr.LightingHead):
    def __init__(self):
        super().__init__(feature_only=True)
        self.sun_queries = nn.Parameter(torch.empty(4, 96))
        nn.init.normal_(self.sun_queries, std=0.15)
        self.sun_attention = nn.MultiheadAttention(96, 4, batch_first=True)
        self.sun_output = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, 192), nn.GELU(), nn.Linear(192, 7))
        seen = hdr.project_coordinates(REFERENCE_FOV, hdr.HW)[2][..., None].astype(np.float32)
        self.register_buffer("reference_projection", torch.from_numpy(seen)[None], persistent=False)

    def environment(self, tokens):
        projection = self.reference_projection.expand(len(tokens), -1, -1, -1)
        fov = tokens.new_full((len(tokens),), REFERENCE_FOV, dtype=torch.float32)
        return super().forward(tokens, projection, fov)

    def direct(self, tokens):
        context = self.context(tokens.float()) + self.positions
        query = self.sun_queries[None].expand(len(tokens), -1, -1)
        features = self.sun_attention(query, context, context, need_weights=False)[0]
        output = self.sun_output((query + features).flatten(1)).float()
        return F.normalize(output[:, :3], dim=-1), F.softplus(output[:, 3:6] - 2), output[:, 6]

    def forward(self, tokens):
        direction, log_rgb, presence_logit = self.direct(tokens)
        return dict(
            environment_log_rgb=self.environment(tokens),
            sun_direction=direction,
            sun_log_rgb=log_rgb,
            sun_presence_logit=presence_logit,
        )


def sun_map(direction, energy, hw=hdr.ENV, radius=SUN_RADIUS_DEG):
    """Rasterize a compact HDR sun with exact solid-angle-integrated RGB energy."""
    h, w = hw
    axis = np.asarray(direction, dtype=np.float64)
    length = np.linalg.norm(axis)
    energy = np.asarray(energy, dtype=np.float64)
    if energy.shape != (3,) or not np.isfinite(energy).all() or (energy < 0).any():
        raise ValueError("Emitter energy must be three finite nonnegative values")
    if not energy.any():
        return np.zeros((h, w, 3), dtype=np.float32)
    if not np.isfinite(length) or length < 1e-8 or not 0 < radius < 90:
        raise ValueError("Expected a finite light direction and disk radius")
    axis = axis / length
    helper = np.eye(3)[np.abs(axis).argmin()]
    basis = np.cross(axis, helper)
    basis /= np.linalg.norm(basis)
    tangent = np.cross(axis, basis)
    n = (np.arange(256) + 0.5) / 256
    c = 1 - n * (1 - np.cos(np.deg2rad(radius)))
    r = np.sqrt(1 - c * c)
    angle = 2 * np.pi * 256 * n * (np.sqrt(5) - 1) / 2
    points = c[:, None] * axis + r[:, None] * (np.cos(angle)[:, None] * basis + np.sin(angle)[:, None] * tangent)
    u = (np.arctan2(points[:, 0], -points[:, 2]) / (2 * np.pi) + 0.5) * w - 0.5
    v = np.clip(np.arccos(np.clip(points[:, 1], -1, 1)) * h / np.pi - 0.5, 0, h - 1)
    x, y = np.floor(u).astype(int), np.floor(v).astype(int)
    fx, fy = u - x, v - y
    mass = np.zeros((h, w))
    for dx, dy, weight in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        np.add.at(mass, (np.minimum(y + dy, h - 1), (x + dx) % w), weight / len(c))
    boundaries = np.cos(np.linspace(0, np.pi, h + 1))
    area = (2 * np.pi / w) * (boundaries[:-1] - boundaries[1:])
    return (mass[..., None] / area[:, None, None] * energy).astype(np.float32)


def load(path, device="cuda"):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = SunLightingHead()
    model.load_state_dict(saved["state"])
    return model.to(device).eval()


@torch.inference_mode()
def predict_sun(model, tokens, hw=hdr.ENV):
    direction, log_rgb, logit = model.direct(tokens)
    gain = torch.expm1(log_rgb.clamp_max(10)) * logit.sigmoid()[:, None]
    gain = torch.where((logit >= 0)[:, None], gain, 0.0)
    return [
        (vec, rgb, sun_map(vec, rgb, hw=hw))
        for vec, rgb in zip(direction.cpu().numpy(), gain.cpu().numpy(), strict=True)
    ]
