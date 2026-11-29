"""Observed radiance of the clean background, used as the emission of its surfaces.

Every visible surface is treated as an emitter of the linear radiance the camera sees.
The display curve is the one the shader and the HDR head already assume: sRGB decode,
then Reinhard (display = L / (1 + L)), so emission and the HDR map share units once one
gain per frame is fitted. Pixels near code 255 cannot be inverted; they take the energy
the HDR map holds for their direction. Glossy pixels (metallic or smooth materials) are
capped, because observed radiance stands for diffuse emission only.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch

from . import overlay


LUMA = (.2126, .7152, .0722)
ENV = (32, 64)
CLIP_CODE = 250
MAX_DISPLAY = .995
GAIN_RANGE = (1 / 8, 8.)


@dataclass(frozen=True)
class Emission:
    radiance: torch.Tensor      # [H, W, 3] linear, on the background's own scale
    clipped: torch.Tensor       # [H, W] bool, any channel at or above CLIP_CODE
    glossy: torch.Tensor | None  # [H, W] bool, capped as non-diffuse
    env: torch.Tensor           # [32, 64, 3] gain * hdr, OpenGL camera lat-long
    gain: float                 # env units -> emission units
    gain_fitted: bool           # False when too few texels overlapped the view


def radiance(background_u8):
    """uint8 [..., 3] -> relative linear radiance, the inverse of `display`."""
    s = overlay.to_linear(background_u8).clamp_max(MAX_DISPLAY)
    return s / (1 - s)


def display(linear_radiance):
    """Linear radiance -> display-linear light in [0, 1) (Reinhard)."""
    return linear_radiance / (1 + linear_radiance)


def clipped_mask(background_u8):
    return (background_u8 >= CLIP_CODE).any(dim=-1)


@lru_cache(maxsize=8)
def _pixel_rays(k, hw, device):
    fx, fy, cx, cy = k
    h, w = hw
    rows = torch.arange(h, dtype=torch.float32, device=device) + .5
    cols = torch.arange(w, dtype=torch.float32, device=device) + .5
    y, x = torch.meshgrid((rows - cy) / fy, (cols - cx) / fx, indexing='ij')
    rays = torch.stack((x, y, torch.ones_like(x)), dim=-1)
    norm = rays.norm(dim=-1)
    # A pinhole pixel covers cos^3 / (fx fy) steradians, and cos = 1 / |ray|.
    return rays / norm[..., None], norm.pow(-3) / (fx * fy)


def pixel_rays(k, hw, device):
    """Unit optical rays [H, W, 3] (right, down, forward) and pixel solid angles [H, W]."""
    k = np.asarray(k, dtype=np.float64)
    key = (float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2]))
    return _pixel_rays(key, tuple(hw), torch.device(device))


def texel_index(directions, env=ENV):
    """Flat lat-long texel of optical directions, in the HDR head's OpenGL convention."""
    h, w = env
    x, y, z = directions[..., 0], -directions[..., 1], -directions[..., 2]
    u = torch.atan2(x, -z) / (2 * torch.pi) + .5
    v = torch.acos(y.clamp(-1, 1)) / torch.pi
    row = (v * h).long().clamp(0, h - 1)
    col = (u * w).long() % w
    return row * w + col


def _as_env(hdr, device):
    env = torch.as_tensor(np.asarray(hdr) if not torch.is_tensor(hdr) else hdr, dtype=torch.float32, device=device)
    if env.shape != (*ENV, 3) or not torch.isfinite(env).all() or (env < 0).any():
        raise ValueError(f'Expected a finite non-negative {ENV[0]}x{ENV[1]}x3 HDR map')
    return env


def fit_gain(emission, valid, texels, env, min_pixels=4, coverage=.25):
    """Median per-texel ratio of observed to predicted luminance over the view.

    A texel counts when it holds at least `coverage` times the median pixel count of
    the texels in view, so texels cut by the picture's border do not decide the gain.
    """
    luma = emission.new_tensor(LUMA)
    n = env.shape[0] * env.shape[1]
    flat = texels[valid]
    if not flat.numel():
        return 1., False
    sums = emission.new_zeros(n).index_add_(0, flat, emission[valid] @ luma)
    counts = emission.new_zeros(n).index_add_(0, flat, torch.ones_like(flat, dtype=emission.dtype))
    predicted = env.reshape(-1, 3) @ luma
    typical = counts[counts > 0].median()
    usable = (counts >= max(float(min_pixels), coverage * float(typical))) & (predicted > 1e-4)
    if not bool(usable.any()):
        return 1., False
    ratio = sums[usable] / counts[usable] / predicted[usable]
    return float(ratio.median().clamp(*GAIN_RANGE)), True


def fill_clipped(emission, clipped, texels, solid_angle, env):
    """Raise clipped pixels so each texel's covered part carries the map's energy."""
    if not bool(clipped.any()):
        return emission
    n = env.shape[0] * env.shape[1]
    weights = solid_angle[..., None]
    covered = solid_angle.new_zeros(n).index_add_(0, texels.reshape(-1), solid_angle.reshape(-1))
    observed = emission.new_zeros(n, 3).index_add_(0, texels.reshape(-1), (emission * weights).reshape(-1, 3))
    area = solid_angle.new_zeros(n).index_add_(0, texels[clipped], solid_angle[clipped])
    deficit = (env.reshape(-1, 3) * covered[:, None] - observed).clamp_min(0)
    raise_by = torch.where(area[:, None] > 0, deficit / area.clamp_min(1e-12)[:, None], 0.)
    out = emission.clone()
    out[clipped] += raise_by[texels[clipped]]
    return out


def glossy_mask(materials, metallic=.5, roughness=.25):
    """[6, H, W] or [1, 6, H, W] materials (metallic, specular, roughness, rgb) -> bool [H, W]."""
    m = materials[0] if materials.dim() == 4 else materials
    return (m[0] > metallic) | (m[2] < roughness)


def cap_glossy(emission, glossy, reference, quantile=.95):
    """Scale glossy pixels down to the given quantile of diffuse luminance, keeping chroma."""
    if glossy is None or not bool(glossy.any()) or not bool(reference.any()):
        return emission
    luma = emission.new_tensor(LUMA)
    lum = emission @ luma
    sample = lum[reference]
    if sample.numel() > 1_000_000:
        sample = sample[torch.randperm(sample.numel(), device=sample.device)[:1_000_000]]
    cap = torch.quantile(sample, quantile)
    scale = torch.where(glossy & (lum > cap), cap / lum.clamp_min(1e-9), 1.)
    return emission * scale[..., None]


def smooth_gain(previous, gain, rate=.2):
    """Exponential smoothing in the log domain; the first value is taken as it is."""
    if previous is None:
        return gain
    return float(np.exp((1 - rate) * np.log(previous) + rate * np.log(gain)))


@torch.inference_mode()
def estimate(background_u8, hdr, k, *, materials=None, previous_gain=None, rate=.2):
    """Emission of one clean background frame [H, W, 3] uint8 (torch, any device)."""
    if background_u8.dtype != torch.uint8 or background_u8.dim() != 3 or background_u8.shape[-1] != 3:
        raise ValueError('Expected one uint8 HxWx3 background frame')
    device = background_u8.device
    hw = tuple(background_u8.shape[:2])
    env = _as_env(hdr, device)
    rays, solid = pixel_rays(k, hw, device)
    texels = texel_index(rays)
    light = radiance(background_u8)
    clipped = clipped_mask(background_u8)
    gain, fitted = fit_gain(light, ~clipped, texels, env)
    if fitted:
        gain = smooth_gain(previous_gain, gain, rate)
    elif previous_gain is not None:
        gain = previous_gain
    scaled = env * gain
    glossy = None
    if materials is not None:
        glossy = glossy_mask(materials) & ~clipped
        light = cap_glossy(light, glossy, ~clipped & ~glossy)
    light = fill_clipped(light, clipped, texels, solid, scaled)
    return Emission(light, clipped, glossy, scaled, gain, fitted)
