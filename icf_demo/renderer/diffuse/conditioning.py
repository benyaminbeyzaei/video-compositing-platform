"""Geometry layouts shared by diffusion training and inference."""

import torch

from .diffusion_data import GBUFFER_CHANNELS


LAYER_CHANNELS = GBUFFER_CHANNELS // 2
GEOMETRY_VARIANTS = ("gbuffer", "gbuffer_combined", "gbuffer_combined_jepa")
COMBINED_VARIANTS = GEOMETRY_VARIANTS[1:]
JEPA_VARIANTS = ("rgb_jepa", "gbuffer_combined_jepa")
VARIANTS = ("rgb", "rgb_jepa", *GEOMETRY_VARIANTS)


def combine_gbuffers(layers, matte):
    """Depth-composite aligned A/B/C/depth layers in [B,C,T,H,W] layout."""
    if layers.ndim != 5 or layers.shape[1] != GBUFFER_CHANNELS or layers.dtype != torch.uint8:
        raise ValueError("Expected 20 packed uint8 input channels for the background and foreground")
    background, foreground = layers.split(LAYER_CHANNELS, dim=1)
    bg_depth, fg_depth = background[:, -1:], foreground[:, -1:]
    if matte.shape != fg_depth.shape:
        raise ValueError("Foreground matte and G-buffer layers must have the same raster and frames")
    # The log depth code is monotone. Zero denotes invalid depth and ties retain the background.
    use_foreground = matte.bool() & (fg_depth != 0) & ((bg_depth == 0) | (fg_depth < bg_depth))
    return torch.where(use_foreground, foreground, background)
