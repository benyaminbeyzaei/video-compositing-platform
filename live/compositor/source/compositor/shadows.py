"""Project the placed cutout's silhouette onto the receiving ground plane."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F

from . import lighting_head


@dataclass(frozen=True)
class Shadow:
    region: tuple[int, int, int, int]
    gain: torch.Tensor


@lru_cache(maxsize=1)
def _environment_directions():
    h, w = lighting_head.ENV
    # Convert the HDR head's right/up/back rays to camera right/down/forward.
    directions = lighting_head.rays((h, w)) * np.array([1, -1, -1], np.float32)
    area = np.sin((np.arange(h) + 0.5) * np.pi / h)[:, None]
    return directions, area


def _light_samples(hdr, down):
    directions, area = _environment_directions()
    h, w = lighting_head.ENV
    # Every texel contributes its irradiance to a 4×4 angular bin. Use each bin's
    # luminance-weighted direction and retain its integrated RGB contribution.
    irradiance = hdr * ((directions @ -down).clip(0) * area)[..., None]
    bins = (h // 4, 4, w // 4, 4, 3)
    energy = irradiance.reshape(bins).sum(axis=(1, 3)).reshape(-1, 3)
    vectors = directions * (irradiance @ lighting_head.LUMA)[..., None]
    vectors = vectors.reshape(bins).sum(axis=(1, 3)).reshape(-1, 3)
    lengths = np.linalg.norm(vectors, axis=1)
    valid = lengths > 0
    total = energy.sum(axis=0)
    fractions = np.divide(energy[valid], total, out=np.zeros_like(energy[valid]), where=total > 0)
    return vectors[valid] / lengths[valid, None], fractions


def _projection(placement, k, down, height, light):
    # Unproject the placed billboard at the depth where its foot touches the ground.
    billboard = np.linalg.solve(k, placement)
    foot = down @ billboard[:, 2]
    elevation = -down @ light
    if height <= 0 or foot <= 1e-8 or elevation <= 1e-8:
        return None
    billboard *= height / foot
    distance = down @ billboard - [0.0, 0.0, height]
    matrix = k @ (billboard + np.outer(light, distance / elevation))
    # The ground projection can collapse to a line with a grazing billboard.
    if abs(np.linalg.det(matrix)) <= 1e-10 * np.prod(np.linalg.norm(matrix, axis=0)):
        return None
    return matrix


def _screen_region(corners, output_hw):
    # Clip the quad in homogeneous image space before computing its pixel bounds.
    near = 0.05
    inside = corners[:, 2] >= near
    if not inside.any():
        return None
    next_corners = np.roll(corners, -1, axis=0)
    crosses = inside != np.roll(inside, -1)
    start, end = corners[crosses], next_corners[crosses]
    t = (near - start[:, 2]) / (end[:, 2] - start[:, 2])
    clipped = np.concatenate((corners[inside], start + t[:, None] * (end - start)))
    xy = clipped[:, :2] / clipped[:, 2:]
    oh, ow = output_hw
    x0, y0 = np.floor(xy.min(axis=0)).clip(0, [ow, oh]).astype(int)
    x1, y1 = np.ceil(xy.max(axis=0)).clip(0, [ow, oh]).astype(int)
    return (y0, y1, x0, x1) if y0 < y1 and x0 < x1 else None


def _silhouette_grid(alpha, inverse, region, rows, cols):
    y0, y1, x0, x1 = region
    h, w = alpha.shape[-2:]
    x, y = cols[None, x0:x1], rows[y0:y1, None]
    u, v, inverse_z = (a * x + b * y + c for a, b, c in inverse.unbind())
    depth_valid = (inverse_z > 0) & (inverse_z < 20)
    z = torch.where(depth_valid, inverse_z.reciprocal(), 0.0)
    grid = torch.stack((2 * u * z / w - 1, 2 * v * z / h - 1), dim=-1)
    return grid, depth_valid


def _warp_silhouette(alpha, inverse, region, rows, cols):
    grid, depth_valid = _silhouette_grid(alpha, inverse, region, rows, cols)
    return F.grid_sample(alpha, grid[None], align_corners=False)[0, 0] * depth_valid


def _receivers(depth, normals, region, k, down, height, *, soft=False):
    y0, y1, x0, x1 = region
    y, x = torch.meshgrid(
        torch.arange(y0, y1, device=depth.device, dtype=depth.dtype) + 0.5,
        torch.arange(x0, x1, device=depth.device, dtype=depth.dtype) + 0.5,
        indexing="ij",
    )
    plane = depth.new_tensor(down @ np.linalg.inv(k))
    inverse_z = (plane[0] * x + plane[1] * y + plane[2]) / height
    z = depth[y0:y1, x0:x1]
    cosine = (normals[:, y0:y1, x0:x1] * depth.new_tensor(-down)[:, None, None]).sum(dim=0)
    ratio = z * inverse_z
    # Align the learned depth to the placement plane locally before rejecting blockers.
    valid = (z > 0) & (z < 99.5) & (inverse_z > 0) & torch.isfinite(cosine)
    anchors = valid & (cosine > 0.8) & (ratio > 0.25) & (ratio < 4)
    reference = torch.nanmedian(torch.where(anchors, ratio, torch.nan))
    scale = torch.where(torch.isfinite(reference), reference, 1.0)
    if soft:
        proximity = ((ratio / scale - 0.43) / 0.32).clamp(0, 1)
        facing = ((cosine - 0.05) / 0.5).clamp(0, 1)
        weight = torch.where(valid, proximity * facing, 0.0)
        # A smooth transition hides isolated geometry errors while preserving clear blockers.
        smooth = F.avg_pool2d(weight[None, None], 3, stride=1, padding=1, count_include_pad=False)[0, 0]
        return torch.where(valid, (weight + smooth) * 0.5, 0.0)
    proximity = ((ratio / scale - 0.57) / 0.25).clamp(0, 1)
    facing = ((cosine - 0.35) / 0.35).clamp(0, 1)
    return torch.where(valid, proximity * facing, 0.0)


@torch.inference_mode()
def cast(canvas, placement, k, down, height, estimates):
    """Integrate the background irradiance blocked along the HDR sample directions."""
    directions, fractions = _light_samples(estimates["hdr"], down)
    if not len(directions):
        return None
    depth = estimates["depth"][0, 0]
    normals = estimates["normals"][0]
    h, w = depth.shape
    alpha = canvas.rgba[None, 3:4]
    ah, aw = alpha.shape[-2:]
    to_billboard = np.diag([canvas.size_factor, canvas.size_factor, 1.0])
    to_billboard[:2, 2] = -canvas.size_factor * np.asarray(canvas.anchor)
    corners = to_billboard @ np.array([[0.0, aw, aw, 0.0], [0.0, 0.0, ah, ah], [1.0, 1.0, 1.0, 1.0]])
    layers = []
    for index, direction in enumerate(directions):
        matrix = _projection(placement, k, down, height, direction)
        if matrix is None:
            continue
        region = _screen_region((matrix @ corners).T, depth.shape)
        if region is not None:
            layers.append((index, region, matrix @ to_billboard))
    if not layers:
        return None
    indices, bounds, projections = zip(*layers)
    tops, bottoms, lefts, rights = zip(*bounds)
    y0, y1 = max(0, min(tops) - 1), min(h, max(bottoms) + 1)
    x0, x1 = max(0, min(lefts) - 1), min(w, max(rights) + 1)
    region = (y0, y1, x0, x1)
    blocked = depth.new_zeros((y1 - y0, x1 - x0, 3))
    rows = torch.arange(h, device=depth.device, dtype=depth.dtype) + 0.5
    cols = torch.arange(w, device=depth.device, dtype=depth.dtype) + 0.5
    inverses = depth.new_tensor(np.linalg.inv(projections))
    weights = depth.new_tensor(fractions[list(indices)])
    for (top, bottom, left, right), inverse, weight in zip(bounds, inverses, weights, strict=True):
        mask = _warp_silhouette(alpha, inverse, (top, bottom, left, right), rows, cols)
        blocked[top - y0 : bottom - y0, left - x0 : right - x0].add_(mask[..., None] * weight)
    filtered = F.avg_pool2d(blocked.permute(2, 0, 1)[None], kernel_size=3, stride=1, padding=1)[0].permute(1, 2, 0)
    loss = filtered * _receivers(depth, normals, region, k, down, height)[..., None]
    if not bool((loss > 0).any()):
        return None
    return Shadow(region, (1 - loss).clamp(0, 1))
