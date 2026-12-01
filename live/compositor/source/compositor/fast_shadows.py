"""A stabilized key light and contact shadow for the compositor's ground plane."""

from functools import lru_cache
from math import ceil, cos, floor, radians

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import ground, lighting_head, overlay, shadows


@lru_cache(maxsize=1)
def _light_search():
    directions, area = shadows._environment_directions()
    samples = directions[1::3, 2::4].reshape(-1, 3)
    directions = directions.reshape(-1, 3)
    angle = samples @ directions.T
    # Score neighborhoods rather than selecting the brightest texel.
    kernel = ((angle - cos(radians(24))) / (1 - cos(radians(24)))).clip(0, 1)
    return directions, np.broadcast_to(area, lighting_head.ENV).ravel().astype(np.float32), samples, kernel


def _estimate_key(hdr, down):
    directions, area, candidates, kernel = _light_search()
    up = -down.astype(np.float32)
    elevation = directions @ up
    weight = area * elevation.clip(0)
    rgb = hdr.reshape(-1, 3).astype(np.float32, copy=False)
    ambient = np.median(rgb[elevation > 0.1], axis=0)
    excess = (rgb - ambient).clip(0)
    directional_energy = (excess @ lighting_head.LUMA) * weight
    scores = np.where(candidates @ up > 0.14, kernel @ directional_energy, 0.0)
    best = int(scores.argmax())
    if scores[best] <= 1e-8:
        return None
    lobe = kernel[best] * directional_energy
    direction = lobe @ directions
    direction /= np.linalg.norm(direction)
    local = ((directions @ direction - cos(radians(28))) / (1 - cos(radians(28)))).clip(0, 1)
    irradiance = weight @ rgb
    blocked = (weight * local) @ excess
    strength = (blocked / irradiance.clip(1e-6)).clip(0, 0.8)
    confidence = float(np.clip((strength @ lighting_head.LUMA - 0.025) / 0.10, 0, 1))
    spread = float(np.sqrt(2 * (lobe @ (1 - directions @ direction).clip(0)) / lobe.sum()))
    return direction, strength, confidence, np.clip(spread, 0.025, 0.24)


def _scene_shadow_strength(background, k, down, height, direction):
    """Match existing dark edges to the candidate shadow orientation on the ground."""
    h, w = background.shape[:2]
    small = cv2.resize(background, (160, 90), interpolation=cv2.INTER_AREA)
    linear = overlay.decode_lut("cpu").numpy()[small]
    logs = np.log(np.maximum(linear, 0.015))
    luminance = cv2.GaussianBlur(logs @ lighting_head.LUMA, (3, 3), 1.0)
    gx = cv2.Sobel(luminance, cv2.CV_32F, 1, 0, scale=0.125)
    gy = cv2.Sobel(luminance, cv2.CV_32F, 0, 1, scale=0.125)
    contrast = np.hypot(gx, gy)
    x, y = np.meshgrid(np.arange(160, dtype=np.float32), np.arange(90, dtype=np.float32))
    u, v = (x + 0.5) * w / 160, (y + 0.5) * h / 90
    p = down @ np.linalg.inv(k)
    inverse_z = (p[0] * u + p[1] * v + p[2]) / height
    vanishing = k @ (direction - (direction @ down) * down)
    dx = (vanishing[0] - u * vanishing[2]) * 160 / w
    dy = (vanishing[1] - v * vanishing[2]) * 90 / h
    across = (gx * dx + gy * dy) / np.maximum(contrast * np.hypot(dx, dy), 1e-6)
    ground_edge = (inverse_z > 1 / 35) & (inverse_z < 1 / 2) & (contrast > 0.13)
    ny, nx = 2.5 * gy / contrast.clip(1e-6), 2.5 * gx / contrast.clip(1e-6)
    delta = cv2.remap(logs, x + nx, y + ny, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) - cv2.remap(
        logs, x - nx, y - ny, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    neutral = ground_edge & (delta.min(axis=-1) > 0.14) & (np.ptp(delta, axis=-1) < 0.24)
    aligned = neutral & (abs(across) < 0.42)
    if aligned.sum() < 20 or aligned.sum() < 0.55 * neutral.sum():
        return None
    return (1 - np.exp(-np.median(delta[aligned], axis=0))).clip(0.1, 0.75)


def _pad(region, amount, hw):
    y0, y1, x0, x1 = region
    return max(0, y0 - amount), min(hw[0], y1 + amount), max(0, x0 - amount), min(hw[1], x1 + amount)


def _soften(mask, level, radius):
    hard = F.avg_pool2d(mask[None, None], 3, stride=1, padding=1)
    half = F.avg_pool2d(hard, 2, stride=2, ceil_mode=True, count_include_pad=False)
    size = 2 * max(1, (radius + 1) // 2) + 1
    broad = F.avg_pool2d(half, (1, size), stride=1, padding=(0, size // 2))
    broad = F.avg_pool2d(broad, (size, 1), stride=1, padding=(size // 2, 0))
    broad = F.interpolate(broad, size=mask.shape, mode="bilinear", align_corners=False)
    return hard[0, 0].lerp(broad[0, 0], level)


class GroundShadow:
    """Filter light parameters in world coordinates and project each current matte."""

    def __init__(self):
        self.direction = None
        self.strength = np.zeros(3, np.float32)
        self.spread = 0.06
        self.scene_strength = None
        self.frame = 0

    def _update_light(self, hdr, background, k, down, height, camera_to_world):
        estimate = _estimate_key(hdr, down)
        self.frame += 1
        if estimate is None:
            self.strength *= 0.85
        else:
            direction, strength, confidence, spread = estimate
            strength *= confidence
            world = camera_to_world @ direction
            if self.direction is None:
                self.direction = world
                self.strength = strength
                self.spread = spread
            elif confidence > 0.05:
                change = 0.13 * confidence
                blended = self.direction * (1 - change) + world * change
                self.direction = blended / np.linalg.norm(blended)
                self.spread += change * (spread - self.spread)
            if self.frame % 12 == 1 and confidence > 0.2 and height > 0:
                current = camera_to_world.T @ self.direction
                self.scene_strength = _scene_shadow_strength(background, k, down, height, current)
            if self.scene_strength is not None:
                strength = 0.6 * strength + 0.4 * confidence * self.scene_strength
            self.strength += 0.15 * (strength - self.strength)
        return None if self.direction is None else camera_to_world.T @ self.direction

    @torch.inference_mode()
    def cast(self, canvas, placement, k, down, height, estimates, background, camera_to_world=None):
        rotation = np.eye(3) if camera_to_world is None else camera_to_world
        direction = self._update_light(estimates["hdr"], background, k, down, height, rotation)
        if height <= 0:
            return None
        depth, normals = estimates["depth"][0, 0], estimates["normals"][0]
        h, w = depth.shape
        foot_x, foot_y, scale = ground.projected_placement(placement)
        x0, _, x1, _ = canvas.bbox
        width = (x1 - x0) * canvas.size_factor * scale
        rx = np.clip(0.29 * width, 2.0, 60.0)
        ry = max(1.5, rx * 0.32)
        contact = (
            max(0, floor(foot_y - 2.7 * ry)),
            min(h, ceil(foot_y + 2.7 * ry)),
            max(0, floor(foot_x - 2.7 * rx)),
            min(w, ceil(foot_x + 2.7 * rx)),
        )
        contact = contact if contact[0] < contact[1] and contact[2] < contact[3] else None
        key = None
        if direction is not None and self.strength.max() > 0.015 and -(down @ direction) > 0.12:
            matrix = shadows._projection(placement, k, down, height, direction)
            if matrix is not None:
                alpha = canvas.rgba[None, 3:4]
                ah, aw = alpha.shape[-2:]
                ax, ay = canvas.anchor
                s = canvas.size_factor
                to_billboard = np.array([[s, 0.0, -s * ax], [0.0, s, -s * ay], [0.0, 0.0, 1.0]])
                projection = matrix @ to_billboard
                corners = projection @ np.array([[0.0, aw, aw, 0.0], [0.0, 0.0, ah, ah], [1.0, 1.0, 1.0, 1.0]])
                box = shadows._screen_region(corners.T, depth.shape)
                if box is not None:
                    radius = int(np.clip(canvas.height * s * scale * self.spread * 0.32 / -(down @ direction), 2, 28))
                    key = (_pad(box, radius + 2, depth.shape), np.linalg.inv(projection), radius)
        if contact is None and key is None:
            return None

        regions = [b for b in (contact, key[0] if key else None) if b is not None]
        ty, by, lx, rx_bound = zip(*regions)
        y0, y1, x0, x1 = min(ty), max(by), min(lx), max(rx_bound)
        region = (y0, y1, x0, x1)
        rows = torch.arange(h, device=depth.device, dtype=depth.dtype) + 0.5
        cols = torch.arange(w, device=depth.device, dtype=depth.dtype) + 0.5
        loss = depth.new_zeros((y1 - y0, x1 - x0, 3))
        strength = depth.new_tensor(self.strength)
        if contact is not None:
            top, bottom, left, right = contact
            q = ((rows[top:bottom, None] - foot_y) / ry).square() + ((cols[None, left:right] - foot_x) / rx).square()
            patch = (0.14 * torch.exp(-0.5 * q) * (q < 7.29))[..., None] * (1 - strength)
            loss[top - y0 : bottom - y0, left - x0 : right - x0].add_(patch)
        if key is not None:
            (top, bottom, left, right), inverse, radius = key
            grid, valid = shadows._silhouette_grid(alpha, depth.new_tensor(inverse), key[0], rows, cols)
            warped = F.grid_sample(alpha, grid[None], align_corners=False)[0, 0] * valid
            source_y = (grid[..., 1] + 1) * (ah / 2)
            level = ((ay - source_y) / canvas.height).clamp(0, 1).sqrt()
            smoothed = _soften(warped, level, radius)
            loss[top - y0 : bottom - y0, left - x0 : right - x0].add_(smoothed[..., None] * strength)
        loss *= shadows._receivers(depth, normals, region, k, down, height, soft=True)[..., None]
        if not bool((loss > 1e-5).any()):
            return None
        return shadows.Shadow(region, (1 - loss).clamp(0, 1))
