"""Local calibration of single-frame visibility against the clean plate and source matte."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def crop_features(probability, alpha, rgb):
    """Build contextual features at quarter resolution; all three inputs use the placed ROI."""
    h, w = alpha.shape
    # Cap the context radius in 720p screen pixels. Adapt it to the object's extent.
    radius = max(1, min(6, round(max(h, w) / 64)))
    size = (max(1, round(h / 4)), max(1, round(w / 4)))
    frame = rgb.permute(2, 0, 1).float() / 255
    inputs = torch.cat((probability[None], alpha[None], frame), dim=0)
    small = F.interpolate(inputs[None], size=size, mode="area")
    p, a, color = small[:, :1], small[:, 1:2], small[:, 2:]
    gray = color.mean(dim=1, keepdim=True)
    stats = torch.cat(
        (a, a * p, a * p.square(), a * color, a * color * p, a * color.square().sum(dim=1, keepdim=True)), dim=1
    )
    stats = F.avg_pool2d(stats, radius * 2 + 1, 1, radius, count_include_pad=False)
    support, moments = stats[:, :1], stats[:, 1:] / stats[:, :1].clamp_min(0.001)
    local, pp, mean_color, cross, cc = moments.split((1, 1, 3, 3, 1), dim=1)
    spread = (pp - local.square()).clamp_min(0).sqrt()
    color_variance = (cc - mean_color.square().sum(dim=1, keepdim=True)).clamp_min(0)
    # Local least-squares color evidence for which side of an occluder the pixel belongs to.
    residual = color - mean_color
    color_vote = ((cross - mean_color * local) * residual).sum(dim=1, keepdim=True) / (color_variance + 0.004)
    yy = torch.linspace(-0.5, 0.5, size[0], device=p.device)[None, None, :, None].expand_as(p)
    xx = torch.linspace(-0.5, 0.5, size[1], device=p.device)[None, None, None, :].expand_as(p)
    mean = ((p * a).sum() / a.sum().clamp_min(1)).expand_as(p)
    extent = torch.full_like(p, math.log(max(h, w) / 192))
    return torch.cat(
        (
            p - 0.5,
            local - p,
            support - 1,
            spread,
            mean - 0.5,
            gray - 0.4,
            color_vote.clamp(-1, 1),
            color_variance.sqrt(),
            xx,
            yy,
            xx.abs(),
            yy.abs(),
            extent,
            color,
            residual,
        ),
        dim=1,
    )


class VisibilityRefiner(nn.Sequential):
    """Two pointwise layers estimate a bounded log-odds correction to the native mask."""

    def __init__(self):
        super().__init__(nn.Conv2d(19, 24, 1), nn.SiLU(), nn.Conv2d(24, 1, 1))
        nn.init.zeros_(self[-1].weight)
        nn.init.zeros_(self[-1].bias)

    def correct(self, probability, alpha, rgb):
        features = crop_features(probability, alpha, rgb)
        learned = self(features).clamp(-2, 2)
        # Preserve confidently hidden areas. Revealing more of the source requires
        # stronger evidence than keeping the clean plate at a disputed pixel.
        delta = learned.clamp_max(0) + 0.3 * learned.clamp_min(0)
        # Near the source silhouette, include the clear-side support from adjacent
        # opaque pixels. Inside the silhouette, align with clean-plate color edges.
        boundary = -features[:, 2:3]
        clear = (features[:, :1] + features[:, 1:2]).clamp_min(0)
        delta = delta + 2 * boundary * clear + 1.5 * features[:, 6:7].clamp(-0.6, 0.6)
        delta = F.interpolate(delta, size=alpha.shape, mode="bilinear", align_corners=False)[0, 0]
        return torch.sigmoid(torch.logit(probability, eps=1.0e-5) + delta)
