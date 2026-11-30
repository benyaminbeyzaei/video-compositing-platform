"""Small spatiotemporal denoiser and masked residual diffusion schedule."""

import math

import torch
from torch import nn
import torch.nn.functional as F

from .conditioning import LAYER_CHANNELS
from .diffusion_data import GBUFFER_CHANNELS
from .jepa import DIM as JEPA_DIM, GRID as JEPA_GRID
from .lighting import LIGHTING_SHAPE


PATCH = 4
RGB_CONDITION_CHANNELS = 5  # pasted RGB, foreground mask, edit mask
CONDITION_CHANNELS = RGB_CONDITION_CHANNELS + GBUFFER_CHANNELS


def combined_input_weights(weight, *, rgb_seed):
    """Convert the old pixel-unshuffled input projection to one G-buffer layer."""
    prefix = (3 + RGB_CONDITION_CHANNELS) * PATCH**2
    layer = LAYER_CHANNELS * PATCH**2
    rgb, background, foreground = weight.split((prefix, layer, layer), dim=1)
    combined = torch.zeros_like(background) if rgb_seed else (background + foreground) * 0.5
    return torch.cat((rgb, combined), dim=1)


class SpatialBlock(nn.Module):
    def __init__(self, channels, embedding):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.film = nn.Linear(embedding, 2 * channels)

    def forward(self, x, time):
        y = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.film(time)[:, :, None, None].chunk(2, dim=1)
        return x + self.conv2(F.silu(self.norm2(y) * (1 + scale) + shift))


class TemporalBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.conv = nn.Conv3d(channels, channels, (3, 1, 1), padding=(1, 0, 0))

    def forward(self, x, batch, frames):
        _, channels, height, width = x.shape
        video = x.reshape(batch, frames, channels, height, width).transpose(1, 2)
        y = F.silu(self.norm(video)).contiguous(memory_format=torch.channels_last_3d)
        y = self.conv(y).transpose(1, 2).reshape_as(x)
        return x + y


class VideoDenoiser(nn.Module):
    def __init__(self, width=48, *, lighting=False, jepa=False, combined_geometry=False):
        super().__init__()
        embedding = 4 * width
        freq = torch.exp(torch.linspace(0, -math.log(10_000), width // 2))
        self.register_buffer("frequencies", freq, persistent=False)
        self.time = nn.Sequential(nn.Linear(width, embedding), nn.SiLU(), nn.Linear(embedding, embedding))
        geometry_channels = LAYER_CHANNELS if combined_geometry else GBUFFER_CHANNELS
        self.input = nn.Conv2d((3 + RGB_CONDITION_CHANNELS + geometry_channels) * PATCH**2, width, 1)
        self.enc1 = SpatialBlock(width, embedding)
        self.down1 = nn.Conv2d(width, 2 * width, 4, stride=2, padding=1)
        self.enc2 = SpatialBlock(2 * width, embedding)
        self.time_enc = TemporalBlock(2 * width)
        self.down2 = nn.Conv2d(2 * width, 3 * width, 4, stride=2, padding=1)
        self.mid1 = SpatialBlock(3 * width, embedding)
        self.time_mid = TemporalBlock(3 * width)
        self.mid2 = SpatialBlock(3 * width, embedding)
        self.up2 = nn.Conv2d(3 * width, 2 * width, 1)
        self.dec2 = SpatialBlock(2 * width, embedding)
        self.time_dec = TemporalBlock(2 * width)
        self.up1 = nn.Conv2d(2 * width, width, 1)
        self.dec1 = SpatialBlock(width, embedding)
        self.output = nn.Conv2d(width, 3 * PATCH**2, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        self.lighting_projection = None
        if lighting:
            inputs = math.prod((LIGHTING_SHAPE[0] // 4, LIGHTING_SHAPE[1] // 4, LIGHTING_SHAPE[2]))
            self.lighting_projection = nn.Sequential(nn.Linear(inputs, embedding), nn.SiLU(),
                                                      nn.Linear(embedding, embedding))
            nn.init.zeros_(self.lighting_projection[-1].weight)
            nn.init.zeros_(self.lighting_projection[-1].bias)
        self.jepa_projection = None
        if jepa:
            self.jepa_projection = nn.Sequential(nn.LayerNorm(JEPA_DIM), nn.Linear(JEPA_DIM, 3 * width))
            nn.init.zeros_(self.jepa_projection[-1].weight)
            nn.init.zeros_(self.jepa_projection[-1].bias)

    def forward(self, noisy, condition, timesteps, *, lighting=None, jepa=None):
        batch, _, frames, height, width = noisy.shape
        angle = timesteps[:, None].float() * self.frequencies[None, :]
        time = self.time(torch.cat((angle.cos(), angle.sin()), dim=1)).repeat_interleave(frames, dim=0)
        if self.lighting_projection is not None:
            if lighting is None or lighting.shape != (batch, frames, *LIGHTING_SHAPE):
                raise ValueError("Expected a camera-relative HDR map for each input frame")
            hdr = lighting.flatten(0, 1).permute(0, 3, 1, 2).float()
            # Pool radiance before compressing high values, preserving directional bins.
            features = F.avg_pool2d(hdr, 4).log1p().flatten(1)
            time = time + self.lighting_projection(features)
        elif lighting is not None:
            raise ValueError("This denoiser was trained without lighting conditioning")
        x = torch.cat((noisy, condition), dim=1).transpose(1, 2).flatten(0, 1)
        x = F.pixel_unshuffle(x, PATCH).contiguous(memory_format=torch.channels_last)
        skip1 = self.enc1(self.input(x), time)
        skip2 = self.time_enc(self.enc2(self.down1(skip1), time), batch, frames)
        x = self.down2(skip2)
        if self.jepa_projection is not None:
            if frames != 1 or jepa is None or jepa.shape != (batch, math.prod(JEPA_GRID), JEPA_DIM):
                raise ValueError("Expected one aligned 24×42 grid of JEPA tokens per input frame")
            features = self.jepa_projection(jepa.float()).transpose(1, 2).reshape(batch, -1, *JEPA_GRID)
            x = x + F.interpolate(features, size=x.shape[-2:], mode="bilinear", align_corners=False)
        elif jepa is not None:
            raise ValueError("This denoiser was trained without JEPA conditioning")
        x = self.mid1(x, time)
        x = self.mid2(self.time_mid(x, batch, frames), time)
        x = self.dec2(self.up2(F.interpolate(x, scale_factor=2, mode="nearest")) + skip2, time)
        x = self.time_dec(x, batch, frames)
        x = self.dec1(self.up1(F.interpolate(x, scale_factor=2, mode="nearest")) + skip1, time)
        x = F.pixel_shuffle(self.output(x), PATCH)
        return x.reshape(batch, frames, 3, height, width).transpose(1, 2)


class ResidualDiffusion:
    def __init__(self, device, timesteps=1000):
        self.timesteps = timesteps
        # Cosine cumulative schedule. The final time used for sampling is nearly pure noise.
        phase = ((torch.arange(timesteps + 1, dtype=torch.float64) / timesteps + 0.008) / 1.008)
        curve = (phase * math.pi / 2).cos().square()
        alpha_bar = (curve[1:] / curve[0]).clamp(min=1e-6).float().to(device)
        self.alpha = alpha_bar.sqrt()
        self.sigma = (1 - alpha_bar).sqrt()

    def training_pair(self, residual, edit, generator, *, terminal=False):
        if terminal:
            time = torch.full((len(residual),), self.timesteps - 1, device=residual.device, dtype=torch.long)
        else:
            time = torch.randint(self.timesteps, (len(residual),), device=residual.device, generator=generator)
        noise = torch.randn(residual.shape, device=residual.device, generator=generator) * edit
        alpha = self.alpha[time, None, None, None, None]
        sigma = self.sigma[time, None, None, None, None]
        return alpha * residual + sigma * noise, time

    @torch.inference_mode()
    def sample(self, model, condition, pasted, edit, steps, generator=None, *,
               initial_noise=None, lighting=None, jepa=None):
        """Deterministic DDIM updates given a fixed initial noise tensor."""
        if initial_noise is None:
            initial_noise = torch.randn(pasted.shape, device=pasted.device, generator=generator)
        x = initial_noise * edit
        times = [self.timesteps - 1] if steps == 1 else torch.linspace(self.timesteps - 1, 0, steps).long().tolist()
        kwargs = {} if lighting is None else {"lighting": lighting}
        if jepa is not None:
            kwargs["jepa"] = jepa
        for i, time in enumerate(times):
            alpha, sigma = self.alpha[time], self.sigma[time]
            batch_time = torch.full((len(x),), time, device=x.device, dtype=torch.long)
            residual = model(x, condition, batch_time, **kwargs).float().clamp(-pasted, 1 - pasted) * edit
            if i + 1 < len(times):
                next_time = times[i + 1]
                noise = (x - alpha * residual) / sigma
                x = self.alpha[next_time] * residual + self.sigma[next_time] * noise
        return (pasted + residual).clamp(0, 1)
