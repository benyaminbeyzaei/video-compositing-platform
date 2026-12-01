"""Refine each live 720p frame with a one-pass diffusion checkpoint."""

from pathlib import Path

import numpy as np
import torch

from compositor.raster import NATIVE_HW

from .conditioning import COMBINED_VARIANTS, GEOMETRY_VARIANTS, JEPA_VARIANTS, LAYER_CHANNELS
from .diffusion_data import GBUFFER_CHANNELS
from .diffusion_model import ResidualDiffusion, VideoDenoiser
from .diffusion_train import autocast, generator, make_condition
from .jepa import DEFAULT_CHECKPOINT as JEPA_CHECKPOINT, DEFAULT_REPO as JEPA_REPO, FrameJEPA
from .lighting import LIGHTING_SHAPE


class LiveDiffusion:
    """Complete a one-pass refinement of each supplied 720p frame."""

    def __init__(self, checkpoint: str | Path, device="cuda", *, jepa_repo=JEPA_REPO, jepa_checkpoint=JEPA_CHECKPOINT):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        settings = saved["settings"]
        if settings["frames"] != 1 or tuple(settings["raster"]) != NATIVE_HW[::-1]:
            raise ValueError("Live refinement requires a single-frame 1280×720 checkpoint")
        self.variant, self.radius = settings["variant"], settings["radius"]
        self.device = torch.device(device)
        self.requires_lighting = "lighting_cache_sha256" in settings
        self.jepa_encoder = None
        if self.variant in JEPA_VARIANTS:
            self.jepa_encoder = FrameJEPA(self.device, repo=jepa_repo, checkpoint=jepa_checkpoint)
            if self.jepa_encoder.digest != settings.get("jepa_encoder_sha256"):
                raise ValueError("Live refinement requires the frozen JEPA encoder used by the training run")
        self.model = (
            VideoDenoiser(
                settings["width"],
                lighting=self.requires_lighting,
                jepa=self.jepa_encoder is not None,
                combined_geometry=self.variant in COMBINED_VARIANTS,
            )
            .to(self.device)
            .eval()
        )
        self.model.load_state_dict(saved["ema"])
        self.diffusion = ResidualDiffusion(self.device)
        self.noise = torch.randn((1, 3, 1, *NATIVE_HW), device=self.device, generator=generator(self.device, 940))
        paste = torch.zeros((*NATIVE_HW, 3), dtype=torch.uint8, device=self.device)
        mask = torch.ones(NATIVE_HW, dtype=torch.bool, device=self.device)
        geometry = (
            torch.zeros((*NATIVE_HW, GBUFFER_CHANNELS), dtype=torch.uint8, device=self.device)
            if self.requires_geometry
            else None
        )
        lighting = torch.zeros(LIGHTING_SHAPE, device=self.device) if self.requires_lighting else None
        self.render_tensor(paste, mask, geometry=geometry, lighting=lighting).cpu()

    @property
    def requires_geometry(self):
        return self.variant in GEOMETRY_VARIANTS

    @torch.inference_mode()
    def render_tensor(self, paste, mask, *, geometry=None, lighting=None):
        """Run diffusion on a uint8 RGB image and boolean matte, returning a tensor on the model device."""
        if paste.shape != (*NATIVE_HW, 3) or paste.dtype != torch.uint8:
            raise ValueError("Expected a 1280×720 uint8 RGB paste")
        if mask.shape != NATIVE_HW or mask.dtype != torch.bool:
            raise ValueError("Expected a 1280×720 boolean foreground mask")
        combined = self.variant in COMBINED_VARIANTS
        if self.requires_geometry:
            channels = (GBUFFER_CHANNELS, LAYER_CHANNELS) if combined else (GBUFFER_CHANNELS,)
            if (
                geometry is None
                or geometry.ndim != 3
                or geometry.shape[:2] != NATIVE_HW
                or geometry.shape[-1] not in channels
                or geometry.dtype != torch.uint8
            ):
                layout = "10 combined or 20 layered" if combined else "20"
                raise ValueError(f"Expected {layout} uint8 G-buffer/depth channels at 1280×720")
            buffers = geometry.to(self.device).permute(2, 0, 1)[None, :, None]
        else:
            buffers = None
        if self.requires_lighting:
            if lighting is None or lighting.shape != LIGHTING_SHAPE or not lighting.is_floating_point():
                raise ValueError("Expected a 32×64 RGB HDR map from the lighting head")
            if not torch.isfinite(lighting).all() or (lighting < 0).any():
                raise ValueError("HDR radiance must be finite and nonnegative")
            lighting = lighting.to(self.device)[None, None]
        elif lighting is not None:
            raise ValueError("This checkpoint has no lighting conditioning")
        rgb = paste.to(self.device).permute(2, 0, 1)[None, :, None].float() / 255
        fg = mask.to(self.device)[None, None, None].float()
        condition, edit = make_condition(rgb, fg, buffers, self.radius, combined_geometry=combined)
        tokens = self.jepa_encoder(rgb) if self.jepa_encoder is not None else None
        with autocast(self.device):
            output = self.diffusion.sample(
                self.model, condition, rgb, edit, 1, initial_noise=self.noise, lighting=lighting, jepa=tokens
            )
        return (output[0, :, 0].permute(1, 2, 0) * 255).round().byte().contiguous()

    def render(self, paste, mask, *, geometry=None, lighting=None):
        """Refine aligned NumPy inputs and return the completed RGB frame on the CPU."""

        def tensor(array):
            return torch.from_numpy(np.array(array, copy=True, order="C"))

        buffers = tensor(geometry) if geometry is not None else None
        hdr = tensor(lighting) if lighting is not None else None
        return self.render_tensor(tensor(paste), tensor(mask), geometry=buffers, lighting=hdr).cpu().numpy()
