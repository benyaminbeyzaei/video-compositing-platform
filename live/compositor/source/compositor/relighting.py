"""Shade the placed foreground using the compositor's dense and HDR heads."""

import torch
import torch.nn.functional as F

from . import lighting_head, overlay


REQUIRED_HEADS = ("camera", "geometry", "materials", "hdr")
COMPOSITE_HEADS = frozenset(("segmentation", "geometry", "materials", "geometry_materials"))


def _env_coordinates(direction):
    """Map camera-relative directions to a lat-long texture padded at the seam."""
    x, y, z = direction.unbind(dim=-1)
    width = lighting_head.ENV[1]
    u = torch.atan2(x, -z) / (2 * torch.pi) + 0.5
    v = torch.acos(y.clamp(-1, 1)) / torch.pi
    return torch.stack((2 * (u * width + 1) / (width + 2) - 1, 2 * v - 1), dim=-1)


def _camera_vectors(rows, cols, intrinsics):
    fx, fy, cx, cy = intrinsics
    y, x = torch.meshgrid((rows + 0.5 - cy) / fy, (cols + 0.5 - cx) / fx, indexing="ij")
    # Surface to camera, in the HDR head's right/up/back basis.
    return F.normalize(torch.stack((-x, y, torch.ones_like(x)), dim=-1), dim=-1)


class Shader:
    """Approximate diffuse and specular image-based lighting in linear light."""

    def __init__(self, device):
        self.device = device
        self.kernels = None

    def _environment(self, hdr):
        h, w = lighting_head.ENV
        if self.kernels is None:
            directions = torch.from_numpy(lighting_head.rays((h, w))).to(self.device).reshape(-1, 3)
            cosine = (directions @ directions.T).clamp(0, 1)
            area = torch.sin((torch.arange(h, device=self.device) + 0.5) * torch.pi / h).repeat_interleave(w)
            # Progressively broader reflection lobes for roughness .25 through 1.
            self.kernels = torch.stack([F.normalize(cosine.pow(power) * area, p=1, dim=-1) for power in (96, 16, 3, 1)])
        radiance = torch.as_tensor(hdr, device=self.device, dtype=torch.float32).reshape(h * w, 3)
        filtered = self.kernels @ radiance
        maps = torch.cat((radiance[None], filtered)).reshape(-1, h, w, 3).permute(3, 0, 1, 2)[None]
        maps = torch.cat((maps[..., -1:], maps, maps[..., :1]), dim=-1)
        return maps[:, :, -1].contiguous(), maps

    def _shade(self, normals, materials, base, view, diffuse_map, glossy_maps, *, source=None):
        # Geometry normals are OpenCV optical (right/down/forward).
        normal = F.normalize(normals * normals.new_tensor([1.0, -1.0, -1.0]), dim=-1)
        metallic, specular, roughness = materials.split(1, dim=-1)
        diffuse_uv = _env_coordinates(normal)
        diffuse = F.grid_sample(diffuse_map, diffuse_uv[None], padding_mode="border", align_corners=False)
        diffuse = diffuse[0].permute(1, 2, 0)

        cosine = (normal * view).sum(dim=-1, keepdim=True)
        reflected = 2 * cosine * normal - view
        # Interpolate between the angular prefilters according to perceptual roughness.
        levels = glossy_maps.shape[2]
        level = 2 * ((levels - 1) * roughness + 0.5) / levels - 1
        glossy_uv = torch.cat((_env_coordinates(reflected), level), dim=-1)
        glossy = F.grid_sample(glossy_maps, glossy_uv[None, None], padding_mode="border", align_corners=False)
        glossy = glossy[0, :, 0].permute(1, 2, 0)
        f0 = torch.lerp(0.08 * specular, base, metallic)
        # Regularize estimated foreground rough lobes at grazing angles. Keep
        # the HDR head's existing scene radiance convention for exposure fitting.
        grazing = 1 if source is None else torch.maximum(1 - roughness, f0)
        fresnel = f0 + (grazing - f0) * (1 - cosine.clamp(0, 1)).pow(5)
        reflection = glossy * fresnel * (cosine > 0)
        diffuse = diffuse * base * (1 - metallic) * (1 - f0)
        if source is not None:
            # A coarse material prediction can assign almost all the light on
            # coloured paint to a neutral lobe. Reassign that energy using the
            # observed hue, while retaining the destination light's colour.
            lo, hi = torch.aminmax(source, dim=-1, keepdim=True)
            saturation = (hi - lo) / (hi + 0.0015)
            confidence = ((saturation - 0.04) / 0.45).clamp(0, 1) * 0.9
            luma = base.new_tensor(lighting_head.LUMA)
            tinted = reflection * (source + 0.0006)
            energy = reflection @ luma
            scale = energy / (tinted @ luma).clamp_min(1e-8)
            share = energy / ((diffuse + reflection) @ luma).clamp_min(1e-6)
            blend = confidence * (1.7 * share[..., None]).clamp_max(1)
            reflection = torch.lerp(reflection, tinted * scale[..., None], blend)
        return diffuse + reflection

    @staticmethod
    def _foreground_base(base, colour, alpha, protection=1.0):
        # Transfer source color and texture while limiting how much baked light
        # can lift a surface that the material head predicts is dark.
        source = colour.permute(1, 2, 0) / alpha[..., None].clamp_min(1e-6)
        luma = base.new_tensor(lighting_head.LUMA)
        source_luma = source @ luma
        weights = alpha.square()
        log_luma = (source_luma + 0.015).log()
        radius = max(1, min(12, max(alpha.shape) // 24))
        kernel = 2 * radius + 1
        moment = torch.stack((log_luma * weights, weights))[None]
        moment = F.avg_pool2d(moment, (1, kernel), stride=1, padding=(0, radius))
        average, support = F.avg_pool2d(moment, (kernel, 1), stride=1, padding=(radius, 0))[0]
        local = torch.where(support > 1e-6, average / support.clamp_min(1e-6), log_luma)
        confidence = (source_luma / 0.03).clamp(0, 1)
        detail = (0.55 * confidence * (log_luma - local).clamp(-0.55, 0.55)).exp()
        base_luma = base @ luma
        source_total = (source_luma * weights).sum()
        source_scale = ((base_luma * weights).sum() / source_total.clamp_min(1e-6)).clamp(0.25, 4.0)
        tinted = base.lerp((source * source_scale).clamp(0, 1), 0.65)
        tinted = torch.where(source_total > 1e-6, tinted, base)
        # A bound in luminance keeps the RGB ratios and leaves dark texture
        # intact. Brighter albedos allow more headroom for source detail.
        headroom = 1 + (8 * (base_luma - 0.015)).clamp(0, 1)
        limit = base_luma * detail * headroom
        attenuation = (limit / (tinted @ luma).clamp_min(1e-6)).clamp_max(1)
        # If the source is bright on a predicted black material, strengthen the
        # bound only when surrounding surfaces also support a dim placement.
        conflict = ((source_luma - 0.04) / 0.1).clamp(0, 1) * ((0.04 - base_luma) / 0.035).clamp(0, 1)
        protection = torch.as_tensor(protection, device=base.device)
        protection = protection + (1 - protection) * conflict * (8 * protection).clamp_max(1)
        return tinted * (1 - protection * (1 - attenuation))[..., None]

    @staticmethod
    def _exposure(render, background, depth, outside, nearby=None):
        # Fit the scene's radiance scale and a separate anchor for dark display
        # tones. Dark samples keep bright surfaces from setting the black floor.
        luma = render.new_tensor(lighting_head.LUMA)
        predicted = render @ luma
        linear = overlay.to_linear(background)
        display_luma = linear @ luma
        observed = (linear / (1 - linear).clamp_min(0.05)) @ luma
        surfaces = outside & (depth > 0) & (depth < 99.5)
        valid = surfaces & (predicted > 0.005)
        valid &= (display_luma > 0.01) & (linear.amax(dim=-1) < 0.9)
        ratio = observed / predicted.clamp_min(0.005)
        count = valid.sum()
        gain = torch.nanmedian(torch.where(valid, ratio, torch.nan))
        gain = torch.where(count >= 16, gain.clamp(0.125, 8), 1.0)
        dark = valid & (display_luma < 0.05)
        dark_count = dark.sum()
        dark_gain = torch.nanmedian(torch.where(dark, ratio, torch.nan))
        dark_gain = torch.where(dark_count > 0, dark_gain.clamp(min=0.25 * gain, max=gain), gain)
        coverage = ((dark_count / count.clamp_min(1) - 0.1) / 0.35).clamp(0, 1)
        sample_support = ((dark_count - 12) / 20).clamp(0, 1)
        dark_gain = torch.lerp(gain, dark_gain, coverage * sample_support)

        # Use nearby clean surfaces to judge how strongly to suppress source
        # luminance. Keep the existing texture transfer in well-lit regions.
        local = surfaces if nearby is None else surfaces & nearby
        local = torch.where(local.sum() >= 16, local, surfaces)
        scene_level = torch.nanmedian(torch.where(local, display_luma, torch.nan))
        protection = (1 - (scene_level - 0.09) / 0.15).clamp(0, 1)
        protection = torch.where(torch.isfinite(protection), protection, 1.0)
        # An HDR sky fit can overlight a local receiver in shade. Use its
        # clean surround to attenuate the gain when enough surfaces agree.
        if nearby is not None:
            near = nearby & valid
            local_ratio = torch.nanmedian(torch.where(near, ratio, torch.nan))
            strength = ((near.sum() - 12) / 52).clamp(0, 1)
            shadow_weight = ((0.5 - scene_level) / 0.3).nan_to_num(nan=0.0).clamp(0, 1)
            factor = (local_ratio / gain).nan_to_num(nan=1.0).clamp(0.5, 1.0) ** (0.7 * strength * shadow_weight)
            gain = gain * factor
            dark_gain = dark_gain * factor
        return gain, dark_gain, protection

    @staticmethod
    def _apply_exposure(lit, gain, dark_gain):
        luma = (lit @ lit.new_tensor(lighting_head.LUMA)) * gain
        display_luma = luma / (1 + luma)
        weight = ((display_luma - 0.025) / 0.075).clamp(0, 1)
        weight = weight.square() * (3 - 2 * weight)
        return lit * torch.lerp(dark_gain, gain, weight)[..., None]

    @staticmethod
    def _restore_detail(foreground, source, alpha, protection):
        # Reconstruct the illumination change at a coarser scale than the source
        # image so logos, spokes and panel seams survive the dense head's grid.
        # Use a smaller support on small objects to keep their broad baked
        # lighting out of the detail band. Opaque samples guide both averages.
        luma = foreground.new_tensor(lighting_head.LUMA)
        log_source = (source @ luma + 0.0015).log()
        log_gain = (foreground @ luma + 0.0015).log() - log_source
        weight = alpha.square()
        moments = torch.stack((log_gain * weight, log_source * weight, weight))[None]
        scale = max(3, min(24, min(alpha.shape) // 9))
        size = tuple(max(1, round(n / scale)) for n in alpha.shape)
        low = F.adaptive_avg_pool2d(moments, size)
        gain_sum, source_sum, support = F.interpolate(low, size=alpha.shape, mode="bilinear", align_corners=False)[0]
        support = support.clamp_min(1e-8)
        local_gain = gain_sum / support
        local_source = source_sum / support
        source_detail = (log_source - local_source).abs()
        detail = (local_gain - log_gain).clamp(-source_detail, source_detail)
        # Preserve directional lighting on large surfaces and limit transferred
        # source shadows and quantization noise to less than one stop.
        correction = detail.clamp(-0.8, 0.8)
        dark_source = (1 - local_source.exp() / 0.12).clamp(0, 1)
        excess = protection * dark_source * local_gain.clamp(0, 1.0)
        # Apply the gain before the Reinhard shoulder to preserve highlights.
        gain = (0.8 * correction - 0.65 * excess).exp()[..., None]
        return foreground * gain / (1 + foreground * (gain - 1))

    @torch.inference_mode()
    def render(self, background, rough, info, estimates, intrinsics, *, shadow=None, foreground_gbuffer=None):
        """Return shaded RGB bytes and the scene exposure anchor.

        The optional placed foreground G-buffer contains optical normals, material
        parameters and linear base colour, each in HWC layout within the matte region.
        """
        out = rough.clone()
        backdrop = background
        if shadow is not None:
            sy0, sy1, sx0, sx1 = shadow.region
            receiver = (slice(sy0, sy1), slice(sx0, sx1))
            linear = overlay.to_linear(background[receiver])
            # Reduce scene radiance, then return to the display-linear Reinhard curve.
            reduced = linear * shadow.gain
            backdrop = background.clone()
            backdrop[receiver] = overlay.to_u8(reduced / (1 - linear + reduced).clamp_min(1e-6))
            out[receiver] = backdrop[receiver]
        if not info.get("visible", True):
            return out, None
        normals = estimates["normals"][0].permute(1, 2, 0)
        materials = estimates["materials"][0].permute(1, 2, 0)
        params, rgb = materials.split(3, dim=-1)
        depth = estimates["depth"][0, 0]
        h, w = background.shape[:2]
        y0, y1, x0, x1 = info["region"]
        alpha = info["alpha"]
        maps = self._environment(estimates["hdr"])
        rows = torch.arange(h, device=self.device, dtype=torch.float32)
        cols = torch.arange(w, device=self.device, dtype=torch.float32)

        # Sample at a regular stride across the raster for exposure. Exclude the
        # whole placement window so the pasted object cannot anchor its own exposure.
        step = 16
        sample = (slice(None, None, step),) * 2
        sample_rows, sample_cols = rows[::step], cols[::step]
        outside = (
            (sample_rows[:, None] < y0)
            | (sample_rows[:, None] >= y1)
            | (sample_cols[None, :] < x0)
            | (sample_cols[None, :] >= x1)
        )
        nearby = (
            (sample_rows[:, None] >= y0 - 64)
            & (sample_rows[:, None] < y1 + 64)
            & (sample_cols[None, :] >= x0 - 64)
            & (sample_cols[None, :] < x1 + 64)
        )
        lowres = self._shade(
            normals[sample],
            params[sample],
            overlay.srgb_to_linear(rgb[sample]),
            _camera_vectors(sample_rows, sample_cols, intrinsics),
            *maps,
        )
        gain, dark_gain, protection = self._exposure(lowres, background[sample], depth[sample], outside, nearby)

        region = (slice(y0, y1), slice(x0, x1))
        source = None
        if foreground_gbuffer is None:
            normal, material = normals[region], params[region]
            source = info["colour"].permute(1, 2, 0) / alpha[..., None].clamp_min(1e-6)
            base = self._foreground_base(overlay.srgb_to_linear(rgb[region]), info["colour"], alpha, protection)
        else:
            normal, material, base = foreground_gbuffer
        lit = self._shade(
            normal, material, base, _camera_vectors(rows[y0:y1], cols[x0:x1], intrinsics), *maps, source=source
        )
        lit = self._apply_exposure(lit, gain, dark_gain)
        foreground = lit / (1 + lit)
        if source is not None:
            foreground = self._restore_detail(foreground, source, alpha, protection).clamp(0, 1)
        blended = overlay.to_linear(backdrop[region]).lerp(foreground, alpha[..., None])
        out[region] = torch.where((alpha > 0)[..., None], overlay.to_u8(blended), out[region])
        return out, gain
