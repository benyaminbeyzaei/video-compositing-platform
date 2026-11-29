"""Shade the placed foreground using the compositor's dense and HDR heads."""

import torch
import torch.nn.functional as F

from . import lighting_head, overlay


REQUIRED_HEADS = ('camera', 'geometry', 'materials', 'hdr')
COMPOSITE_HEADS = frozenset(('segmentation', 'geometry', 'materials', 'geometry_materials'))


def _env_coordinates(direction):
    """Map camera-relative directions to a lat-long texture padded at the seam."""
    x, y, z = direction.unbind(dim=-1)
    width = lighting_head.ENV[1]
    u = torch.atan2(x, -z) / (2 * torch.pi) + .5
    v = torch.acos(y.clamp(-1, 1)) / torch.pi
    return torch.stack((2 * (u * width + 1) / (width + 2) - 1, 2 * v - 1), dim=-1)


def _camera_vectors(rows, cols, intrinsics):
    fx, fy, cx, cy = intrinsics
    y, x = torch.meshgrid((rows + .5 - cy) / fy, (cols + .5 - cx) / fx, indexing='ij')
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
            area = torch.sin((torch.arange(h, device=self.device) + .5) * torch.pi / h).repeat_interleave(w)
            # Progressively broader reflection lobes for roughness .25 through 1.
            self.kernels = torch.stack([F.normalize(cosine.pow(power) * area, p=1, dim=-1)
                                        for power in (96, 16, 3, 1)])
        radiance = torch.as_tensor(hdr, device=self.device, dtype=torch.float32).reshape(h * w, 3)
        filtered = self.kernels @ radiance
        maps = torch.cat((radiance[None], filtered)).reshape(-1, h, w, 3).permute(3, 0, 1, 2)[None]
        maps = torch.cat((maps[..., -1:], maps, maps[..., :1]), dim=-1)
        return maps[:, :, -1].contiguous(), maps

    def _shade(self, normals, materials, base, view, diffuse_map, glossy_maps):
        # Geometry normals are OpenCV optical (right/down/forward).
        normal = F.normalize(normals * normals.new_tensor([1., -1., -1.]), dim=-1)
        metallic, specular, roughness = materials.split(1, dim=-1)
        diffuse_uv = _env_coordinates(normal)
        diffuse = F.grid_sample(diffuse_map, diffuse_uv[None], padding_mode='border', align_corners=False)
        diffuse = diffuse[0].permute(1, 2, 0)

        cosine = (normal * view).sum(dim=-1, keepdim=True)
        reflected = 2 * cosine * normal - view
        # Interpolate between the angular prefilters according to perceptual roughness.
        levels = glossy_maps.shape[2]
        level = 2 * ((levels - 1) * roughness + .5) / levels - 1
        glossy_uv = torch.cat((_env_coordinates(reflected), level), dim=-1)
        glossy = F.grid_sample(glossy_maps, glossy_uv[None, None], padding_mode='border', align_corners=False)
        glossy = glossy[0, :, 0].permute(1, 2, 0)
        f0 = torch.lerp(.08 * specular, base, metallic)
        fresnel = f0 + (1 - f0) * (1 - cosine.clamp(0, 1)).pow(5)
        return diffuse * base * (1 - metallic) * (1 - f0) + glossy * fresnel * (cosine > 0)

    @staticmethod
    def _foreground_base(base, colour, alpha, protection=1.):
        # Transfer source color and texture while limiting how much baked light
        # can lift a surface that the material head predicts is dark.
        source = colour.permute(1, 2, 0) / alpha[..., None].clamp_min(1e-6)
        luma = base.new_tensor(lighting_head.LUMA)
        source_luma = source @ luma
        weights = alpha.square()
        log_luma = (source_luma + .015).log()
        radius = max(1, min(12, max(alpha.shape) // 24))
        kernel = 2 * radius + 1
        moment = torch.stack((log_luma * weights, weights))[None]
        moment = F.avg_pool2d(moment, (1, kernel), stride=1, padding=(0, radius))
        average, support = F.avg_pool2d(moment, (kernel, 1), stride=1, padding=(radius, 0))[0]
        local = torch.where(support > 1e-6, average / support.clamp_min(1e-6), log_luma)
        confidence = (source_luma / .03).clamp(0, 1)
        detail = (.55 * confidence * (log_luma - local).clamp(-.55, .55)).exp()
        base_luma = base @ luma
        source_total = (source_luma * weights).sum()
        source_scale = ((base_luma * weights).sum() / source_total.clamp_min(1e-6)).clamp(.25, 4.)
        tinted = base.lerp((source * source_scale).clamp(0, 1), .65)
        tinted = torch.where(source_total > 1e-6, tinted, base)
        # A bound in luminance keeps the RGB ratios and leaves dark texture
        # intact. Brighter albedos allow more headroom for source detail.
        headroom = 1 + (8 * (base_luma - .015)).clamp(0, 1)
        limit = base_luma * detail * headroom
        attenuation = (limit / (tinted @ luma).clamp_min(1e-6)).clamp_max(1)
        return tinted * (1 - protection * (1 - attenuation))[..., None]

    @staticmethod
    def _exposure(render, background, depth, outside, nearby=None):
        # Fit the scene's radiance scale and a separate anchor for dark display
        # tones. Dark samples keep bright surfaces from setting the black floor.
        luma = render.new_tensor(lighting_head.LUMA)
        predicted = render @ luma
        linear = overlay.to_linear(background)
        display_luma = linear @ luma
        observed = (linear / (1 - linear).clamp_min(.05)) @ luma
        surfaces = outside & (depth > 0) & (depth < 99.5)
        valid = surfaces & (predicted > .005)
        valid &= (display_luma > .01) & (linear.amax(dim=-1) < .9)
        ratio = observed / predicted.clamp_min(.005)
        count = valid.sum()
        gain = torch.nanmedian(torch.where(valid, ratio, torch.nan))
        gain = torch.where(count >= 16, gain.clamp(.125, 8), 1.)
        dark = valid & (display_luma < .05)
        dark_count = dark.sum()
        dark_gain = torch.nanmedian(torch.where(dark, ratio, torch.nan))
        dark_gain = torch.where(dark_count > 0, dark_gain.clamp(min=.25 * gain, max=gain), gain)
        coverage = ((dark_count / count.clamp_min(1) - .1) / .35).clamp(0, 1)
        sample_support = ((dark_count - 12) / 20).clamp(0, 1)
        dark_gain = torch.lerp(gain, dark_gain, coverage * sample_support)

        # Use nearby clean surfaces to judge how strongly to suppress source
        # luminance. Keep the existing texture transfer in well-lit regions.
        local = surfaces if nearby is None else surfaces & nearby
        local = torch.where(local.sum() >= 16, local, surfaces)
        scene_level = torch.nanmedian(torch.where(local, display_luma, torch.nan))
        protection = (1 - (scene_level - .09) / .15).clamp(0, 1)
        protection = torch.where(torch.isfinite(protection), protection, 1.)
        return gain, dark_gain, protection

    @staticmethod
    def _apply_exposure(lit, gain, dark_gain):
        luma = (lit @ lit.new_tensor(lighting_head.LUMA)) * gain
        display_luma = luma / (1 + luma)
        weight = ((display_luma - .025) / .075).clamp(0, 1)
        weight = weight.square() * (3 - 2 * weight)
        return lit * torch.lerp(dark_gain, gain, weight)[..., None]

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
        if not info.get('visible', True):
            return out, None
        normals = estimates['normals'][0].permute(1, 2, 0)
        materials = estimates['materials'][0].permute(1, 2, 0)
        params, rgb = materials.split(3, dim=-1)
        depth = estimates['depth'][0, 0]
        h, w = background.shape[:2]
        y0, y1, x0, x1 = info['region']
        alpha = info['alpha']
        maps = self._environment(estimates['hdr'])
        rows = torch.arange(h, device=self.device, dtype=torch.float32)
        cols = torch.arange(w, device=self.device, dtype=torch.float32)

        # Sample at a regular stride across the raster for exposure. Exclude the
        # whole placement window so the pasted object cannot anchor its own exposure.
        step = 16
        sample = (slice(None, None, step),) * 2
        sample_rows, sample_cols = rows[::step], cols[::step]
        outside = ((sample_rows[:, None] < y0) | (sample_rows[:, None] >= y1) |
                   (sample_cols[None, :] < x0) | (sample_cols[None, :] >= x1))
        nearby = ((sample_rows[:, None] >= y0 - 64) & (sample_rows[:, None] < y1 + 64) &
                  (sample_cols[None, :] >= x0 - 64) & (sample_cols[None, :] < x1 + 64))
        lowres = self._shade(normals[sample], params[sample], overlay.srgb_to_linear(rgb[sample]),
                             _camera_vectors(sample_rows, sample_cols, intrinsics), *maps)
        gain, dark_gain, protection = self._exposure(lowres, background[sample], depth[sample], outside, nearby)

        region = (slice(y0, y1), slice(x0, x1))
        if foreground_gbuffer is None:
            normal, material = normals[region], params[region]
            base = self._foreground_base(overlay.srgb_to_linear(rgb[region]), info['colour'], alpha, protection)
        else:
            normal, material, base = foreground_gbuffer
        lit = self._shade(normal, material, base, _camera_vectors(rows[y0:y1], cols[x0:x1], intrinsics), *maps)
        lit = self._apply_exposure(lit, gain, dark_gain)
        foreground = lit / (1 + lit)
        blended = overlay.to_linear(backdrop[region]).lerp(foreground, alpha[..., None])
        out[region] = torch.where((alpha > 0)[..., None], overlay.to_u8(blended), out[region])
        return out, gain
