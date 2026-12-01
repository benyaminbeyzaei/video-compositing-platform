"""One 720p compositor model for camera, geometry, materials, and occlusion."""

from pathlib import Path

import torch
from torch import nn

from . import geometry_head, occhead, occlusion


class JointHead(nn.Module):
    """One spatial trunk. Geometry and materials also share the dense RGB decoder."""

    def __init__(self, geometry_config, crop_config):
        super().__init__()
        self.geometry = geometry_head.GeometryHead(**geometry_config)
        self.crop = occhead.OccHead(**{**crop_config, "precomputed_context": True})
        self.config = dict(geometry_config=geometry_config, crop_config=self.crop.config)
        dim = self.geometry.dim
        self.camera = nn.Sequential(
            nn.Conv2d(dim, 16, 1),
            nn.AdaptiveAvgPool2d((6, 7)),
            nn.Flatten(),
            nn.LayerNorm(16 * 6 * 7),
            nn.Linear(16 * 6 * 7, 128),
            nn.GELU(),
            nn.Linear(128, 4),
        )
        self.materials = nn.Conv2d(geometry_config["widths"][0], 6, 1)
        self.occlusion_scene = nn.Conv2d(dim, self.crop.dim, 1)
        if dim == self.crop.dim:
            nn.init.dirac_(self.occlusion_scene.weight)
            nn.init.zeros_(self.occlusion_scene.bias)
        self.register_buffer("camera_mean", torch.zeros(4))
        self.register_buffer("camera_std", torch.ones(4))

    def background(self, tokens, rgb):
        scene = self.geometry.scene_features(tokens)
        pixels = self.geometry.decode_features(scene, rgb, resize_context=True)
        outputs = self.geometry.geometry_outputs(pixels)
        outputs["materials"] = self.materials(pixels).float().sigmoid()
        outputs["camera_parameters"] = self.camera(scene).float() * self.camera_std + self.camera_mean
        outputs["occlusion_context"] = self.occlusion_scene(scene)
        return outputs

    def forward(self, tokens, rgb, crop):
        output = self.background(tokens, rgb)
        output["occlusion_logits"] = self.crop(output["occlusion_context"], *crop)
        return output


def warm_start(geometry_path, occlusion_path):
    geometry, _ = geometry_head.load(geometry_path)
    crop, _ = occhead.load(occlusion_path)
    model = JointHead(geometry.config, crop.config)
    model.geometry.load_state_dict(geometry.state_dict())
    crop_weights = crop.state_dict()
    model.crop.load_state_dict({key: crop_weights[key] for key in model.crop.state_dict()})
    return model


def save(model, path, extra):
    path = Path(path)
    temp = path.with_suffix(".tmp")
    torch.save(dict(config=model.config, state=model.state_dict(), extra=extra), temp)
    temp.replace(path)


def load(path, device="cuda"):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = JointHead(**payload["config"])
    model.load_state_dict(payload["state"])
    return model.to(device).eval(), payload["extra"]


class StreamHead:
    """Register under 'occlusion' to replace the four standalone streaming heads."""

    def __init__(self, model):
        self.model = model

    def __call__(self, frame, outputs):
        with frame.autocast():
            return self.model.background(frame.concatenated, frame.rgb)

    def placed(self, outputs, image, alpha, region, box, foot):
        if box is None or foot is None:
            return torch.ones_like(alpha)
        logits, visibility = occlusion.placed_visibility(
            self.model.crop, outputs["occlusion_context"], image, alpha, region, box, foot
        )
        outputs.update(occlusion_logits=logits, occlusion_visibility=visibility, occlusion_region=region)
        return visibility
