"""Camera, occlusion, and HDR readouts of the clean-frame DINOv2-B patch grid."""

from pathlib import Path

import torch
from torch import nn

from . import camhead, dino_features, lighting_head, occhead


class PlacementHeads(nn.Module):
    def __init__(self, camera_config, occlusion_config):
        super().__init__()
        self.camera = camhead.Head(**camera_config)
        self.occlusion = occhead.OccHead(**occlusion_config)
        self.config = dict(camera_config=self.camera.config, occlusion_config=self.occlusion.config)

    def background(self, tokens):
        pooled = camhead.pool_tokens(tokens, *dino_features.GRID, grid=self.camera.grid)
        return self.camera(pooled), self.occlusion.context(tokens)

    def forward(self, tokens, crop):
        camera, context = self.background(tokens)
        return camera, self.occlusion(context, *crop)


class CleanHeads(nn.Module):
    """One checkpoint for the three readouts driven by a single clean DINO image."""

    def __init__(self, camera_config, occlusion_config, lighting_feature_only=False):
        super().__init__()
        self.placement = PlacementHeads(camera_config, occlusion_config)
        self.lighting = lighting_head.LightingHead(feature_only=lighting_feature_only)
        self.config = dict(self.placement.config)
        if lighting_feature_only:
            self.config["lighting_feature_only"] = True

    def background(self, tokens, image, fov):
        camera, context = self.placement.background(tokens)
        hdr = lighting_head.estimate_from_anchor(self.lighting, tokens[..., :768], image, fov)
        return dict(camera_parameters=camera, occlusion_context=context, hdr=hdr)


def initialize_placement(reference):
    payload = torch.load(reference, map_location="cpu", weights_only=True)
    config = payload["config"]
    width = dino_features.WIDTHS["b"]
    model = PlacementHeads({**config["camera_config"], "dim_in": width}, {**config["crop_config"], "dim_in": width})
    for name, head in (("camera", model.camera), ("occlusion", model.occlusion)):
        prefix = name + "."
        state = {
            k[len(prefix) :]: v
            for k, v in payload["state"].items()
            if k.startswith(prefix) and not k.startswith((prefix + "norm.", prefix + "proj."))
        }
        missing, unexpected = head.load_state_dict(state, strict=False)
        if unexpected or set(missing) != {"norm.weight", "norm.bias", "proj.weight", "proj.bias"}:
            raise ValueError(f"Incompatible {name} reference checkpoint")
    return model


def remove_placement_rgb(reference):
    payload = torch.load(reference, map_location="cpu", weights_only=True)
    config = payload["config"]
    crop_config = config.get("occlusion_config", config.get("crop_config"))
    width = payload["state"]["camera.proj.weight"].shape[1]
    model = PlacementHeads(
        {**config["camera_config"], "dim_in": width}, {**crop_config, "dim_in": width, "feature_only": True}
    )
    state = {name: payload["state"][name] for name in model.state_dict()}
    state["occlusion.stem.0.0.weight"] = state["occlusion.stem.0.0.weight"][:, 3:]
    model.load_state_dict(state)
    return model


def assemble(placement_path, hdr_path, out, *, backbone="DINOv2-B/14 reg4"):
    placement = torch.load(placement_path, map_location="cpu", weights_only=True)
    hdr = torch.load(hdr_path, map_location="cpu", weights_only=True)
    model = CleanHeads(**placement["config"], lighting_feature_only=hdr["protocol"].get("feature_only", False))
    model.placement.load_state_dict(placement["state"])
    model.lighting.load_state_dict(hdr["state"])
    if placement["extra"]["epoch"] != 15 or hdr["protocol"]["epochs"] != 30:
        raise ValueError("Expected the full training schedule for placement and HDR")
    data = dict(
        config=model.config, state=model.state_dict(), placement_epoch=15, hdr_epoch=hdr["epoch"], backbone=backbone
    )
    out = Path(out)
    tmp = out.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(out)
    return data["hdr_epoch"]


def load(path, device="cuda", *, generation=None):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if generation is not None and not data["backbone"].startswith(f"DINOv{generation}"):
        raise ValueError("The clean-head checkpoint uses a different DINO encoder")
    model = CleanHeads(**data["config"])
    model.load_state_dict(data["state"])
    return model.to(device).eval()
