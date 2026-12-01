"""A shared native-720p predictor for geometry and appearance buffers."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from . import geometry_head, joint_compositor_matched, occhead
from .raster import NATIVE_HW


DEFAULT_FEATURE_WIDTHS = (128, 96, 64, 48)
FEATURE_VARIANTS = {
    "smaller": dict(feature_widths=(96, 64, 48, 32), refine_width=8),
    "deeper": dict(context_depth=3),
    "larger": dict(feature_widths=(192, 144, 96, 72), refine_width=16),
    "even_larger": dict(feature_widths=(256, 192, 128, 96), refine_width=24),
    "larger_deeper": dict(feature_widths=(192, 144, 96, 72), refine_width=16, context_depth=3),
    "wider_deeper": dict(feature_widths=(320, 240, 160, 120), refine_width=32, context_depth=5),
    "wide_20m": dict(feature_widths=(576, 416, 280, 208), refine_width=48, context_depth=5),
    "loop": dict(context_loops=3),
}


class ABCHead(geometry_head.GeometryHead):
    """Native 720p dense readout with an optional RGB pyramid."""

    def __init__(
        self,
        refine_width=12,
        with_depth=False,
        token_dim=2304,
        feature_only=False,
        feature_widths=DEFAULT_FEATURE_WIDTHS,
        context_depth=1,
        context_loops=1,
    ):
        feature_widths = tuple(feature_widths)
        if (feature_widths != DEFAULT_FEATURE_WIDTHS or context_depth != 1) and not feature_only:
            raise ValueError("Custom widths and context depth require the feature-only decoder")
        context, eighth, quarter, half = feature_widths
        if context_depth < 1 or any(width < 8 or width % 8 for width in feature_widths):
            raise ValueError("Positive context depth and channel widths divisible by eight are required")
        if context_loops < 1 or (context_loops > 1 and (not feature_only or context_depth != 1)):
            raise ValueError("Context loops require one shared block in the feature-only decoder")
        super().__init__(
            dim_in=token_dim,
            dim=context,
            widths=(24, half, quarter, eighth),
            depth=context_depth,
            convs_per_stage=1,
            output_hw=NATIVE_HW,
        )
        widths = self.config["widths"]
        del self.up0, self.depth_out, self.normal_out
        self.feature_only = feature_only
        self.loop_gates = nn.Parameter(torch.zeros(context_loops - 1)) if context_loops > 1 else None
        if feature_only:
            del self.stem, self.down1, self.down2, self.down3, self.down4, self.mean, self.std
            self.fuse = nn.Sequential(occhead._conv(self.dim, self.dim))
            self.up3 = nn.Sequential(occhead._conv(self.dim, widths[3]))
            self.up2 = nn.Sequential(occhead._conv(widths[3], widths[2]))
            self.up1 = nn.Sequential(occhead._conv(widths[2], widths[1]))
        self.to_subpixels = nn.Conv2d(widths[1], 4 * refine_width, 1)
        self.refine = nn.Sequential(
            nn.Conv2d(refine_width + (0 if feature_only else 3), refine_width, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(refine_width, 9, 1),
        )
        self.config = dict(refine_width=refine_width)
        if feature_only:
            self.config["feature_only"] = True
        if feature_widths != DEFAULT_FEATURE_WIDTHS:
            self.config["feature_widths"] = list(feature_widths)
        if context_depth != 1:
            self.config["context_depth"] = context_depth
        if context_loops > 1:
            self.config["context_loops"] = context_loops
        if token_dim != 2304:
            self.config["token_dim"] = token_dim
        with torch.no_grad():
            self.refine[-1].bias[:3].copy_(torch.tensor([0.0, -1.0, 0.0]))
        if with_depth:
            self.depth_out = nn.Conv2d(refine_width, 1, 1)
            initial_depth = (15.0 - 0.05) / 99.95
            with torch.no_grad():
                self.depth_out.weight.zero_()
                self.depth_out.bias.copy_(torch.tensor([initial_depth]).logit())
            self.config["with_depth"] = True

    def mix_context(self, projected):
        state = super().mix_context(projected)
        if self.loop_gates is not None:
            for gate in self.loop_gates:
                updated = self.context(state)
                state = state + gate.to(state.dtype) * (updated - state)
        return state

    def forward(self, tokens, rgb=None):
        context = self.scene_features(tokens)
        if self.feature_only:
            if rgb is not None:
                raise ValueError("Feature-only geometry accepts patch features alone")
            half = context
            for stride, block in ((16, self.fuse), (8, self.up3), (4, self.up2), (2, self.up1)):
                size = tuple(n // stride for n in NATIVE_HW)
                half = block(F.interpolate(half, size=size, mode="bilinear", align_corners=False))
        else:
            if rgb is None or rgb.shape[-2:] != NATIVE_HW:
                raise ValueError("G-buffer ABC requires 1280×720 RGB")
            half, _ = self.decode_half_features(context, rgb, resize_context=True)
        features = F.pixel_shuffle(self.to_subpixels(half), 2)
        if rgb is not None:
            features = torch.cat((features, rgb.to(features.dtype)), dim=1)
        features = self.refine[1](self.refine[0](features))
        outputs = self.refine[2](features).float()
        prediction = {"normals": F.normalize(outputs[:, :3], dim=1, eps=1e-6), "materials": outputs[:, 3:].sigmoid()}
        if hasattr(self, "depth_out"):
            prediction["depth"] = 0.05 + 99.95 * self.depth_out(features).float().sigmoid()
        return prediction

    def predict_frame(self, frame, outputs):
        """The callable to register with the modular compositor."""
        with frame.autocast():
            return self(frame.concatenated, None if self.feature_only else frame.rgb)


def initialize(source_path, refine_width=12):
    teacher, _ = joint_compositor_matched.load_independent(source_path, "cpu")
    model = ABCHead(refine_width)
    fresh = {"to_subpixels", "refine"}
    old = teacher.materials.state_dict()
    weights = model.state_dict()
    for key in weights:
        if key.split(".")[0] not in fresh:
            weights[key] = old[key]
    model.load_state_dict(weights)
    with torch.no_grad():
        model.refine[-1].bias[3:6].copy_(teacher.materials.material.bias)
        model.refine[-1].bias[6:9].copy_(teacher.materials.base_colour.bias)
    return model


def initialize_with_depth(abc_path):
    abc, _ = load(abc_path, "cpu")
    model = ABCHead(abc.config["refine_width"], with_depth=True)
    missing, unexpected = model.load_state_dict(abc.state_dict(), strict=False)
    if set(missing) != {"depth_out.weight", "depth_out.bias"} or unexpected:
        raise ValueError("Expected an A/B/C checkpoint for the shared depth model")
    return model


def initialize_for_features(geometry_path, token_dim):
    original, _ = load(geometry_path, "cpu")
    if not original.config.get("with_depth"):
        raise ValueError("Expected a trained shared geometry and materials checkpoint")
    model = ABCHead(original.config["refine_width"], with_depth=True, token_dim=token_dim)
    remainder = {k: v for k, v in original.state_dict().items() if not k.startswith(("norm.", "project."))}
    missing, unexpected = model.load_state_dict(remainder, strict=False)
    if set(missing) != {"norm.weight", "norm.bias", "project.weight", "project.bias"} or unexpected:
        raise ValueError("Expected only the backbone input adapter to be newly initialized")
    return model


def remove_rgb(geometry_path, variant=None):
    original, _ = load(geometry_path, "cpu")
    config = {**original.config, "feature_only": True}
    if variant is not None:
        config.update(FEATURE_VARIANTS[variant])
    model = ABCHead(**config)
    old = original.state_dict()
    weights = model.state_dict()
    decoder_inputs = {
        "up3.0.0.weight": original.dim,
        "up2.0.0.weight": original.up3[0][0].out_channels,
        "up1.0.0.weight": original.up2[0][0].out_channels,
        "refine.0.weight": original.config["refine_width"],
    }
    for key, value in weights.items():
        if key not in old:
            continue
        previous = old[key]
        if key == "fuse.0.0.weight":
            previous = previous[:, original.dim :]
        elif key in decoder_inputs:
            previous = previous[:, : decoder_inputs[key]]
        if previous.shape == value.shape:
            weights[key] = previous
        elif key != "position":
            if key.endswith(("in_proj_weight", "in_proj_bias")):
                # Keep the query, key and value projections aligned as width changes.
                previous = previous.unflatten(0, (3, -1))
                value = value.unflatten(0, (3, -1))
            shared = tuple(slice(0, min(a, b)) for a, b in zip(previous.shape, value.shape, strict=True))
            value[shared] = previous[shared]
    model.load_state_dict(weights)
    with torch.no_grad():
        # The added pre-norm residual blocks start at identity.
        for block in model.context.layers[len(original.context.layers) :]:
            for projection in (block.self_attn.out_proj, block.linear2):
                projection.weight.zero_()
                projection.bias.zero_()
    return model


def load(path: Path, device="cuda"):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = ABCHead(**saved["config"])
    model.load_state_dict(saved["state"])
    return model.to(device).eval(), saved["extra"]
