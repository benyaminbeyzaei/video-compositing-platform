"""Modular 720p compositor heads with one shared 8+8+1 JEPA history."""

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from threading import RLock

import numpy as np
import torch

from . import camhead, dino_features, geometry_head, jepa_history, lighting_head
from . import mounted_gbuffer_bc, occhead, occlusion, semantic_targets, semantic_train, sun_head
from .encoder_replay import EncoderReplay


SINGLE_FRAME_PLACEMENT = "shared/checkpoints/separate_compositor_720p_1x1_icf_e15.pt"
SINGLE_FRAME_VISIBILITY = "occlusion/checkpoints/single_frame_visibility_calibration_720p.pt"
SINGLE_FRAME_GEOMETRY = "shared/checkpoints/shared_geometry_bc_1x1_720p.pt"
DINOV3_B_GEOMETRY = "shared/checkpoints/shared_geometry_bc_dinov3_b_feature_only_720p.pt"
DINO_ASSETS = "shared/runs/dino_geometry_bc_20261126/assets"
DINO_V3_ASSETS = "shared/runs/dinov3_20261127/assets"


def _prepare_frozen_encoder(model, device):
    # These live encoders always run under FP16 autocast on CUDA. Linear uses
    # the same rounded weights on every frame, so store them once at startup.
    # The patch embedding's weight dtype also selects DINOv3's RoPE precision.
    if device.type == "cuda":
        for module in model.modules():
            if isinstance(module, torch.nn.Linear):
                module.half()


@dataclass
class HeadFrame:
    bundle: jepa_history.Bundle | dino_features.ImageFeatures
    image: np.ndarray
    device: torch.device
    fov: float | None
    foreground: np.ndarray | None = None
    semantic_map: np.ndarray | torch.Tensor | None = None

    @cached_property
    def pooled(self):
        return self.bundle.one_grid()

    @cached_property
    def concatenated(self):
        return self.bundle.concatenated()

    @cached_property
    def rgb(self):
        return torch.from_numpy(self.image.copy()).to(self.device).permute(2, 0, 1)[None].float().div_(255)

    def features(self, model):
        return self.concatenated if model.project.in_features == 2304 else self.pooled

    def autocast(self):
        return torch.autocast(self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda")


def camera_output(model, frame, outputs):
    features = frame.concatenated if model.proj.in_features == 2304 else frame.pooled
    tokens = camhead.pool_tokens(features, 24, 42, grid=model.grid)
    return {"camera_parameters": model(tokens)}


def segmentation_output(model, frame, outputs):
    with frame.autocast():
        logits = model(frame.features(model), frame.rgb)
    return {"segmentation": logits[:, 1:].argmax(dim=1) + 1}


def geometry_output(model, frame, outputs):
    inputs = {}
    if model.semantic_embedding is not None:
        labels = frame.semantic_map if frame.semantic_map is not None else outputs.get("segmentation")
        if labels is None:
            raise ValueError("Semantic geometry requires the segmentation head or an explicit semantic map")
        inputs["segmentation"] = torch.as_tensor(labels, device=frame.device).reshape(1, *jepa_history.HW)
    with frame.autocast():
        result = model(frame.features(model), frame.rgb, **inputs)
    return {name: result[name] for name in ("depth", "normals")}


def material_output(model, frame, outputs):
    with frame.autocast():
        return {"materials": model(frame.features(model), frame.rgb)}


def sun_output(model, frame, outputs):
    return {"sun_direction": model(frame.pooled)}


def hdr_output(model, frame, outputs):
    fov = frame.fov
    if fov is None:
        camera = outputs.get("camera_parameters")
        fov = (
            90.0
            if camera is None
            else float(
                torch.rad2deg(2 * torch.atan((frame.image.shape[1] / (2 * frame.image.shape[0])) / camera[0, 2].exp()))
            )
        )
    return {"hdr": lighting_head.estimate_from_anchor(model, frame.bundle.anchor, frame.image, fov)}


class Occlusion:
    def __init__(self, model, calibration=None):
        self.model = model
        self.calibration = calibration

    def __call__(self, frame, outputs):
        features = frame.concatenated if self.model.proj.in_features == 2304 else frame.pooled
        return {"occlusion_context": self.model.context(features)}

    def placed(self, outputs, image, alpha, region, box, foot):
        scene = outputs.get("occlusion_context")
        if scene is None or box is None or foot is None:
            return torch.ones_like(alpha)
        logits, visibility = occlusion.placed_visibility(
            self.model, scene, image, alpha, region, box, foot, calibration=self.calibration
        )
        outputs.update(occlusion_logits=logits, occlusion_visibility=visibility, occlusion_region=region)
        return visibility


_BUILTINS = {
    "camera": ("camera/checkpoints/camera.pt", camhead.load, camera_output),
    "segmentation": (
        "segmentation/checkpoints/moving_8_plus_8_plus_1_720p.pt",
        semantic_train.load,
        segmentation_output,
    ),
    "geometry": ("depth_normals/checkpoints/union_8_plus_8_plus_1_720p.pt", geometry_head.load, geometry_output),
    "materials": ("gbuffer_bc/checkpoints/rgb_jepa_720p.pt", mounted_gbuffer_bc.load, material_output),
    "sun": ("sun_direction/checkpoints/sun_head.pt", sun_head.load, sun_output),
    "hdr": ("lighting/checkpoints/lighting.pt", lighting_head.load, hdr_output),
    "occlusion": ("occlusion/checkpoints/expanded_occlusion.pt", occhead.load, None),
}
HEAD_NAMES = tuple(_BUILTINS)


class HeadOutputs(dict):
    """A frame's outputs and its optional placement-stage head."""

    def __init__(self, placement=None):
        super().__init__()
        self.placement = placement


class Heads:
    """Enable built-ins or register a callable taking (HeadFrame, earlier outputs).

    A head returns a dictionary of named outputs. A head registered as ``occlusion``
    can also implement ``placed`` for rendering. Changes take effect on the next frame.
    """

    def __init__(self, root, device="cuda", *, enabled=None, geometry_checkpoint=None, segmentation_checkpoint=None):
        self.root = Path(root)
        self.device = torch.device(device)
        self.checkpoints = {"geometry": geometry_checkpoint, "segmentation": segmentation_checkpoint}
        self.adapters = {}
        self.lock = RLock()
        selected = HEAD_NAMES if enabled is None else tuple(enabled)
        unknown = set(selected).difference(HEAD_NAMES)
        if unknown:
            raise ValueError("Unknown compositor heads: " + ", ".join(sorted(unknown)))
        for name in dict.fromkeys(selected):
            self.enable(name)

    @property
    def names(self):
        return tuple(name for name, _ in self.snapshot())

    def snapshot(self):
        with self.lock:
            builtins = tuple((name, self.adapters[name]) for name in HEAD_NAMES if name in self.adapters)
            custom = tuple((name, adapter) for name, adapter in self.adapters.items() if name not in _BUILTINS)
            return builtins + custom

    def add(self, name, predictor):
        """Register or replace a head without reloading any other checkpoint."""
        if not name or not callable(predictor):
            raise ValueError("Expected a head name and a callable predictor")
        with self.lock:
            self.adapters[name] = predictor

    def remove(self, name):
        with self.lock:
            self.adapters.pop(name, None)

    def enable(self, name):
        """Load one built-in checkpoint if its head is not already enabled."""
        with self.lock:
            if name in self.adapters:
                return
            if name not in _BUILTINS:
                raise ValueError(f"Unknown compositor head {name!r}")
            path, load, predict = _BUILTINS[name]
            override = self.checkpoints.get(name)
            checkpoint = Path(override) if override is not None else self.root / path
            if name == "segmentation" and override is None and not checkpoint.is_file():
                checkpoint = checkpoint.with_name("moving_16x1_720p.pt")
            model = load(checkpoint, self.device)
            if isinstance(model, tuple):
                model = model[0]
            self.adapters[name] = (
                Occlusion(model) if name == "occlusion" else lambda frame, outputs: predict(model, frame, outputs)
            )

    @torch.inference_mode()
    def predict(
        self,
        bundle,
        image,
        fov=None,
        *,
        semantic_map=None,
        object_window=None,
        foreground_alpha=None,
        foreground=None,
        selection=None,
    ):
        if bundle.blocks.shape[0] != 1 or image.shape != (*jepa_history.HW, 3) or image.dtype != np.uint8:
            raise ValueError("Expected one feature bundle and its native 720p RGB frame")
        if foreground_alpha is not None and object_window is not None:
            raise ValueError("Supply foreground alpha or a prepared object window")
        frame = HeadFrame(bundle, image, self.device, fov, foreground, semantic_map)
        selection = self.snapshot() if selection is None else selection
        adapter = dict(selection).get("occlusion")
        outputs = HeadOutputs(getattr(adapter, "placed", None))
        for name, head in selection:
            result = head(frame, outputs)
            conflict = outputs.keys() & result.keys()
            if conflict:
                raise ValueError(f"Head {name!r} repeats output names {sorted(conflict)}")
            outputs.update(result)
        if isinstance(adapter, Occlusion) and object_window is not None:
            outputs["occlusion_logits"] = adapter.model(outputs["occlusion_context"], *object_window)
        if foreground_alpha is not None and outputs.placement is not None:
            alpha = np.asarray(foreground_alpha)
            if alpha.shape != jepa_history.HW or not np.isfinite(alpha).all() or alpha.min() < 0 or alpha.max() > 1:
                raise ValueError("Expected a placed 720p foreground alpha map in [0, 1]")
            placement = occhead.placement(alpha > 0.5)
            if placement is not None:
                h, w = alpha.shape
                outputs.placement(
                    outputs,
                    torch.from_numpy(image.copy()).to(self.device),
                    torch.as_tensor(alpha, device=self.device, dtype=torch.float32),
                    (0, h, 0, w),
                    *placement,
                )
        return outputs

    @property
    def has_placement_head(self):
        with self.lock:
            return callable(getattr(self.adapters.get("occlusion"), "placed", None))


class Pipeline:
    """Encode one background history and dispatch it to the currently enabled heads."""

    def __init__(
        self,
        root,
        *,
        device="cuda",
        enabled=None,
        geometry_checkpoint=None,
        segmentation_checkpoint=None,
        history_mode="8+8+1",
    ):
        self.device = torch.device(device)
        if history_mode not in jepa_history.MODE_OFFSETS:
            raise ValueError(f"Unknown JEPA history mode {history_mode!r}")
        self.history_mode = history_mode
        self.history_frames = jepa_history.history_span(history_mode)
        self.heads = Heads(
            root,
            self.device,
            enabled=enabled,
            geometry_checkpoint=geometry_checkpoint,
            segmentation_checkpoint=segmentation_checkpoint,
        )
        self.history = None
        self.composite_encoder = None
        self.composite_forward = None

    @classmethod
    def single_frame_relight(
        cls,
        root,
        device="cuda",
        *,
        dino_size=None,
        dino_generation=2,
        clean_dino_checkpoint=None,
        geometry_checkpoint=None,
    ):
        """Use one clean frame for placement/HDR and one rough composite for geometry."""
        from . import dino_clean_heads, gbuffer_abc, joint_compositor_matched

        root = Path(root)
        if clean_dino_checkpoint is not None and dino_size != "b":
            raise ValueError("The clean DINO checkpoint requires DINO-B")
        if dino_generation not in (2, 3):
            raise ValueError(f"Unknown DINO generation {dino_generation}")
        pipeline = cls(root, device=device, enabled=(), history_mode="1x1")
        if dino_size is None:
            checkpoint, width = root / SINGLE_FRAME_GEOMETRY, 2304
        else:
            if dino_size not in dino_features.WIDTHS:
                raise ValueError(f"Unknown DINO size {dino_size!r}")
            if dino_generation == 3 and dino_size == "b":
                checkpoint = root / DINOV3_B_GEOMETRY
            else:
                checkpoint = root / f"shared/checkpoints/shared_geometry_bc_dinov{dino_generation}_{dino_size}_720p.pt"
            width = dino_features.WIDTHS[dino_size]
        if geometry_checkpoint is not None:
            checkpoint = Path(geometry_checkpoint)
        geometry, _ = gbuffer_abc.load(checkpoint, device)
        if not geometry.config.get("with_depth") or geometry.project.in_features != width:
            raise ValueError("Single-frame relighting needs a shared geometry checkpoint for the selected backbone")
        if dino_size is not None and dino_generation == 3:
            model = dino_features.v3_path(root / DINO_V3_ASSETS, dino_size)
            pipeline.composite_encoder = dino_features.DinoV3Encoder(
                model, model / "model.safetensors", dino_size, device
            )
            _prepare_frozen_encoder(pipeline.composite_encoder.model, pipeline.device)
            if pipeline.device.type == "cuda" and dino_size == "b":
                dino = pipeline.composite_encoder
                pipeline.composite_forward = EncoderReplay(dino.model, dino.forward, (1, 3, *dino.input_hw))
        elif dino_size is not None:
            assets = root / DINO_ASSETS
            weights = dino_features.weights_path(assets / "weights", dino_size)
            pipeline.composite_encoder = dino_features.DinoEncoder(assets / "dinov2", weights, dino_size, device)

        if clean_dino_checkpoint is None:
            placement, _ = joint_compositor_matched.load_independent(root / SINGLE_FRAME_PLACEMENT, "cpu")
            pipeline.heads.enable("hdr")
        else:
            clean = dino_clean_heads.load(clean_dino_checkpoint, device, generation=dino_generation)
            placement = clean.placement
            lighting = clean.lighting
            pipeline.heads.add("hdr", lambda frame, outputs: hdr_output(lighting, frame, outputs))
            pipeline.history = dino_features.ImageHistory(pipeline.composite_encoder, pipeline.composite_forward)
        camera = placement.camera.to(device)
        pipeline.heads.add("camera", lambda frame, outputs: camera_output(camera, frame, outputs))
        calibration = None
        # Earlier head bundles and the clean-DINO placement model have their own
        # learned probability distributions. This calibration was fit to 1x1 JEPA.
        if clean_dino_checkpoint is None and (root / SINGLE_FRAME_VISIBILITY).is_file():
            from .visibility_refinement import VisibilityRefiner

            calibration = VisibilityRefiner()
            calibration.load_state_dict(
                torch.load(root / SINGLE_FRAME_VISIBILITY, map_location="cpu", weights_only=True)
            )
            calibration = calibration.to(device).eval()
        pipeline.heads.add("occlusion", Occlusion(placement.occlusion.to(device), calibration))
        pipeline.heads.add("geometry_materials", geometry.predict_frame)
        return pipeline

    def _history(self):
        if self.history is None:
            encoder, grid = semantic_targets.load_encoder(device=str(self.device))
            if self.history_mode == "1x1":
                _prepare_frozen_encoder(encoder, self.device)
                if self.device.type == "cuda":
                    shape = (1, 3, 1, *jepa_history.FEATURES.INPUT)
                    encoder = EncoderReplay(encoder, encoder, shape)
            self.history = self._make_history(encoder, grid)
        return self.history

    def _make_history(self, encoder, grid):
        if self.history_mode == "8+8+1":
            return jepa_history.SlidingHistory(encoder, grid)
        return jepa_history.SampledHistory(encoder, grid, self.history_mode)

    def new_history(self):
        """Encode the rough-composite stream with its own features and history."""
        if self.composite_encoder is not None:
            return dino_features.ImageHistory(self.composite_encoder, self.composite_forward)
        history = self._history()
        return self._make_history(history.encoder, history.grid)

    def prepare(self):
        """Start a new source with an empty history and the existing encoder."""
        if self.history is not None:
            self.history.reset()
        if self.heads.names:
            self._history()

    def predict_window(self, anchor, images, fov=None, *, foreground=None, selection=None):
        selection = self.heads.snapshot() if selection is None else selection
        if not selection:
            return HeadOutputs()
        if len(images) < self.history_frames:
            return None
        bundle = self._history().encode_window(anchor, images)
        return self.heads.predict(bundle, images[-1], fov, foreground=foreground, selection=selection)

    def push(self, image, fov=None, *, foreground_alpha=None, semantic_map=None, foreground=None):
        selection = self.heads.snapshot()
        if not selection:
            if self.history is not None:
                self.history.reset()
            return HeadOutputs()
        bundle = self._history().push(image)
        if bundle is None:
            return None
        return self.heads.predict(
            bundle,
            image,
            fov,
            foreground_alpha=foreground_alpha,
            semantic_map=semantic_map,
            foreground=foreground,
            selection=selection,
        )
