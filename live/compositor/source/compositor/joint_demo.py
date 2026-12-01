"""Live 720p compositor preset using the joint sun/HDR head and DINOv3-B."""

import argparse
from functools import partial
from math import log1p
from pathlib import Path

import torch

from . import camhead, lighting_head, lighting_sun, shared_heads, stream


JOINT_CHECKPOINT = "lighting/checkpoints/jepa_sun_hdr_720p.pt"
CAMERA_CHECKPOINT = "camera/checkpoints/fresh_192x2_720p.pt"


@torch.inference_mode()
def _joint_hdr(model, frame, outputs):
    tokens = camhead.pool_tokens(frame.bundle.anchor, 24, 42, grid=lighting_head.GRID).half()
    environment = model.environment(tokens)[0].clamp_max(log1p(65504)).expm1().cpu().numpy()
    _, _, sun_disk = lighting_sun.predict_sun(model, tokens)[0]
    return {"hdr": environment + sun_disk}


class _JointPipeline(shared_heads.Pipeline):
    def __init__(self, root, *, device, enabled, history_mode):
        super().__init__(root, device=device, enabled=enabled, history_mode=history_mode)
        # The single-frame factory enables hdr after construction. Registering
        # the joint adapter here gives it the same slot without loading two heads.
        model = lighting_sun.load(self.heads.root / JOINT_CHECKPOINT, self.device)
        self.heads.add("hdr", partial(_joint_hdr, model))


def build_pipeline(root=stream.HEAD_ROOT, device="cuda", *, camera_checkpoint=None):
    """Build the one-frame JEPA and DINOv3-B pipeline with joint lighting."""
    checkpoint = Path(root) / CAMERA_CHECKPOINT if camera_checkpoint is None else camera_checkpoint
    camera, _ = camhead.load(checkpoint, device)
    if camera.proj.in_features not in (768, 2304):
        raise ValueError("Expected a camera head for 768-channel or concatenated 2304-channel JEPA features")
    pipeline = _JointPipeline.single_frame_relight(root, device=device, dino_size="b", dino_generation=3)
    pipeline.heads.add("camera", partial(shared_heads.camera_output, camera))
    return pipeline


def run(
    bg,
    obj,
    *,
    obj_alpha=None,
    obj_key=None,
    window="auto",
    seconds=None,
    device=None,
    head_output=None,
    camera_checkpoint=None,
):
    """Run the joint preset through the shared live compositor."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    pipeline = build_pipeline(device=device, camera_checkpoint=camera_checkpoint)
    return stream.run(
        bg,
        obj,
        obj_alpha=obj_alpha,
        obj_key=obj_key,
        window=window,
        seconds=seconds,
        device=device,
        pipeline=pipeline,
        relight=True,
        cast_shadow=True,
        shadow_mode="fast",
        head_output=head_output,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bg", required=True, help="Background file, take, camera or network stream")
    parser.add_argument("--obj", required=True, help="Foreground file, take or network stream")
    matte = parser.add_mutually_exclusive_group()
    matte.add_argument("--obj-alpha", help="Foreground alpha video")
    matte.add_argument("--obj-key", type=stream.colour, help="Foreground backdrop color, e.g. 00FF00")
    parser.add_argument("--window", choices=("auto", "glfw", "tk", "none"), default="auto")
    parser.add_argument("--seconds", type=float, help="Duration after the foreground appears")
    parser.add_argument("--device", help="Torch device (default CUDA when available)")
    parser.add_argument(
        "--camera-checkpoint", help=f"Override the standalone camera head (default: data/heads/{CAMERA_CHECKPOINT})"
    )
    parser.add_argument("--head-output", help="Directory for per-frame composite and head arrays")
    args = parser.parse_args(argv)
    try:
        return run(**vars(args))
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
