# Normals stage, model method: Depth Anything V2 (relative depth) on the colour pictures gives the shape; its unknown
# scale is set so the height varies as much as the inflate method's, then normals from the slope and (params "smooth",
# default true) a mean over neighbouring frames.
from functools import cache

import numpy as np
from PIL import Image

from models import THREADS, device
from normals import INSIDE, flicker, inflated_height, normals_from_height, read_frames, smooth_in_time, write

VERSION = 1
PARAMS = {"smooth": True}  # the settings a config may give, with their defaults (prep/run.py)
DAV2_SMALL = "depth-anything/Depth-Anything-V2-Small-hf"  # relative depth, Apache 2.0


@cache  # once per process: the live method normals_model opens again on every connection
def depth_model():
    """Depth Anything V2 Small from transformers (plain weights, no remote code): relative inverse depth, larger nearer."""
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    torch.set_num_threads(THREADS)
    proc = AutoImageProcessor.from_pretrained(DAV2_SMALL)
    model = AutoModelForDepthEstimation.from_pretrained(DAV2_SMALL).eval().to(device())

    def depth(rgb):
        with torch.no_grad():
            out = model(**proc(images=Image.fromarray(rgb), return_tensors="pt").to(device()))
        return proc.post_process_depth_estimation(out, target_sizes=[rgb.shape[:2]])[0]["predicted_depth"].cpu().numpy()

    return depth


def from_depth(disparity, alpha):
    """Normals from relative inverse depth: over the object it is taken as height towards the camera, scaled so its
    spread inside the mask equals the inflated surface's (the model does not know how deep the object is)."""
    mask = alpha > INSIDE
    height = disparity * inflated_height(mask)[mask].std() / disparity[mask].std()
    return normals_from_height(height, mask, sigma=2)


def on_grey(frame):
    """What the model sees: the RGBA frame's colour over a plain mid-grey, as cut out of the video."""
    return (frame[..., :3] * (frame[..., 3:] / 255) + 128 * (1 - frame[..., 3:] / 255)).astype(np.uint8)


def run(inputs, out, params):
    frames = read_frames(inputs["matte"])
    alphas = [f[..., 3] for f in frames]
    depth = depth_model()
    normals = [from_depth(depth(on_grey(f)), al) for f, al in zip(frames, alphas)]
    print(f"flicker (mean angle between neighbouring frames, interior): {flicker(normals, alphas):.2f} deg raw", end="")
    if params.get("smooth", True):
        normals = smooth_in_time(normals, alphas)
        print(f", {flicker(normals, alphas):.2f} deg smoothed", end="")
    print()
    write(inputs, out, "model", normals, alphas)
