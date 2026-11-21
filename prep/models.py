# The depth models shared by several stages (camera, rows, shadow, gbuffer, depth) and the cache of their outputs:
# <cache>/<model>-<hash of the plate>.npz, so every stage that needs a model on the same plate runs it once.
import hashlib, os

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_HOME", os.path.join(ROOT, "data", "weights", "hf"))  # model weights stay in data/
THREADS = 6       # CPU threads per model run: the machine is shared with renders and other jobs
DEPTHPRO = "apple/DepthPro-hf"
DAV2 = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf"
DAV2_LARGE = "depth-anything/Depth-Anything-V2-Large-hf"  # relative inverse depth, CC-BY-NC-4.0 (prep/README.md)


def depthpro(plate):
    """Metric depth (camera z, metres) and focal length in pixels from Apple's DepthPro."""
    import torch
    from transformers import AutoImageProcessor, DepthProForDepthEstimation
    proc = AutoImageProcessor.from_pretrained(DEPTHPRO)
    model = DepthProForDepthEstimation.from_pretrained(DEPTHPRO).eval()
    with torch.no_grad():
        outputs = model(**proc(images=Image.fromarray(plate), return_tensors="pt"))
    r = proc.post_process_depth_estimation(outputs, target_sizes=[plate.shape[:2]])[0]
    return r["predicted_depth"].numpy().astype(np.float64), float(r["focal_length"])


def dav2(plate, repo=DAV2):
    """Metric depth from Depth Anything V2 (outdoor); no focal length. Another repo: that model's output."""
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    proc = AutoImageProcessor.from_pretrained(repo)
    model = AutoModelForDepthEstimation.from_pretrained(repo).eval()
    with torch.no_grad():
        outputs = model(**proc(images=Image.fromarray(plate), return_tensors="pt"))
    r = proc.post_process_depth_estimation(outputs, target_sizes=[plate.shape[:2]])[0]
    return r["predicted_depth"].numpy().astype(np.float64)


def cached(path, run):
    """The model's outputs from path if saved there, else run() and save them (float32 arrays, as the models give)."""
    if os.path.exists(path):
        z = np.load(path)
        return [z[k].astype(np.float64) for k in sorted(z.files)]
    out = run()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, *[np.asarray(x, np.float32) for x in out])
    return [np.asarray(x, np.float64) for x in out]


def plate_key(plate):
    return hashlib.sha1(plate.tobytes()).hexdigest()[:8]


def depthpro_cached(plate, cache):
    """DepthPro on the plate: [depth, focal length], kept in the folder cache under a hash of the plate."""
    return cached(f"{cache}/depthpro-{plate_key(plate)}.npz", lambda: depthpro(plate))


def dav2_cached(plate, cache, repo=DAV2):
    """Depth Anything V2 on the plate, kept in the folder cache under a hash of the plate."""
    name = "dav2" if repo == DAV2 else repo.split("/")[-1].lower()
    return cached(f"{cache}/{name}-{plate_key(plate)}.npz", lambda: [dav2(plate, repo)])[0]
