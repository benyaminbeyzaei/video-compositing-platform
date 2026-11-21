# The depth models shared by several stages (camera, rows, shadow, gbuffer, depth) and the cache of their outputs:
# <cache>/<model>-<hash of the plate>.npz, so every stage that needs a model on the same plate runs it once.
# Each model runs on the GPU when there is one (the cluster runtime, prep/README.md), else on the CPU.
import hashlib, os

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_HOME", os.path.join(ROOT, "data", "weights", "hf"))  # model weights stay in data/
THREADS = 6       # CPU threads per model run: the machine is shared with renders and other jobs
DEPTHPRO = "apple/DepthPro-hf"
DAV2 = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf"
DAV2_LARGE = "depth-anything/Depth-Anything-V2-Large-hf"  # relative inverse depth, CC-BY-NC-4.0 (prep/README.md)
DEPTHPRO2 = "depthpro2-l"  # Depth Pro 2's size: -s, -b, -l, -h (prep/README.md, Cluster methods); not installed here
MOGE2 = "Ruicheng/moge-2-vitl"  # MoGe-2 large, metric scale; not installed here
FAR_M = 1e4       # metres: sky comes out infinite or kilometres away; clipped here so plane fits stay finite


def device():
    """"cuda" when torch sees a GPU, else "cpu"."""
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def transformers_depth(plate, repo, model_class):
    """A transformers depth model's post-processed output for the plate, run on device()."""
    import torch
    import transformers
    proc = transformers.AutoImageProcessor.from_pretrained(repo)
    model = getattr(transformers, model_class).from_pretrained(repo).eval().to(device())
    with torch.no_grad():
        outputs = model(**proc(images=Image.fromarray(plate), return_tensors="pt").to(device()))
    return proc.post_process_depth_estimation(outputs, target_sizes=[plate.shape[:2]])[0]


def depthpro(plate):
    """Metric depth (camera z, metres) and focal length in pixels from Apple's DepthPro."""
    r = transformers_depth(plate, DEPTHPRO, "DepthProForDepthEstimation")
    return r["predicted_depth"].cpu().numpy().astype(np.float64), float(r["focal_length"])


def dav2(plate, repo=DAV2):
    """Metric depth from Depth Anything V2 (outdoor); no focal length. Another repo: that model's output."""
    r = transformers_depth(plate, repo, "AutoModelForDepthEstimation")
    return r["predicted_depth"].cpu().numpy().astype(np.float64)


def depthpro2(plate, size=DEPTHPRO2):
    """Metric depth (camera z, metres) and focal length in pixels from Apple's Depth Pro 2 (github.com/apple-aiml-research/
    ml-depth-pro-2, README: create_model_and_transforms, infer with f_px=None so its own field-of-view estimator runs).
    It picks the GPU itself when there is one."""
    import torch
    from depth_pro_2 import create_model_and_transforms
    model, transform = create_model_and_transforms(size)
    with torch.no_grad():
        r = model.infer(transform(plate), f_px=None)
    depth = torch.as_tensor(r["depth"]).float().cpu().numpy()
    return np.clip(depth, 1e-3, FAR_M).astype(np.float64), float(r["focallength_px"])


def moge2(plate, repo=MOGE2):
    """Metric depth (camera z, metres) and focal length in pixels from Microsoft's MoGe-2 (github.com/microsoft/MoGe,
    README: MoGeModel.infer on a (3, H, W) RGB tensor in 0..1). Its intrinsics are normalised: fx is in image widths."""
    import torch
    from moge.model.v2 import MoGeModel
    model = MoGeModel.from_pretrained(repo).to(device()).eval()
    image = torch.tensor(plate / 255, dtype=torch.float32, device=device()).permute(2, 0, 1)
    out = model.infer(image)
    depth = out["depth"].float().cpu().numpy()  # inf where its mask says invalid (sky)
    return np.clip(depth, 1e-3, FAR_M).astype(np.float64), float(out["intrinsics"][0, 0]) * plate.shape[1]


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


def depthpro2_cached(plate, cache, size=DEPTHPRO2):
    """Depth Pro 2 of this size on the plate: [depth, focal length], kept as depthpro_cached does."""
    return cached(f"{cache}/{size}-{plate_key(plate)}.npz", lambda: depthpro2(plate, size))


def moge2_cached(plate, cache, repo=MOGE2):
    """MoGe-2 on the plate: [depth, focal length], kept as depthpro_cached does."""
    return cached(f"{cache}/{repo.split('/')[-1]}-{plate_key(plate)}.npz", lambda: moge2(plate, repo))


def dav2_cached(plate, cache, repo=DAV2):
    """Depth Anything V2 on the plate, kept in the folder cache under a hash of the plate."""
    name = "dav2" if repo == DAV2 else repo.split("/")[-1].lower()
    return cached(f"{cache}/{name}-{plate_key(plate)}.npz", lambda: [dav2(plate, repo)])[0]
