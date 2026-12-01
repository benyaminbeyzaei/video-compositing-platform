# Camera stage, moge2 method: sky_and_depth.py with Microsoft's MoGe-2 in DepthPro's place (one model gives metric depth
# and the field of view; the ground plane fit to its depth gives tilt and height). MoGe-2 is not installed on this laptop;
# it runs on the cluster (prep/README.md, Cluster methods; first run in plan 034).
# inputs: {"plate": <folder with plate.png>}   params: {"model": the Hugging Face repo, "cache": <default out/cache>}
#   -> out/camera.json (docs/CONTRACTS.md)
from camera import sky_and_depth
from models import MOGE2, moge2_cached

VERSION = 3  # 2: sky_and_depth keeps the own estimate (plan 036); 3: sky_and_depth without the sky edge
PARAMS = {"model": MOGE2}


def run(inputs, out, params):
    repo = params.get("model", MOGE2)
    sky_and_depth.run(inputs, out, params, lambda plate, cache: moge2_cached(plate, cache, repo), "moge2")
