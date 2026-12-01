# Camera stage, depthpro2 method: sky_and_depth.py with Apple's Depth Pro 2 in DepthPro's place (its metric depth for the
# ground plane fit and the line, its own focal length). Depth Pro 2 is not installed on this laptop; it runs on the cluster
# (prep/README.md, Cluster methods; first run in plan 034).
# inputs: {"plate": <folder with plate.png>}   params: {"size": Depth Pro 2's size, "cache": <default out/cache>}
#   -> out/camera.json (docs/CONTRACTS.md)
from camera import sky_and_depth
from models import DEPTHPRO2, depthpro2_cached

VERSION = 3  # 2: sky_and_depth keeps the own estimate (plan 036); 3: sky_and_depth without the sky edge
PARAMS = {"size": DEPTHPRO2}


def run(inputs, out, params):
    size = params.get("size", DEPTHPRO2)
    sky_and_depth.run(inputs, out, params, lambda plate, cache: depthpro2_cached(plate, cache, size), "depthpro2")
