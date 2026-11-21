# Rows stage, depthpro2 method: depth_models.py with Apple's Depth Pro 2 in DepthPro's place. Untested: Depth Pro 2 runs
# on the cluster only (prep/README.md, Cluster methods).
# inputs: {"plate": <folder with plate.png>}   params: {"size": Depth Pro 2's size, "cache": <default out/cache>}
#   -> out/depth/rows.png, out/depth/rows.json (docs/CONTRACTS.md)
from models import DEPTHPRO2, depthpro2_cached
from rows import depth_models

VERSION = 1
PARAMS = {"size": DEPTHPRO2}


def run(inputs, out, params):
    size = params.get("size", DEPTHPRO2)
    depth_models.run(inputs, out, params, lambda rgb, cache: depthpro2_cached(rgb, cache, size))
