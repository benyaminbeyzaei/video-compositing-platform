# Depth stage, depthpro2 method: the agree method with Apple's Depth Pro 2 in DepthPro's place (metric_depth.estimate,
# method "agree2"); everything else is depth/__init__.py's write(). Untested: Depth Pro 2 runs on the cluster only.
from depth import write
from models import DEPTHPRO2

VERSION = 1
PARAMS = {"size": DEPTHPRO2}


def run(inputs, out, params):
    write(inputs, out, params, "agree2")
