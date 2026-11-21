# Depth stage, agree method (metric_depth.estimate, method "agree"); everything else is depth/__init__.py's write().
from depth import write

VERSION = 1


def run(inputs, out, params):
    write(inputs, out, params, "agree")
