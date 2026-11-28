# Adapted from a teammate's standalone compositor (vjepa/shims): the V-JEPA 2 code uses einops.rearrange only in its
# audio patch embedding, with this one pattern.


def rearrange(x, pattern):
    if pattern == "b t c f -> b c f t":
        return x.permute(0, 2, 3, 1)
    raise NotImplementedError("einops stand-in does not support pattern: %s" % pattern)
