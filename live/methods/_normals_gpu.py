# The normals stage's calculation (prep/normals/) in torch, for the live methods normals_model and normals_inflate: the
# same steps on the GPU, so a frame goes up once (when the method opens) and its picture comes down once, packed for the
# JPEG. Checked against the CPU versions on the same frames in prep/test_live_normals.py. Not a method (the leading _).
import contextlib, math, threading
from functools import cache

import torch
import torch.nn.functional as F

from normals import INSIDE, INTERIOR
from normals.model import DAV2_SMALL

# An NVIDIA GPU first (the cluster), else Apple's (a Mac, torch's "mps"), else the CPU.
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
# Held by a method's open and step. Apple's GPU crashes when two threads use it at once, and live/server.py does not wait
# for the step in flight when the page opens another method; an NVIDIA GPU takes both, so nothing is held there.
LOCK = threading.Lock() if DEVICE == "mps" else contextlib.nullcontext()
SIZE = 518  # the model's input: Depth Anything's processor makes a 512 px square 518 px (a multiple of 14)
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE)[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE)[:, None, None]


@cache  # once per program: live/server.py runs a method's file again on every open
def depth_net(half=False):
    from transformers import AutoModelForDepthEstimation

    net = AutoModelForDepthEstimation.from_pretrained(DAV2_SMALL).eval().to(DEVICE)
    return net.half() if half else net


def disparity(rgba, half=False):
    """prep/normals/model.py's depth(on_grey(frame)) on the GPU: relative inverse depth, the frame's size. The processor's
    PIL bicubic resize is torch's bicubic here (a slightly different kernel)."""
    a = rgba[..., 3:].float() / 255
    grey = (rgba[..., :3].float() * a + 128 * (1 - a)).floor()  # as on_grey's cast to uint8
    x = F.interpolate(grey.permute(2, 0, 1)[None] / 255, size=(SIZE, SIZE), mode="bicubic", align_corners=False)
    x = (x - MEAN) / STD
    with torch.inference_mode():
        d = depth_net(half)(pixel_values=x.half() if half else x).predicted_depth
    return F.interpolate(d[:, None].float(), size=rgba.shape[:2], mode="bicubic", align_corners=False)[0, 0]


def coords(mask):
    return mask.nonzero().float()


def nearest(points, targets, chunk=16384):
    """For each point, the distance to and index of the nearest target (exact, in chunks to bound memory)."""
    out = [torch.cdist(p, targets, compute_mode="donot_use_mm_for_euclid_dist").min(1) for p in points.split(chunk)]
    return torch.cat([o.values for o in out]), torch.cat([o.indices for o in out])


def grow(mask, r):
    """The mask grown by r pixels (a square)."""
    return F.max_pool2d(mask[None, None].float(), 2 * r + 1, 1, r)[0, 0] > 0


def inflated_height(mask):
    """prep/normals' inflated_height, exactly: the distance to the edge is scipy's distance_transform_edt, found among the
    outside pixels touching the mask (the nearest outside pixel always touches it)."""
    d = torch.zeros(mask.shape, device=mask.device)
    d[mask] = nearest(coords(mask), coords(grow(mask, 1) & ~mask))[0]
    r = d.max()
    return torch.sqrt(torch.clamp(2 * r * d - d * d, min=0))


def fill_outside(values, mask, band=12):
    """prep/normals' fill_outside within `band` px of the mask (the nearest inside pixel always touches the outside),
    which is all the blur and slope reach for pixels the page draws; farther out, the mean inside (the page never
    shows those, they only keep the JPEG smooth)."""
    near, edge = grow(mask, band) & ~mask, mask & grow(~mask, 1)
    out = torch.where(mask, values, values[mask].mean())
    out[near] = values[edge][nearest(coords(near), coords(edge))[1]]
    return out


def gaussian(x, sigma):
    """scipy's gaussian_filter (truncate 4); the picture's own border is mirrored slightly differently, far from the object."""
    r = int(4 * sigma + 0.5)
    k = torch.exp(-(torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) ** 2) / (2 * sigma * sigma))
    k = k / k.sum()
    x = F.pad(x[None, None], (r, r, r, r), mode="reflect")
    return F.conv2d(F.conv2d(x, k.view(1, 1, 1, -1)), k.view(1, 1, -1, 1))[0, 0]


def normals_from_height(height, mask, sigma=2):
    gy, gx = torch.gradient(gaussian(fill_outside(height, mask), sigma))
    n = torch.stack([-gx, gy, -torch.ones_like(gx)], -1)
    return n / n.norm(dim=-1, keepdim=True)


def from_depth(disp, alpha):
    mask = alpha > INSIDE
    height = disp * inflated_height(mask)[mask].std(correction=0) / disp[mask].std(correction=0)
    return normals_from_height(height, mask)


def inflate(alpha):
    mask = alpha > INSIDE
    return normals_from_height(inflated_height(mask), mask)


def interior(alpha):
    """distance_transform_edt(alpha > INSIDE) > INTERIOR: every pixel within INTERIOR px (a disc) is inside."""
    r = torch.arange(-INTERIOR, INTERIOR + 1, device=alpha.device)
    disc = ((r[:, None] ** 2 + r[None] ** 2) <= INTERIOR**2).float()
    inside = F.conv2d((alpha > INSIDE).float()[None, None], disc[None, None], padding=INTERIOR)[0, 0]
    return inside >= disc.sum() - 0.5


def running_mean(history, n, alpha):
    """Each interior pixel: the mean of its normal over history (a deque with a maxlen) and this frame."""
    history.append(n)
    mean = sum(history)
    mean = mean / mean.norm(dim=-1, keepdim=True)
    return torch.where(interior(alpha)[..., None], mean, n)


def to_world(n, theta_deg):
    c, s = math.cos(math.radians(theta_deg)), math.sin(math.radians(theta_deg))
    x, y, z = n[..., 0], n[..., 1], n[..., 2]
    return torch.stack([x, y * c - z * s, y * s + z * c], -1)


def pack(rgba, n):
    """The picture as live/server.py sends it, in one array: premultiplied colour | alpha as grey | n * 0.5 + 0.5."""
    a = rgba[..., 3:].int()
    colour = (rgba[..., :3].int() * a // 255).to(torch.uint8)
    normals = torch.round((n * 0.5 + 0.5) * 255).to(torch.uint8)
    return torch.cat([colour, rgba[..., 3:].expand(-1, -1, 3), normals], 1).cpu().numpy()


def upload(pictures):
    """The method's frames (PIL RGBA) as one uint8 tensor on the GPU, once when it opens."""
    import numpy as np

    return torch.from_numpy(np.stack([np.asarray(p) for p in pictures])).to(DEVICE)


def sync():
    """Waits for the GPU, so a timing covers its work (kernels run asynchronously)."""
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    elif DEVICE == "mps":
        torch.mps.synchronize()


def warm(frames, step):
    """Apple's GPU only: step(frame) once for every frame, when the method opens. It compiles its work again for each new
    tensor size, and the size here follows the number of pixels in the mask, so the first pass through a clip is three
    to four times slower than the later ones (park-v1's fox: 157 then 45 ms a picture for inflate). Nothing elsewhere."""
    if DEVICE == "mps":
        for frame in frames:
            step(frame)
        sync()
