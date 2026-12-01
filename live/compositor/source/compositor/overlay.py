"""Step 4: overlay. One resampling of the object by the matrix C, then one blend.

    out = A' F' + (1 - A') S B          (docs/compositor_plan.md, sections 2 and 4)

F', A'  object colour and alpha after steps 1 to 3, B the background frame, S the shadow
gain (1 where there is no shadow). With steps 2, 3 and 5 switched off: F' = F, A' = A,
S = 1.

What this module guarantees (each has a test in compositor/tests/test_overlay.py):
  - the output has the background's size;
  - colours are blended in linear light and converted back once;
  - colour is premultiplied by alpha and goes through the same filter as alpha;
  - the object is resampled once, from its native pixels, with C as a floating-point
    matrix: area filter when it shrinks, bilinear when it grows (the two agree at scale
    1, so there is no jump);
  - outside the object's support, with the shadow off, the output is the background,
    byte for byte.

Pixel convention as in ground.py: continuous coordinates, pixel (i, j) covers
[j, j + 1] x [i, i + 1]. Images are torch tensors, uint8, [H, W, 3], any fixed channel
order (the same for object and background).
"""

import math
from fractions import Fraction

import numpy as np
import torch
import torch.nn.functional as F

_LUT = {}


# ---------------------------------------------------------------- colour


def srgb_to_linear(x):
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * x.clamp_min(1e-12) ** (1.0 / 2.4) - 0.055)


def decode_lut(device):
    """256 linear-light values for the 8-bit codes, computed once in double precision."""
    key = str(device)
    if key not in _LUT:
        codes = torch.arange(256, dtype=torch.float64) / 255.0
        _LUT[key] = srgb_to_linear(codes).to(torch.float32).to(device)
    return _LUT[key]


def to_linear(img_u8):
    """uint8 [..., 3] -> float32 linear light, same shape."""
    return decode_lut(img_u8.device)[img_u8.long()]


def to_u8(lin):
    """float linear light -> uint8, rounded to the nearest code."""
    return (linear_to_srgb(lin.clamp(0.0, 1.0)) * 255.0 + 0.5).floor().clamp(0, 255).to(torch.uint8)


# ---------------------------------------------------------------- size and timing


def output_size(bg_h, bg_w, min_short=720):
    """(H, W, k): the output size and the factor from background to output pixels. The
    output is the background's size, enlarged only if its short side is under min_short."""
    short = min(bg_h, bg_w)
    if short >= min_short:
        return bg_h, bg_w, 1.0
    k = min_short / float(short)
    even = lambda x: int(math.ceil(x / 2.0 - 1e-9)) * 2
    return even(bg_h * k), even(bg_w * k), k


def resize_background(bg_u8, out_hw):
    """Background at the output size (linear-light bilinear). The same tensor if it fits."""
    if tuple(bg_u8.shape[:2]) == tuple(out_hw):
        return bg_u8
    lin = to_linear(bg_u8).permute(2, 0, 1)[None]
    lin = F.interpolate(lin, size=tuple(out_hw), mode="bilinear", align_corners=False, antialias=True)
    return to_u8(lin[0].permute(1, 2, 0))


def object_frame_index(n, fps_out, fps_obj, n_obj):
    """Object frame shown with output frame n: the same playback time, looping when the
    object video is shorter. Rates may be floats or Fractions (30000/1001 and the like)."""
    a = Fraction(fps_obj).limit_denominator(100000)
    b = Fraction(fps_out).limit_denominator(100000)
    return int((n * a) // b) % int(n_obj)


# ---------------------------------------------------------------- object canvas


class Canvas:
    """The object for one frame: premultiplied linear RGBA at native resolution, and the
    foot anchor that object coordinates are measured from.

    rgba         float32 [4, h, w], colour already multiplied by alpha
    anchor       (ax, ay) in canvas coordinates: bottom centre of the alpha (see foot_anchor)
    origin       (x, y) of the canvas's top-left corner in the object video frame
    size_factor  takes the object's own size change out of the clip (clip.size_factors):
                 object coordinates are p_fg = size_factor * (x - ax, y - ay), so that one
                 unit is one pixel of the clip's reference frame in every frame
    """

    __slots__ = ("rgba", "anchor", "origin", "bbox", "size_factor")

    def __init__(self, rgba, anchor, origin, bbox, size_factor=1.0):
        self.rgba, self.anchor, self.origin, self.bbox = rgba, anchor, origin, bbox
        self.size_factor = float(size_factor)

    @property
    def anchor_in_frame(self):
        return self.anchor[0] + self.origin[0], self.anchor[1] + self.origin[1]

    @property
    def height(self):
        """Height of the object's alpha in native pixels."""
        return self.bbox[3] - self.bbox[1]

    def home_matrix(self):
        """The C that puts the object where it is in its own video, at the size it has
        in this frame."""
        ax, ay = self.anchor_in_frame
        k = 1.0 / self.size_factor
        return np.array([[k, 0.0, ax], [0.0, k, ay], [0.0, 0.0, 1.0]])


def _box3(x):
    """3x3 box sum with zero padding; x is [C, h, w]."""
    return F.avg_pool2d(x[None], 3, stride=1, padding=1, count_include_pad=True)[0] * 9.0


SOFT_EDGE = 0.125  # side weight of the soft-alpha kernel [side, 1 - 2 side, side]


def _soften(x, side):
    """Blur [h, w] along both axes with [side, 1 - 2 side, side], zero padding."""
    k = torch.tensor([side, 1.0 - 2.0 * side, side], dtype=x.dtype, device=x.device)
    y = F.conv2d(x[None, None], k.view(1, 1, 3, 1), padding=(1, 0))
    return F.conv2d(y, k.view(1, 1, 1, 3), padding=(0, 1))[0, 0]


def _erode(m, n):
    for _ in range(n):
        m = -F.max_pool2d(-m[None, None], 3, stride=1, padding=1)[0, 0]
    return m


def foot_anchor(mask, centre="centroid"):
    """(ax, ay, bbox) of a boolean mask [H, W]: the bottom centre of the alpha, and its box
    as (x0, y0, x1, y1) in continuous coordinates. None for an empty mask.

    ay is the bottom edge of the mask. ax is the mean column of the mask ("centroid") or
    the middle of its box ("box"). The centroid is the default: on the stored walking
    pedestrians it sways 2 to 4 pixels around the body's recorded position, the box
    middle 4 to 5 pixels (swinging limbs move the box more than the body).
    """
    per_col = mask.sum(dim=0)
    cols = torch.nonzero(per_col).flatten()
    if cols.numel() == 0:
        return None
    rows = torch.nonzero(mask.any(dim=1)).flatten()
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    if centre == "box":
        ax = 0.5 * (x0 + x1)
    elif centre == "centroid":
        idx = torch.arange(mask.shape[1], device=mask.device, dtype=torch.float64)
        ax = float((per_col.to(torch.float64) * idx).sum() / per_col.sum()) + 0.5
    else:
        raise ValueError("centre must be 'centroid' or 'box'")
    return ax, float(y1), (x0, y0, x1, y1)


def _canvas_bounds(box, hw, margin):
    x0, y0, x1, y1 = box
    h, w = hw
    return max(0, x0 - margin), max(0, y0 - margin), min(w, x1 + margin), min(h, y1 + margin)


def stream_canvas(rgba, device, *, soft=True, clean=1, size_factor=1.0):
    """Find the decoded cutout on the host and transfer just its padded crop."""
    import cv2

    binary = (rgba[..., 3] > 127).view(np.uint8)
    x, y, w, h = cv2.boundingRect(binary)
    if w == 0:
        return None
    box = (x, y, x + w, y + h)
    moments = cv2.moments(binary[y : y + h, x : x + w], binaryImage=True)
    # The centroid uses original image coordinates, including the half-pixel offset.
    ax = (moments["m10"] + x * moments["m00"]) / moments["m00"] + 0.5
    left, top, right, bottom = _canvas_bounds(box, binary.shape, 3)
    crop = torch.from_numpy(rgba[top:bottom, left:right].copy()).to(device)
    layer = _canvas_rgba(crop[..., :3], crop[..., 3] > 127, soft, clean, None)
    return Canvas(layer, (ax - left, float(y + h - top)), (left, top), box, size_factor)


def make_canvas(rgb_u8, mask, soft=True, clean=1, margin=3, centre="centroid", size_factor=1.0, reach=None):
    """Object canvas from one frame of the object video and its mask.

    rgb_u8  uint8 [H, W, 3]; mask bool [H, W] (the stored masks are binary)
    soft    alpha gets a soft edge 2 pixels wide (one inside the mask, one outside);
            False keeps the mask as it is. True uses the kernel [1, 6, 1] / 8, so a
            straight edge becomes 0.875 inside and 0.125 outside: of the kernels tried it
            is the closest to the coverage measured at object edges in the stored renders
            (about 0.8 one pixel inside, 0.12 one pixel outside). A number sets the
            kernel's side weight instead.
    clean   edge cleaning: the outer `clean` pixels of the object take their colour from
            further inside, because edge pixels are mixed with the source backdrop
            (0 = off; 2 for the lossy takes, whose fringe is 2 pixels wide)
    reach   how many pixels colour may be carried from clean pixels into thin parts of
            the object that have no clean pixel of their own (a nose, fingers). Further
            out a thin part keeps its stored colour. Default: 0 for clean <= 1, where
            the stored colour of a thin part is only mildly mixed, and 4 * clean above,
            where it is fringe through and through.
    size_factor  this frame's factor from clip.size_factors (1 = the clip keeps its size)

    soft=False, clean=0 keeps every object pixel exactly as stored.
    Returns None when the mask is empty.
    """
    found = foot_anchor(mask, centre)
    if found is None:
        return None
    ax, ay, box = found
    left, top, right, bottom = _canvas_bounds(box, mask.shape, margin)
    crop = (slice(top, bottom), slice(left, right))
    layer = _canvas_rgba(rgb_u8[crop], mask[crop], soft, clean, reach)
    return Canvas(layer, (ax - left, ay - top), (left, top), box, size_factor)


def _canvas_rgba(rgb, mask, soft, clean, reach):
    m = mask.to(torch.float32)
    lin = to_linear(rgb).permute(2, 0, 1)
    side = SOFT_EDGE if soft is True else float(soft)
    if not 0.0 <= side <= 0.25:
        raise ValueError("the soft-edge side weight must lie between 0 and 0.25")
    soft = side > 0.0
    alpha = _soften(m, side) if soft else m
    grow = int(clean) + (1 if soft else 0)  # how far colours must reach beyond the core
    if grow > 0:
        valid = _erode(m, int(clean)) if clean else m
        colour = lin * valid

        def spread(colour, valid, inside_only):
            total = _box3(colour)
            weight = _box3(valid[None])[0]
            new = (valid == 0) & (weight > 0)
            if inside_only:
                new = new & (m > 0)
            colour = torch.where(new, total / weight.clamp_min(1e-6), colour)
            return colour, torch.where(new, torch.ones_like(valid), valid), new

        for _ in range(grow):
            colour, valid, _ = spread(colour, valid, False)
        reach = (0 if clean <= 1 else 4 * int(clean)) if reach is None else int(reach)
        carried = False
        for _ in range(reach):  # into thin parts that have no clean pixel of their own
            colour, valid, new = spread(colour, valid, True)
            if not bool(new.any()):
                break
            carried = True
        if carried and soft:  # and one pixel beyond them, for the soft edge
            colour, valid, _ = spread(colour, valid, False)
        own = (m > 0) & (valid == 0)  # thin parts too far from any clean pixel keep their own colour
        colour = torch.where(own, lin, colour)
        valid = torch.where(own, torch.ones_like(valid), valid)
        alpha = alpha * valid
    else:
        colour = lin
    return torch.cat([colour * alpha, alpha[None]], dim=0)


# ---------------------------------------------------------------- resampling


def _weights(n_src, o0, o1, s, t, device):
    """Weights [o1 - o0, n_src] of one axis for x_out = s * x_src + t.

    Shrinking (s <= 1): each output pixel averages the source over its own footprint
    (area filter). Growing (s > 1): bilinear. At s = 1 the two are the same weights.
    """
    j = torch.arange(o0, o1, dtype=torch.float64, device=device)
    k = torch.arange(n_src, dtype=torch.float64, device=device)
    if s <= 1.0:
        a = ((j - t) / s)[:, None]
        b = ((j + 1.0 - t) / s)[:, None]
        w = (torch.minimum(b, k[None] + 1.0) - torch.maximum(a, k[None])).clamp_min(0.0) * s
    else:
        c = ((j + 0.5 - t) / s - 0.5)[:, None]
        w = (1.0 - (c - k[None]).abs()).clamp_min(0.0)
    return w.to(torch.float32)


def _is_scale_and_shift(M):
    return (
        abs(M[0, 1]) < 1e-12
        and abs(M[1, 0]) < 1e-12
        and abs(M[2, 0]) < 1e-12
        and abs(M[2, 1]) < 1e-12
        and M[0, 0] > 0
        and M[1, 1] > 0
    )


def warp(canvas, C, out_hw, method="auto", max_taps=8, *, values=None):
    """Resample the canvas into output pixels: p_out ~ C p_fg, p_fg measured from the
    foot anchor (times the canvas's size factor). One pass, C never rounded.

    method  "auto": the exact separable filter when C is a scale and a shift (path B),
            otherwise the general filter; "separable" or "general" force one of them.
    Returns (rgba [4, rh, rw], (y0, y1, x0, x1), info), or None when the object lies
    entirely outside the output. Optional [channels, h, w] values in canvas coordinates
    use the same sampling and replace RGBA in the return value.
    """
    H, W = out_hw
    h, w = canvas.rgba.shape[1:]
    values = canvas.rgba if values is None else values
    ax, ay = canvas.anchor
    k = canvas.size_factor
    M = np.asarray(C, dtype=np.float64) @ np.array([[k, 0.0, -k * ax], [0.0, k, -k * ay], [0.0, 0.0, 1.0]])
    if abs(M[2, 2]) < 1e-12:
        raise ValueError("degenerate matrix C")
    M = M / M[2, 2]
    corners = M @ np.array([[0.0, w, 0.0, w], [0.0, 0.0, h, h], [1.0, 1.0, 1.0, 1.0]])
    if np.any(corners[2] <= 1e-9):
        raise ValueError("C sends part of the object behind the image plane")
    xs, ys = corners[0] / corners[2], corners[1] / corners[2]
    if not (np.all(np.isfinite(xs)) and np.all(np.isfinite(ys))):
        raise ValueError("C is not finite")
    x0, x1 = max(0, int(math.floor(xs.min()))), min(W, int(math.ceil(xs.max())))
    y0, y1 = max(0, int(math.floor(ys.min()))), min(H, int(math.ceil(ys.max())))
    if x0 >= x1 or y0 >= y1:
        return None
    dev = canvas.rgba.device
    plain = _is_scale_and_shift(M)
    if method == "separable" and not plain:
        raise ValueError("the separable filter needs a scale-and-shift matrix")
    if plain and method != "general":
        wy = _weights(h, y0, y1, M[1, 1], M[1, 2], dev)
        wx = _weights(w, x0, x1, M[0, 0], M[0, 2], dev)
        out = torch.matmul(torch.matmul(wy, values), wx.t())
        sx, sy, used = float(M[0, 0]), float(M[1, 1]), "separable"
    else:
        inv = np.linalg.inv(M)
        # source pixels per output pixel along each output axis, at the centre of the region
        px, py = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        den = inv[2, 0] * px + inv[2, 1] * py + inv[2, 2]
        sxy = np.array([inv[0, 0] * px + inv[0, 1] * py + inv[0, 2], inv[1, 0] * px + inv[1, 1] * py + inv[1, 2]]) / den
        jac = (inv[:2, :2] - np.outer(sxy, inv[2, :2])) / den
        shrink = [float(np.hypot(jac[0, 0], jac[1, 0])), float(np.hypot(jac[0, 1], jac[1, 1]))]

        def taps(m):
            """Offsets, in output pixels, of the bilinear taps along one axis. Each tap
            averages one source pixel's width, so together they span the m source pixels
            under the output pixel: one tap when growing, the same tap at m = 1 (no jump),
            and the exact area filter whenever m is a whole number."""
            if m <= 1.0 + 1e-9:
                return [0.0]
            n = int(min(max_taps, math.ceil(m - 1e-9)))
            reach = 0.5 * (1.0 - 1.0 / m)
            return [-reach + 2.0 * reach * i / (n - 1) for i in range(n)]

        offs_x, offs_y = taps(shrink[0]), taps(shrink[1])
        gx = torch.arange(x0, x1, dtype=torch.float64, device=dev) + 0.5
        gy = torch.arange(y0, y1, dtype=torch.float64, device=dev) + 0.5
        out = values.new_zeros((1, values.shape[0], y1 - y0, x1 - x0))
        for dy in offs_y:
            for dx in offs_x:
                qx, qy = (gx + dx)[None, :], (gy + dy)[:, None]
                d = inv[2, 0] * qx + inv[2, 1] * qy + inv[2, 2]
                u = (inv[0, 0] * qx + inv[0, 1] * qy + inv[0, 2]) / d
                v = (inv[1, 0] * qx + inv[1, 1] * qy + inv[1, 2]) / d
                grid = torch.stack([u / w * 2.0 - 1.0, v / h * 2.0 - 1.0], dim=-1).to(torch.float32)
                out += F.grid_sample(
                    values[None], grid[None], mode="bilinear", padding_mode="zeros", align_corners=False
                )
        out = out[0] / float(len(offs_x) * len(offs_y))
        sx, sy, used = 1.0 / shrink[0], 1.0 / shrink[1], "general"
    return out, (y0, y1, x0, x1), dict(scale=(sx, sy), method=used)


# ---------------------------------------------------------------- blend


def composite(
    bg_u8, canvas, C, occlusion=None, shadow=None, relight=None, method="auto", *, return_mask=False, return_layer=False
):
    """One output frame: out = A' F' + (1 - A') S B.

    bg_u8      uint8 [H, W, 3], already at the output size (see resize_background)
    canvas     Canvas, or None for a frame without the object
    C          3x3 matrix of step 1 (numpy), from either path
    occlusion  step 3, optional: float [H, W], 1 where the object is visible; or a
               callable(alpha [rh, rw], region) -> float [rh, rw] that works it out from
               the placed object's alpha (the head of step 3, occlusion.Occluder)
    shadow     step 5, optional: float [H, W] or [H, W, 3], gain on the background
    relight    step 2, optional: callable(premultiplied linear colour [3, rh, rw],
               alpha [rh, rw], region) -> new premultiplied colour
    return_mask  include the binary visible foreground mask within info["region"]
    return_layer include the soft matte and premultiplied colour after occlusion within info["region"]
    Returns (uint8 [H, W, 3], info). info["magnified"] is True when the object is shown
    larger than its native size, where detail cannot be added.
    """
    H, W = bg_u8.shape[:2]
    out = bg_u8.clone()
    gain = None
    if shadow is not None:
        gain = shadow if shadow.dim() == 3 else shadow[..., None]
        shaded = to_u8(to_linear(bg_u8) * gain)
        out = torch.where((gain != 1.0).any(dim=-1, keepdim=True), shaded, out)
    info = dict(visible=False, region=None, scale=None, magnified=False, method=None)
    res = warp(canvas, C, (H, W), method=method) if canvas is not None else None
    if res is None:
        return out, info
    rgba, (y0, y1, x0, x1), winfo = res
    colour, alpha = rgba[:3], rgba[3]
    if relight is not None:
        colour = relight(colour, alpha, (y0, y1, x0, x1))
    if occlusion is not None:
        occ = occlusion(alpha, (y0, y1, x0, x1)) if callable(occlusion) else occlusion[y0:y1, x0:x1]
        occ = occ.to(alpha.dtype)
        colour, alpha = colour * occ, alpha * occ
    back = to_linear(bg_u8[y0:y1, x0:x1])
    if gain is not None:
        back = back * gain[y0:y1, x0:x1]
    lin = colour.permute(1, 2, 0) + (1.0 - alpha)[..., None] * back
    out[y0:y1, x0:x1] = torch.where((alpha > 0)[..., None], to_u8(lin), out[y0:y1, x0:x1])
    info.update(
        visible=bool((alpha > 0).any()),
        region=(y0, y1, x0, x1),
        scale=winfo["scale"],
        magnified=max(winfo["scale"]) > 1.0 + 1e-9,
        method=winfo["method"],
    )
    if return_mask:
        info["mask"] = alpha > 0
    if return_layer:
        info.update(alpha=alpha, colour=colour)
    return out, info
