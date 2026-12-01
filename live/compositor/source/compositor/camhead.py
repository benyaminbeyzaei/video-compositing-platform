"""Step 1, path B: the head that reads the four numbers off V-JEPA features.

The frozen V-JEPA 2.1 encoder turns a background frame into a grid of features. This
head turns that grid into the four numbers of docs/compositor_plan.md section 3.3: the
row of the ground's vanishing line, its tilt, the focal length and the camera's distance
to the ground. The encoder is not trained; only this head is, with the stored camera
labels as targets (section 3.5).

Targets do not depend on the image size:

    0  (v0 - cy) / H    vanishing line row relative to the image centre, in image heights
    1  r                tilt of that line, radians
    2  log(f / H)       focal length in image heights
    3  log(h)           camera distance to the ground, metres

Training views are multiplied by turning and zooming the camera in software. A camera that
turns about its own centre and changes its focal length sees the same scene through a
homography of the image, whatever the scene is, and its four numbers change in a known
way (augment). Stored cameras never roll, so this is also where roll comes from.

Only torch, numpy and ground.py are needed here: the module is imported both by the
training code and by the isolated scripts that run the downloaded encoder.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import ground as G

NAMES = ("vanishing line", "tilt", "focal length", "camera distance")
# One unit of each target is worth about 5 % of the object's travel on screen: 10 px of
# vanishing line at 720 rows, 2.4 degrees of tilt, 5 % of focal length, 5 % of distance
# (measured sensitivity of path B, compositor/benchmark.py part b).
SCALE = np.array([10.0 / 720.0, math.radians(2.4), math.log(1.05), math.log(1.05)])
GRID = (12, 21)          # feature rows and columns the head is given (384 x 672 input, 16 px blocks, pooled 2 x 2)


def targets(g):
    """GroundCamera -> the four target values."""
    H = 2.0 * g.cy
    return np.array([(g.v0 - g.cy) / H, g.r, math.log(g.f / H), math.log(g.h)])


def camera(y, width, height):
    """The four target values -> GroundCamera for an image of the given size."""
    y = [float(v) for v in y]
    return G.GroundCamera(v0=0.5 * height + y[0] * height, r=y[1], f=height * math.exp(y[2]), h=math.exp(y[3]),
                          cx=0.5 * width, cy=0.5 * height)


# ---------------------------------------------------------------- augmentation

def rotation(dpitch, droll):
    """Camera coordinates (right, down, forward) of the old view -> those of a camera at
    the same spot turned down by dpitch and then rolled by droll (radians)."""
    cp, sp = math.cos(dpitch), math.sin(dpitch)
    cr, sr = math.cos(droll), math.sin(droll)
    pitch = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
    roll = np.array([[cr, sr, 0.0], [-sr, cr, 0.0], [0.0, 0.0, 1.0]])
    return roll @ pitch


def augment(g, dpitch=0.0, droll=0.0, zoom=1.0, flip=False):
    """The same scene from the same spot with the camera turned, zoomed and optionally
    mirrored left to right. Returns (the new view's GroundCamera, the 3x3 matrix that
    takes a pixel of the new view to the pixel of the old view showing the same thing).
    Pixels are continuous coordinates in the units of g (g.cx, g.cy is the centre)."""
    W = 2.0 * g.cx
    K = np.array([[g.f, 0.0, g.cx], [0.0, g.f, g.cy], [0.0, 0.0, 1.0]])
    Kn = np.array([[g.f * zoom, 0.0, g.cx], [0.0, g.f * zoom, g.cy], [0.0, 0.0, 1.0]])
    R = rotation(dpitch, droll)
    back = K @ R.T @ np.linalg.inv(Kn)
    new = G.GroundCamera.from_normal(R @ g.basis()[0], g.h, g.f * zoom, g.cx, g.cy)
    if flip:
        back = back @ np.array([[-1.0, 0.0, W], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        new = G.GroundCamera(new.v0, -new.r, new.f, new.h, new.cx, new.cy)
    return new, back


def inside(g, back, margin=0.5):
    """Does the whole new view lie inside the old picture (nothing to invent)?"""
    W, H = 2.0 * g.cx, 2.0 * g.cy
    corners = back @ np.array([[0.0, W, 0.0, W], [0.0, 0.0, H, H], [1.0, 1.0, 1.0, 1.0]])
    if np.any(corners[2] <= 1e-9):
        return False
    x, y = corners[0] / corners[2], corners[1] / corners[2]
    return bool(x.min() >= -margin and x.max() <= W + margin and y.min() >= -margin and y.max() <= H + margin)


def sample_augmentation(g, rng, max_pitch=math.radians(8.0), max_roll=math.radians(6.0), max_zoom=1.6, plain=0.2):
    """A random turn, roll, zoom and mirror for which the new view stays inside the old
    picture and still shows ground. Returns (new camera, pixel map, parameters)."""
    H = 2.0 * g.cy
    flip = bool(rng.random() < 0.5)
    if rng.random() >= plain:
        zoom = math.exp(rng.uniform(0.0, math.log(max_zoom)))
        pitch = rng.uniform(-max_pitch, max_pitch)
        roll = rng.uniform(-max_roll, max_roll) if rng.random() < 0.6 else 0.0
        for _ in range(12):
            try:
                new, back = augment(g, pitch, roll, zoom, flip)
            except ValueError:
                new = None
            if new is not None and inside(g, back) and new.v0 < 0.9 * H and abs(new.tilt) < math.radians(75.0):
                return new, back, dict(pitch=pitch, roll=roll, zoom=zoom, flip=flip)
            pitch, roll = 0.7 * pitch, 0.7 * roll
    new, back = augment(g, 0.0, 0.0, 1.0, flip)
    return new, back, dict(pitch=0.0, roll=0.0, zoom=1.0, flip=flip)


def sampling_grid(back, src_wh, view_wh, out_hw, device="cpu"):
    """Grid for torch grid_sample (align_corners=False) that draws the new view at
    out_hw from a stored picture of size src_wh. `back` maps pixels of the new view to
    pixels of the old one, both in a frame of size view_wh (the units of the camera)."""
    oh, ow = out_hw
    vw, vh = view_wh
    sw, sh = src_wh
    up = np.diag([vw / float(ow), vh / float(oh), 1.0])           # output pixel -> new-view pixel
    down = np.diag([sw / float(vw), sh / float(vh), 1.0])         # old-view pixel -> stored-picture pixel
    M = torch.tensor(down @ back @ up, dtype=torch.float64, device=device)
    ys, xs = torch.meshgrid(torch.arange(oh, dtype=torch.float64, device=device) + 0.5,
                            torch.arange(ow, dtype=torch.float64, device=device) + 0.5, indexing="ij")
    p = torch.stack([xs, ys, torch.ones_like(xs)], dim=-1) @ M.T
    x, y = p[..., 0] / p[..., 2], p[..., 1] / p[..., 2]
    return torch.stack([x / sw * 2.0 - 1.0, y / sh * 2.0 - 1.0], dim=-1).to(torch.float32)


# ---------------------------------------------------------------- the head

def position_code(rows, cols, dim):
    """Fixed sine and cosine code of each grid cell's row and column, [rows * cols, dim].
    The encoder's features do not say where in the picture they are; the row of the
    vanishing line cannot be read without it."""
    half = dim // 2
    freq = 0.5 * torch.pow(torch.tensor(32.0), torch.linspace(0.0, 1.0, half // 2))     # 0.5 to 16 waves across the picture
    y = (torch.arange(rows, dtype=torch.float32) + 0.5) / rows
    x = (torch.arange(cols, dtype=torch.float32) + 0.5) / cols

    def code(v):
        a = v[:, None] * freq[None, :] * 2.0 * math.pi
        return torch.cat([torch.sin(a), torch.cos(a)], dim=1)[:, :half]

    cy, cx = code(y), code(x)
    grid = torch.cat([cy[:, None, :].expand(rows, cols, -1), cx[None, :, :].expand(rows, cols, -1)], dim=-1)
    out = torch.zeros(rows * cols, dim)
    out[:, :grid.shape[-1]] = grid.reshape(rows * cols, -1)
    return out


class Head(nn.Module):
    """Feature grid [B, rows * cols, dim_in] -> the four target values [B, 4]."""

    def __init__(self, dim_in=768, dim=192, depth=2, heads=4, grid=GRID, dropout=0.1, token_drop=0.2):
        super().__init__()
        self.grid, self.token_drop = tuple(grid), token_drop
        self.norm = nn.LayerNorm(dim_in)
        self.proj = nn.Linear(dim_in, dim)
        self.register_buffer("pos", position_code(grid[0], grid[1], dim))
        layer = nn.TransformerEncoderLayer(dim, heads, 2 * dim, dropout, batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.query = nn.Parameter(torch.zeros(1, 1, dim))
        self.pool = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 4))
        self.register_buffer("mean", torch.zeros(4))             # of the training targets
        self.register_buffer("std", torch.ones(4))
        self.config = dict(dim_in=dim_in, dim=dim, depth=depth, heads=heads, grid=list(grid), dropout=dropout, token_drop=token_drop)

    def set_target_stats(self, y):
        y = torch.as_tensor(y, dtype=torch.float32)
        self.mean.copy_(y.mean(dim=0))
        self.std.copy_(y.std(dim=0).clamp_min(torch.as_tensor(SCALE, dtype=torch.float32, device=y.device)))

    def forward(self, tokens):
        x = self.proj(self.norm(tokens.to(self.proj.weight.dtype))) + self.pos
        if self.training and self.token_drop > 0:
            keep = max(8, int(round(x.shape[1] * (1.0 - self.token_drop))))
            idx = torch.rand(x.shape[0], x.shape[1], device=x.device).argsort(dim=1)[:, :keep]
            x = torch.gather(x, 1, idx[..., None].expand(-1, -1, x.shape[2]))
        x = self.blocks(x)
        q = self.pool(self.query.expand(x.shape[0], -1, -1), x, x, need_weights=False)[0][:, 0]
        return self.out(q) * self.std + self.mean


def numbers_loss(pred, target):
    """Robust error with each number in units of its visible effect (SCALE)."""
    scale = torch.as_tensor(SCALE, dtype=pred.dtype, device=pred.device)
    return F.smooth_l1_loss((pred - target) / scale, torch.zeros_like(pred), beta=1.0)


def moved(y, a, b, dX, dY):
    """What path B does with the numbers y: an object whose foot stands at a pixel is
    moved along the ground by some metres. The same formulas as ground.GroundCamera
    (to_ground, to_pixel, line_distance), in torch and for many cameras at once.

    y       target values [B, 4]
    a, b    foot pixels [B, K], measured from the picture's centre in picture heights
    dX, dY  moves in metres to the right and forward [M]
    Returns (a2, b2, s, ok), each [B, K, M]: the pixel where the foot lands, the factor
    by which the object's size changes, and whether both spots lie on the ground in
    front of the camera (elsewhere the values mean nothing)."""
    v0, r, f, h = y[:, 0], y[:, 1], torch.exp(y[:, 2]), torch.exp(y[:, 3])
    t = torch.atan(-v0 * torch.cos(r) / f)
    ct, st, cr, sr = torch.cos(t), torch.sin(t), torch.cos(r), torch.sin(r)
    n = torch.stack([-sr * ct, cr * ct, st], dim=-1)                       # [B, 3]
    forward = torch.zeros_like(n)
    forward[:, 2] = 1.0
    ey = (forward - st[:, None] * n) / ct[:, None]
    ex = torch.linalg.cross(n, ey, dim=-1)
    ray = torch.stack([a / f[:, None], b / f[:, None], torch.ones_like(a)], dim=-1)          # [B, K, 3]
    nd = (ray * n[:, None, :]).sum(dim=-1)
    P = (h[:, None] / nd.clamp_min(1e-6))[..., None] * ray                 # the ground point under the foot
    P2 = P[:, :, None, :] + dX[None, None, :, None] * ex[:, None, None, :] + dY[None, None, :, None] * ey[:, None, None, :]
    z = P2[..., 2]
    a2 = f[:, None, None] * P2[..., 0] / z.clamp_min(1e-6)
    b2 = f[:, None, None] * P2[..., 1] / z.clamp_min(1e-6)
    d1 = -sr[:, None] * a + cr[:, None] * (b - v0[:, None])                # distance below the vanishing line
    d2 = -sr[:, None, None] * a2 + cr[:, None, None] * (b2 - v0[:, None, None])
    ok = (d1 > 1e-6)[:, :, None] & (z > 1e-6) & (d2 > 1e-6)
    return a2, b2, d2 / d1.clamp_min(1e-6)[:, :, None], ok


# Where the implied effect is compared: foot spots at three heights between the true
# vanishing line (or the picture's top edge, if the line lies above it) and the bottom
# edge and at three columns, each moved these metres (right, forward).
SPOT_ROWS = (0.35, 0.6, 0.85)
SPOT_COLS = (-0.3, 0.0, 0.3)             # in picture widths from the centre
MOVES = ((1.5, 0.0), (-1.5, 0.0), (0.0, 4.0), (0.0, -1.5), (1.5, 4.0), (-1.5, 4.0))
STEP_UNIT = 0.05                         # a screen step off by 5 % of its own length
SIZE_UNIT = 0.02                         # a size ratio off by 2 %


def length(dx, dy):
    """sqrt(dx^2 + dy^2) with a gradient that is zero where both are zero. torch.hypot
    gives 0 / 0 there, which is not a number, and one such entry anywhere in a batch,
    used or not, makes the gradient of every weight not a number."""
    sq = dx * dx + dy * dy
    some = sq > 0
    return torch.where(some, torch.sqrt(torch.where(some, sq, torch.ones_like(sq))), torch.zeros_like(sq))


def effect_loss(pred, target, aspect=16.0 / 9.0):
    """Error of what the numbers imply (plan, section 3.5): an object standing at a spot
    of the picture is moved along the ground; where its foot lands and how its size
    changes under the predicted numbers is compared with the same under the true ones.
    Errors of single numbers that cancel on screen cost nothing here, errors that add up
    cost more. One unit is a screen step off by 5 % of its length, or a size off by 2 %."""
    B = pred.shape[0]
    # the ground the picture shows begins at the true vanishing line, or at the picture's top edge
    # where that line lies above it (a camera that looks down steeply): the spots stay in the picture
    top = target[:, 0].clamp_min(-0.5)
    rows = top[:, None] + (0.5 - top[:, None]) * pred.new_tensor(SPOT_ROWS)[None, :]          # [B, 3]
    cols = pred.new_tensor(SPOT_COLS) * aspect
    a = cols[None, None, :].expand(B, len(SPOT_ROWS), len(SPOT_COLS)).reshape(B, -1)
    b = rows[:, :, None].expand(B, len(SPOT_ROWS), len(SPOT_COLS)).reshape(B, -1)
    dX, dY = pred.new_tensor([m[0] for m in MOVES]), pred.new_tensor([m[1] for m in MOVES])
    at, bt, st, okt = moved(target, a, b, dX, dY)
    ap, bp, sp, okp = moved(pred, a, b, dX, dY)
    step = torch.hypot(at - a[:, :, None], bt - b[:, :, None])
    # compared where the true move stays on the ground and near the picture, and is a real step on screen
    use = okt & (step > 0.005) & (at.abs() < aspect) & (bt < 1.0)
    off = (length(ap - at, bp - bt) / step.clamp_min(0.005)).clamp(max=5.0) / STEP_UNIT
    size = (torch.log(sp.clamp_min(1e-3)) - torch.log(st.clamp_min(1e-3))).abs().clamp(max=2.0) / SIZE_UNIT
    each = F.smooth_l1_loss(off, torch.zeros_like(off), beta=1.0, reduction="none") \
        + F.smooth_l1_loss(size, torch.zeros_like(size), beta=1.0, reduction="none")
    worst = 5.0 / STEP_UNIT + 2.0 / SIZE_UNIT - 1.0                        # numbers under which path B cannot make the move
    each = torch.where(okp, each, torch.full_like(each, worst))
    return (each * use).sum() / use.sum().clamp_min(1)


def loss(pred, target, effect=1.0):
    """The training loss (plan, section 3.5): on the four numbers and on what they imply."""
    out = numbers_loss(pred, target)
    return out + effect * effect_loss(pred, target) if effect else out


def save(head, path, extra=None):
    torch.save(dict(config=head.config, state=head.state_dict(), extra=extra or {}), path)


def load(path, device="cpu"):
    blob = torch.load(path, map_location="cpu", weights_only=True)
    head = Head(**blob["config"])
    head.load_state_dict(blob["state"])
    return head.to(device).eval(), blob.get("extra", {})


def pool_tokens(tokens, rows, cols, grid=GRID):
    """Encoder output [B, rows * cols, D] -> the head's grid [B, grid rows * grid cols, D]
    by averaging blocks (24 x 42 -> 12 x 21 for a 384 x 672 frame)."""
    B, N, D = tokens.shape
    x = tokens.reshape(B, rows, cols, D).permute(0, 3, 1, 2)
    x = F.adaptive_avg_pool2d(x.float(), grid)
    return x.permute(0, 2, 3, 1).reshape(B, grid[0] * grid[1], D)
