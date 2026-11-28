# Adapted from a teammate's standalone compositor (occlusion head and its window maths).
# The trained occlusion head (occ.pt, beside this file): from the background's V-JEPA features, a window of the background
# frame and the object's complete alpha in it, how visible each pixel of the object is. Used by learned_hiding.py; not a
# method (the leading _).
import math
import os
from functools import cache

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SIZE = 192               # side of the window the head works on, pixels
GRID = (24, 42)          # encoder features of a 384 x 672 picture, one per 16 px block
MIN_SIDE = 96            # smallest window in output pixels
SIDE = 1.6               # window side in units of the object's larger extent
FOOT_AT = 0.72           # row of the foot in the window, from its top, in window sides
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
SURE = (0.3, 0.7)        # the head's "visible" below the first counts as hidden, above the second as visible, a ramp between


def position_code(rows, cols, dim):
    """Fixed sine and cosine code of each grid cell's row and column, [rows * cols, dim]."""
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


def placement(mask):
    """Box (x0, y0, x1, y1) and foot (u, v) of a complete mask [H, W] (numpy bool), in continuous pixel coordinates: the
    foot is the bottom edge at the mean column. None for an empty mask."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None
    box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    return box, (float(xs.mean()) + 0.5, float(box[3]))


def window(box, foot, side=SIDE):
    """The square window (x0, y0, side) in whole pixels: the object with a margin and the ground in front of its foot."""
    s = int(round(max(MIN_SIDE, side * max(box[2] - box[0], box[3] - box[1]))))
    x0 = int(round(0.5 * (box[0] + box[2]) - 0.5 * s))
    y0 = int(round(foot[1] - FOOT_AT * s))
    return x0, y0, s


def geometry(win, box, foot, picture_hw):
    """float32 [6]: the foot in the window (in window sides), the object's height in window sides, the foot in the picture
    (in widths and heights), the log of the object's height in picture heights."""
    x0, y0, s = win
    H, W = picture_hw
    h = max(1.0, float(box[3] - box[1]))
    return np.array([(foot[0] - x0) / s, (foot[1] - y0) / s, h / s, foot[0] / W, foot[1] / H, math.log(h / H)], dtype=np.float32)


def window_in_picture(win, picture_hw):
    """The window as (x0, y0, width, height) in picture widths and heights, float32 [4]."""
    x0, y0, s = win
    H, W = picture_hw
    return np.array([x0 / W, y0 / H, s / W, s / H], dtype=np.float32)


def crop(img, win, size=SIZE):
    """The window of a picture tensor [..., H, W] as float [..., size, size]; outside the picture its edge repeats."""
    x0, y0, s = win
    H, W = img.shape[-2:]
    ys = torch.arange(y0, y0 + s, device=img.device).clamp_(0, H - 1)
    xs = torch.arange(x0, x0 + s, device=img.device).clamp_(0, W - 1)
    patch = img[..., ys[:, None], xs[None, :]].float()
    if s == size:
        return patch
    lead = patch.shape[:-2]
    out = F.interpolate(patch.reshape(-1, 1, s, s), size=(size, size), mode="bilinear", antialias=True, align_corners=False)
    return out.reshape(*lead, size, size)


def _conv(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1), nn.GroupNorm(8, cout), nn.SiLU())


class OccHead(nn.Module):
    """Encoder features of the background clip, a window of the current frame and the object's alpha in it -> logits of
    "the object is visible here" on the window."""

    def __init__(self, dim_in=768, dim=128, depth=2, heads=4, grid=GRID, widths=(32, 64, 96), size=SIZE, dropout=0.1):
        super().__init__()
        self.grid, self.size, self.dim = tuple(grid), size, dim
        c1, c2, c3 = widths
        self.norm = nn.LayerNorm(dim_in)
        self.proj = nn.Linear(dim_in, dim)
        self.register_buffer("pos", position_code(grid[0], grid[1], dim))
        layer = nn.TransformerEncoderLayer(dim, heads, 2 * dim, dropout, batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        # the frame branch: colour (3), alpha (1), where the pixel lies relative to the foot (2), the placement (3)
        self.stem = nn.Sequential(_conv(9, c1), _conv(c1, c1))
        self.down1 = nn.Sequential(_conv(c1, c2, 2), _conv(c2, c2))
        self.down2 = nn.Sequential(_conv(c2, c3, 2), _conv(c3, c3))
        self.down3 = nn.Sequential(_conv(c3, dim, 2), _conv(dim, dim))
        self.fuse = nn.Sequential(_conv(2 * dim, dim), _conv(dim, dim))
        self.register_buffer("pos_b", position_code(size // 8, size // 8, dim))
        self.mix = nn.TransformerEncoderLayer(dim, heads, 2 * dim, dropout, batch_first=True, norm_first=True)
        self.up2 = nn.Sequential(_conv(dim + c3, c3), _conv(c3, c3))
        self.up1 = nn.Sequential(_conv(c3 + c2, c2), _conv(c2, c2))
        self.up0 = nn.Sequential(_conv(c2 + c1, c1), _conv(c1, c1))
        self.out = nn.Conv2d(c1, 1, 1)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def context(self, tokens):
        """Encoder features [B, rows * cols, dim_in] -> the scene map [B, dim, rows, cols]; independent of the object."""
        x = self.proj(self.norm(tokens.to(self.proj.weight.dtype))) + self.pos
        x = self.blocks(x)
        return x.transpose(1, 2).reshape(x.shape[0], self.dim, self.grid[0], self.grid[1])

    def forward(self, ctx, frame, alpha, geom, win):
        """ctx [B, dim, rows, cols], frame [B, 3, S, S] in 0..1, alpha [B, 1, S, S] in 0..1, geom [B, 6], win [B, 4]
        -> logits [B, 1, S, S]."""
        B, S = frame.shape[0], frame.shape[-1]
        t = (torch.arange(S, device=frame.device, dtype=frame.dtype) + 0.5) / S
        yy, xx = torch.meshgrid(t, t, indexing="ij")
        hh = geom[:, 2].clamp_min(1e-3)[:, None, None]
        dx = ((xx[None] - geom[:, 0, None, None]) / hh).clamp(-4.0, 4.0)
        dy = ((yy[None] - geom[:, 1, None, None]) / hh).clamp(-4.0, 4.0)
        const = geom[:, 3:6, None, None].expand(-1, -1, S, S)
        x = torch.cat([(frame - self.mean) / self.std, alpha, dx[:, None], dy[:, None], const], dim=1)
        f0 = self.stem(x)
        f1 = self.down1(f0)
        f2 = self.down2(f1)
        f3 = self.down3(f2)
        n = f3.shape[-1]
        c = (torch.arange(n, device=frame.device, dtype=frame.dtype) + 0.5) / n
        gy, gx = torch.meshgrid(c, c, indexing="ij")
        px = win[:, 0, None, None] + gx[None] * win[:, 2, None, None]
        py = win[:, 1, None, None] + gy[None] * win[:, 3, None, None]
        where = torch.stack([px * 2.0 - 1.0, py * 2.0 - 1.0], dim=-1)
        scene = F.grid_sample(ctx.to(frame.dtype), where, mode="bilinear", padding_mode="border", align_corners=False)
        z = self.fuse(torch.cat([f3, scene], dim=1))
        z = self.mix(z.flatten(2).transpose(1, 2) + self.pos_b).transpose(1, 2).reshape(B, self.dim, n, n)
        u = self.up2(torch.cat([F.interpolate(z, size=f2.shape[-2:], mode="bilinear", align_corners=False), f2], dim=1))
        u = self.up1(torch.cat([F.interpolate(u, size=f1.shape[-2:], mode="bilinear", align_corners=False), f1], dim=1))
        u = self.up0(torch.cat([F.interpolate(u, size=f0.shape[-2:], mode="bilinear", align_corners=False), f0], dim=1))
        return self.out(u)


def load(path, device="cpu"):
    blob = torch.load(path, map_location="cpu", weights_only=True)
    head = OccHead(**blob["config"])
    head.load_state_dict(blob["state"])
    return head.to(device).eval(), blob.get("extra", {})


# ---------------------------------------------------------------- ours: loading, the page's maps, the scene maps
# Model pixels: continuous coordinates (x right, y down) of the 16:9 picture at 1280 x 720, as the head was trained on.
# Page pixels: the background picture the page draws. Tile pixels: the object's 512 x 512 tile, as the page's sheetAt.

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
MW, MH = 1280, 720
TILE = 512
HEAD = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'occ.pt')
# shortcut: on the CPU the real encoder takes tens of seconds per clip, so only map 0 is made and used for every frame;
# the full cache (one map per step_f frames) runs on the GPU. The test sets it to True with a stub encoder.
FULL_CACHE = DEVICE == 'cuda'


@cache  # once per program: live/server.py runs a method's file again on every open
def head():
    return load(HEAD, DEVICE)[0]


@cache
def encoder():
    """V-JEPA 2.1 ViT-B/16, frozen, from where the vjepa_head camera method finds it ($TORCH_HOME, else data/weights/torch)."""
    from camera import vjepa_head
    from camera.vjepa import model
    home = os.environ.get('TORCH_HOME', os.path.join(vjepa_head.HERE, '..', '..', 'data', 'weights', 'torch'))
    code, ckpt = os.path.join(home, 'vjepa2'), os.path.join(home, 'hub', 'checkpoints', vjepa_head.CKPT)
    if not (os.path.isdir(code) and os.path.isfile(ckpt)):
        raise RuntimeError(f'V-JEPA code or checkpoint missing: need {code} and {ckpt} ($TORCH_HOME, else data/weights/torch)')
    return model.load_encoder(code, ckpt, DEVICE)


def sync():
    """Waits for the GPU, so a timing covers its work."""
    if DEVICE == 'cuda':
        torch.cuda.synchronize()


def view(w, h):
    """(vx0, vy0, kx, ky): the 16:9 part of a w x h page picture the model sees and its two scales to model pixels."""
    from camera.vjepa_head import model_view
    x0, y0, wc, hc = model_view(w, h)
    return x0, y0, MW / wc, MH / hc


def page_to_model(p, v):
    return torch.stack([(p[..., 0] - v[0]) * v[2], (p[..., 1] - v[1]) * v[3]], -1)


def model_to_page(m, v):
    return torch.stack([m[..., 0] / v[2] + v[0], m[..., 1] / v[3] + v[1]], -1)


def tile_to_page(t, s):
    """Tile points [..., 2] to page pixels by the page's own projection (web/main.js toScreen) of the card at Z = s['z'].
    s: the page's state (x, z, camera, tile_foot, ppm)."""
    c, th = s['camera'], math.radians(s['camera']['theta_deg'])
    X = s['x'] + (t[..., 0] - s['tile_foot'][0]) / s['ppm']
    Y = (s['tile_foot'][1] - t[..., 1]) / s['ppm']
    yc = (c['h'] - Y) * math.cos(th) - s['z'] * math.sin(th)
    zc = (c['h'] - Y) * math.sin(th) + s['z'] * math.cos(th)
    return torch.stack([c['cx'] + c['f'] * X / zc, c['cy'] + c['f'] * yc / zc], -1)


def page_to_tile(p, s):
    """Page pixels [..., 2] to tile points: the shader's ray through the pixel meets the card plane Z = s['z']."""
    c, th = s['camera'], math.radians(s['camera']['theta_deg'])
    px, q = (p[..., 0] - c['cx']) / c['f'], (p[..., 1] - c['cy']) / c['f']
    down, fwd = q * math.cos(th) + math.sin(th), math.cos(th) - q * math.sin(th)
    t = s['z'] / fwd
    a, y = t * px - s['x'], c['h'] - t * down
    return torch.stack([s['tile_foot'][0] + a * s['ppm'], s['tile_foot'][1] - y * s['ppm']], -1)


def sample_tile(alpha, t, foot_y):
    """The tile's alpha [512, 512] at tile points t [..., 2] as the page's sheetAt reads it: bilinear, zero outside the tile
    and below the foot (y < 0 on the card)."""
    inside = (t >= 0).all(-1) & (t <= TILE).all(-1) & (t[..., 1] <= foot_y)
    g = t.clamp(0.5, TILE - 0.5) / TILE * 2 - 1
    out = F.grid_sample(alpha[None, None].float(), g.reshape(1, -1, 1, 2).float(), mode='bilinear', align_corners=False)
    return out.reshape(t.shape[:-1]) * inside


def resize(x, s):
    """x [S, S] to [s, s] with the head's antialiased bilinear filter (crop and paste)."""
    if x.shape[-1] == s:
        return x
    return F.interpolate(x[None, None].float(), size=(s, s), mode='bilinear', antialias=True, align_corners=False)[0, 0]


def alpha_window(win, to_tile, alpha, foot_y):
    """The object's alpha in the window [SIZE, SIZE]: the window's pixel centres, clamped to the picture (the edge repeat of
    crop), to tile points by to_tile, sampled, then resized as crop does."""
    x0, y0, s = win
    r = torch.arange(s, device=alpha.device, dtype=torch.float64) + 0.5
    m = torch.stack(torch.meshgrid(y0 + r, x0 + r, indexing='ij')[::-1], -1)
    m = torch.stack([m[..., 0].clamp(0.5, MW - 0.5), m[..., 1].clamp(0.5, MH - 0.5)], -1)
    # shortcut: when the view's scales kx, ky are not 1 the alpha is point-sampled at model pixel centres instead of resized
    # with the picture; identity for every background today.
    return resize(sample_tile(alpha, to_tile(m), foot_y), SIZE)


def vis_to_tile(vis, win, m):
    """The window's visibility [SIZE, SIZE] back onto the tile, at the tile pixels' model points m [512, 512, 2], as the
    head's paste: resized to the window, clamped, 1 outside the window."""
    x0, y0, s = win
    v = resize(vis, s).clamp(0, 1)
    w = (m - m.new_tensor([x0, y0])) / s  # 0..1 inside the window
    out = F.grid_sample(v[None, None], (w * 2 - 1).float()[None], mode='bilinear', padding_mode='border', align_corners=False)[0, 0]
    return torch.where(((w >= 0) & (w < 1)).all(-1), out, 1.0)


def step_of(fps):
    """Frames between kept frames: the same time span per clip as the head's training (every 8th frame at 30 fps)."""
    return max(1, round(fps / 3.75))


def clip_frames(j, n, step):
    """Map j's 16 frames, oldest first: the clip ending at frame step * j, wrapping round the loop (a steady loop)."""
    e = step * j
    return [(e - step * (15 - k)) % n for k in range(16)]


def map_index(i, n, step):
    return (i % n) // step


def scene_map(frames, numbers):
    """The head's scene map [128, 24, 42] of one clip: frames uint8 [N, 480, 840, 3] (the encoder's decode), numbers its 16."""
    from camera.vjepa import model
    tokens, _ = model.encode(encoder(), frames[numbers], DEVICE, pool=False)
    with torch.no_grad():
        return head().context(tokens.to(DEVICE))[0]


def scene_maps(frames, step):
    """Every map of the loop (FULL_CACHE), else only map 0: [maps, 128, 24, 42] on DEVICE."""
    n = len(frames)
    count = -(-n // step) if FULL_CACHE else 1
    return torch.stack([scene_map(frames, clip_frames(j, n, step)) for j in range(count)])


def placements(alpha):
    """Per frame of uint8 alpha [N, H, W] on the GPU, placement()'s box and foot (alpha > 127): [N, 6] x0, y0, x1, y1, u, v
    as float64 on the CPU (one copy down); NaN for an empty frame."""
    m = alpha > 127
    n, H, W = m.shape
    rows, cols = m.any(2), m.any(1)
    ar = lambda k: torch.arange(k, device=m.device)
    x0 = torch.where(cols, ar(W), W).min(1).values
    x1 = torch.where(cols, ar(W), -1).max(1).values + 1
    y0 = torch.where(rows, ar(H), H).min(1).values
    y1 = torch.where(rows, ar(H), -1).max(1).values + 1
    count = m.sum((1, 2)).double()
    u = (m.sum(1).double() * ar(W).double()).sum(1) / count + 0.5
    out = torch.stack([x0.double(), y0.double(), x1.double(), y1.double(), u, y1.double()], 1)
    return torch.where(count[:, None] > 0, out, torch.nan).cpu()
