"""Step 3: the head that says which pixels of the placed object the background hides.

Run-time inputs are the background video and the object's alpha after step 1, nothing
else (docs/compositor_plan.md, sections 2 and 5). The head is given

  - the features of the frozen V-JEPA 2.1 encoder for the background clip, one per
    16 px block (computed once per clip, compositor/vjepa/vj_tokens.py);
  - a square window of the current background frame around the placed object;
  - the object's complete alpha in that window, and where its foot stands;

and returns, for every pixel of the window, how visible an object standing there is: 1
where nothing of the background is in front of it, 0 where the background hides it.
The features say what the scene is. The window of the frame supplies the edges, which
the features cannot (one per 16 px block of a 384 x 672 picture).

The placement is the query: the scene map made from the features is read out at the
window, and the frame branch is told where each pixel lies relative to the foot.

Only torch and numpy are needed here. The encoder itself is never imported.
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .camhead import position_code

SIZE = 192  # side of the window the head works on, pixels
GRID = (24, 42)  # encoder features of a 384 x 672 picture, one per 16 px block
MIN_SIDE = 96  # smallest window in output pixels
SIDE = 1.6  # window side in units of the object's larger extent
FOOT_AT = 0.72  # row of the foot in the window, from its top, in window sides
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


# ---------------------------------------------------------------- the window


def placement(mask):
    """Box (x0, y0, x1, y1) and foot (u, v) of a complete mask [H, W] (numpy bool), in
    continuous pixel coordinates: the foot is the bottom edge at the mean column, the
    anchor of step 1 (overlay.foot_anchor). None for an empty mask."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None
    box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    return box, (float(xs.mean()) + 0.5, float(box[3]))


def window(box, foot, side=SIDE, shift=(0.0, 0.0)):
    """The square window of the picture the head looks at for an object with this box and
    foot: (x0, y0, side) in whole pixels. It holds the object with a margin and the
    ground in front of its foot. side and shift (in window sides) vary it for training."""
    s = int(round(max(MIN_SIDE, side * max(box[2] - box[0], box[3] - box[1]))))
    x0 = int(round(0.5 * (box[0] + box[2]) - 0.5 * s + shift[0] * s))
    y0 = int(round(foot[1] - FOOT_AT * s + shift[1] * s))
    return x0, y0, s


def geometry(win, box, foot, picture_hw):
    """What the head is told about the placement, float32 [6]: the foot's place in the
    window (x, y, in window sides), the object's height in window sides, the foot's place
    in the picture (x in widths, y in heights), the log of the object's height in
    picture heights."""
    x0, y0, s = win
    H, W = picture_hw
    h = max(1.0, float(box[3] - box[1]))
    return np.array(
        [(foot[0] - x0) / s, (foot[1] - y0) / s, h / s, foot[0] / W, foot[1] / H, math.log(h / H)], dtype=np.float32
    )


def window_in_picture(win, picture_hw):
    """The window as (x0, y0, width, height) in picture widths and heights, float32 [4]."""
    x0, y0, s = win
    H, W = picture_hw
    return np.array([x0 / W, y0 / H, s / W, s / H], dtype=np.float32)


def crop(img, win, size=SIZE):
    """The window of a picture tensor [..., H, W] as float [..., size, size]. Pixels
    outside the picture repeat its edge. One anti-aliasing bilinear filter serves both
    shrinking and enlarging."""
    x0, y0, s = win
    H, W = img.shape[-2:]
    ys = torch.arange(y0, y0 + s, device=img.device).clamp_(0, H - 1)
    xs = torch.arange(x0, x0 + s, device=img.device).clamp_(0, W - 1)
    patch = img[..., ys[:, None], xs[None, :]].float()
    if s == size:
        return patch
    lead = patch.shape[:-2]
    out = F.interpolate(
        patch.reshape(-1, 1, s, s), size=(size, size), mode="bilinear", antialias=True, align_corners=False
    )
    return out.reshape(*lead, size, size)


def paste(vis, win, picture_hw):
    """Visibility on the window [size, size] -> on the picture [H, W]; 1 (visible)
    outside the window."""
    x0, y0, s = win
    H, W = picture_hw
    if s != vis.shape[-1]:
        vis = F.interpolate(vis[None, None].float(), size=(s, s), mode="bilinear", antialias=True, align_corners=False)[
            0, 0
        ]
    out = torch.ones(H, W, dtype=vis.dtype, device=vis.device)
    ya, yb, xa, xb = max(0, y0), min(H, y0 + s), max(0, x0), min(W, x0 + s)
    if ya < yb and xa < xb:
        out[ya:yb, xa:xb] = vis[ya - y0 : yb - y0, xa - x0 : xb - x0].clamp(0.0, 1.0)
    return out


# ---------------------------------------------------------------- the head


def _conv(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1), nn.GroupNorm(8, cout), nn.SiLU())


class OccHead(nn.Module):
    """Encoder features of the background clip, a window of the current frame and the
    object's alpha in it -> logits of "the object is visible here" on the window."""

    def __init__(
        self,
        dim_in=768,
        dim=128,
        depth=2,
        heads=4,
        grid=GRID,
        widths=(32, 64, 96),
        size=SIZE,
        dropout=0.1,
        precomputed_context=False,
        feature_only=False,
    ):
        super().__init__()
        self.grid, self.size, self.dim = tuple(grid), size, dim
        c1, c2, c3 = widths
        # the scene map: the encoder's features, mixed over the whole picture
        if not precomputed_context:
            self.norm = nn.LayerNorm(dim_in)
            self.proj = nn.Linear(dim_in, dim)
            self.register_buffer("pos", position_code(grid[0], grid[1], dim))
            layer = nn.TransformerEncoderLayer(dim, heads, 2 * dim, dropout, batch_first=True, norm_first=True)
            self.blocks = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        # the frame branch: colour (3), alpha (1), where the pixel lies relative to the foot (2), the placement (3)
        self.feature_only = feature_only
        self.stem = nn.Sequential(_conv(6 if feature_only else 9, c1), _conv(c1, c1))
        self.down1 = nn.Sequential(_conv(c1, c2, 2), _conv(c2, c2))
        self.down2 = nn.Sequential(_conv(c2, c3, 2), _conv(c3, c3))
        self.down3 = nn.Sequential(_conv(c3, dim, 2), _conv(dim, dim))
        # both meet at an eighth of the window, where every cell can look at every other
        self.fuse = nn.Sequential(_conv(2 * dim, dim), _conv(dim, dim))
        self.register_buffer("pos_b", position_code(size // 8, size // 8, dim))
        self.mix = nn.TransformerEncoderLayer(dim, heads, 2 * dim, dropout, batch_first=True, norm_first=True)
        self.up2 = nn.Sequential(_conv(dim + c3, c3), _conv(c3, c3))
        self.up1 = nn.Sequential(_conv(c3 + c2, c2), _conv(c2, c2))
        self.up0 = nn.Sequential(_conv(c2 + c1, c1), _conv(c1, c1))
        self.out = nn.Conv2d(c1, 1, 1)
        nn.init.constant_(self.out.bias, 2.0)  # most pixels are visible
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))
        self.config = dict(
            dim_in=dim_in,
            dim=dim,
            depth=depth,
            heads=heads,
            grid=list(grid),
            widths=list(widths),
            size=size,
            dropout=dropout,
        )
        if precomputed_context:
            self.config["precomputed_context"] = True
        if feature_only:
            self.config["feature_only"] = True

    def context(self, tokens):
        """Encoder features [B, rows * cols, dim_in] -> the scene map [B, dim, rows, cols].
        It does not depend on the placement: once per background clip."""
        x = self.proj(self.norm(tokens.to(self.proj.weight.dtype))) + self.pos
        x = self.blocks(x)
        return x.transpose(1, 2).reshape(x.shape[0], self.dim, self.grid[0], self.grid[1])

    def forward(self, ctx, frame, alpha, geom, win):
        """ctx    [B, dim, rows, cols] from context()
        frame  [B, 3, S, S] background colour in 0..1, or None in feature-only mode
        alpha  [B, 1, S, S], the object's complete alpha in the window, 0..1
        geom   [B, 6] from geometry()
        win    [B, 4] from window_in_picture()
        Returns logits [B, 1, S, S]."""
        if self.feature_only != (frame is None):
            raise ValueError("Occlusion crop inputs must match the checkpoint RGB mode")
        B, S = alpha.shape[0], alpha.shape[-1]
        t = (torch.arange(S, device=alpha.device, dtype=alpha.dtype) + 0.5) / S
        yy, xx = torch.meshgrid(t, t, indexing="ij")
        hh = geom[:, 2].clamp_min(1e-3)[:, None, None]
        dx = ((xx[None] - geom[:, 0, None, None]) / hh).clamp(-4.0, 4.0)
        dy = ((yy[None] - geom[:, 1, None, None]) / hh).clamp(-4.0, 4.0)
        const = geom[:, 3:6, None, None].expand(-1, -1, S, S)
        fields = [alpha, dx[:, None], dy[:, None], const]
        if frame is not None:
            fields.insert(0, (frame - self.mean) / self.std)
        x = torch.cat(fields, dim=1)
        f0 = self.stem(x)
        f1 = self.down1(f0)
        f2 = self.down2(f1)
        f3 = self.down3(f2)
        n = f3.shape[-1]
        c = (torch.arange(n, device=alpha.device, dtype=alpha.dtype) + 0.5) / n
        gy, gx = torch.meshgrid(c, c, indexing="ij")
        px = win[:, 0, None, None] + gx[None] * win[:, 2, None, None]
        py = win[:, 1, None, None] + gy[None] * win[:, 3, None, None]
        where = torch.stack([px * 2.0 - 1.0, py * 2.0 - 1.0], dim=-1)
        scene = F.grid_sample(ctx.to(alpha.dtype), where, mode="bilinear", padding_mode="border", align_corners=False)
        z = self.fuse(torch.cat([f3, scene], dim=1))
        z = self.mix(z.flatten(2).transpose(1, 2) + self.pos_b).transpose(1, 2).reshape(B, self.dim, n, n)
        u = self.up2(torch.cat([F.interpolate(z, size=f2.shape[-2:], mode="bilinear", align_corners=False), f2], dim=1))
        u = self.up1(torch.cat([F.interpolate(u, size=f1.shape[-2:], mode="bilinear", align_corners=False), f1], dim=1))
        u = self.up0(torch.cat([F.interpolate(u, size=f0.shape[-2:], mode="bilinear", align_corners=False), f0], dim=1))
        return self.out(u)


def loss(logits, target, weight):
    """Cross entropy between the predicted and the stored visibility where the label is
    known (weight), averaged per sample so that a small object counts as much as a large
    one."""
    each = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    per = (each * weight).flatten(1).sum(dim=1) / weight.flatten(1).sum(dim=1).clamp_min(1.0)
    return per.mean()


def save(head, path, extra=None):
    torch.save(dict(config=head.config, state=head.state_dict(), extra=extra or {}), path)


def load(path, device="cpu"):
    blob = torch.load(path, map_location="cpu", weights_only=True)
    head = OccHead(**blob["config"])
    head.load_state_dict(blob["state"])
    return head.to(device).eval(), blob.get("extra", {})
