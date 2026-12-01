"""Features of the camera views the head of the four numbers learns from.

For every view of the manifest: clips of its background video, 16 frames at every 8th
frame (about 4 a second, as V-JEPA was trained), each drawn plain and in several turned,
rolled, zoomed and mirrored versions (compositor/camhead.py), run through the frozen
V-JEPA 2.1 ViT-B encoder as video, averaged over time, pooled to the head's grid and
stored with the four target values of each drawn view.

Runs in its own interpreter with -I because it imports the downloaded encoder code:

    python -I vj_views.py REPO CKPT MANIFEST OUT_DIR [--windows 4] [--aug 8] [--limit N]

Writes OUT_DIR/features.npy (float16 [samples, grid cells, 768]) and OUT_DIR/samples.json.
--clip-frames 1 feeds single frames through the encoder's image path instead (cheaper,
for comparison). --encoder stub replaces the encoder by a fixed random projection (no
checkpoint, runs on the CPU): for testing the plumbing only.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.append(ROOT)  # our own package, appended so that it cannot shadow anything

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from compositor import camhead as CH  # noqa: E402
from compositor import ground as G  # noqa: E402

BASE = (480, 840)  # stored picture (rows, columns): a quarter more than the encoder's, room to zoom
INPUT = (384, 672)  # the encoder's picture: 24 x 42 blocks of 16 px
STEP = 8  # every 8th frame of a 30-a-second video: 3.75 frames a second
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def sampled_frames(n, step=STEP):
    """Indices of the frames a clip is cut from: every step-th frame of the video."""
    return list(range(0, n, step))


def window_starts(count, length, windows):
    """Start positions (in sampled frames) of `windows` clips of `length` sampled frames,
    spread evenly over `count` sampled frames."""
    last = max(0, count - length)
    if windows <= 1 or last == 0:
        return [last // 2]
    return [int(round(last * i / float(windows - 1))) for i in range(windows)]


def decode(path, indices):
    """The frames at the given indices as uint8 [len, BASE rows, BASE columns, 3] (R, G, B)."""
    want = sorted(set(indices))
    sel = "+".join("eq(n\\,%d)" % k for k in want)
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-i",
        path,
        "-vf",
        "select=%s,scale=%d:%d:flags=area" % (sel, BASE[1], BASE[0]),
        "-vsync",
        "0",
        "-frames:v",
        str(len(want)),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    buf = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True).stdout
    if len(buf) != len(want) * BASE[0] * BASE[1] * 3:
        return None
    arr = np.frombuffer(buf, np.uint8).reshape(len(want), BASE[0], BASE[1], 3)
    pos = {k: i for i, k in enumerate(want)}
    return arr[[pos[k] for k in indices]]


def ahead(pool, fn, items, depth=6):
    """Results of fn over items in order, with at most `depth` of them decoded ahead
    (a decoded video is tens of megabytes; all of them at once would not fit)."""
    from collections import deque

    pending = deque()
    for x in items:
        pending.append(pool.submit(fn, x))
        if len(pending) >= depth:
            yield pending.popleft().result()
    while pending:
        yield pending.popleft().result()


def clip(frames, start, length):
    """`length` consecutive sampled frames from `start`; a video that is too short holds
    its last frame."""
    idx = np.minimum(np.arange(start, start + length), len(frames) - 1)
    return frames[idx]


class StubEncoder(torch.nn.Module):
    """Stands in for the encoder in tests: one fixed random projection per 16 px block,
    and per pair of frames, as the real encoder has one feature per two frames."""

    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.conv = torch.nn.Conv2d(3, 768, 16, 16, bias=False)
        with torch.no_grad():
            self.conv.weight.copy_(torch.randn(self.conv.weight.shape, generator=g) * 0.05)

    def forward(self, x):  # [B, 3, T, H, W] -> [B, max(1, T // 2) * blocks, 768]
        B, _, T, H, W = x.shape
        if T > 1:
            x = x[:, :, : T // 2 * 2].reshape(B, 3, T // 2, 2, H, W).mean(dim=3)
        t = x.shape[2]
        y = self.conv(x.transpose(1, 2).reshape(B * t, 3, H, W))  # [B * t, 768, rows, cols]
        return y.flatten(2).transpose(1, 2).reshape(B, t * y.shape[2] * y.shape[3], 768)


def load_encoder(kind, repo, ckpt, device):
    if kind == "stub":
        return StubEncoder().to(device).eval()
    import vj_load

    return vj_load.load_encoder(repo, ckpt, device=device)[0]


def encode(enc, clips_u8, grids, device, pool=True):
    """Draw each view from its stored frames and run the encoder.

    clips_u8  uint8 [B, T, rows, cols, 3]: T frames per sample (T = 1: a single image)
    grids     [B, INPUT rows, INPUT cols, 2]: one warp per sample, the same for its frames
    Returns features averaged over time: pooled to the grid of the step 1 head
    [B, grid cells, 768], or with pool=False one per 16 px block [B, 24 * 42, 768].
    """
    B, T = clips_u8.shape[:2]
    x = clips_u8.to(device).reshape(B * T, *clips_u8.shape[2:]).permute(0, 3, 1, 2).float() / 255.0
    g = grids.to(device)[:, None].expand(-1, T, -1, -1, -1).reshape(B * T, *grids.shape[1:])
    x = F.grid_sample(x, g, mode="bilinear", padding_mode="border", align_corners=False)
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    x = ((x - mean) / std).reshape(B, T, 3, INPUT[0], INPUT[1]).transpose(1, 2)  # [B, 3, T, H, W]
    with torch.no_grad(), torch.autocast(device.split(":")[0], dtype=torch.float16, enabled=device.startswith("cuda")):
        tokens = enc(x)
    rows, cols = INPUT[0] // 16, INPUT[1] // 16
    tokens = tokens.float().reshape(B, -1, rows * cols, tokens.shape[-1]).mean(dim=1)  # over time
    return CH.pool_tokens(tokens, rows, cols) if pool else tokens


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("repo")
    ap.add_argument("ckpt")
    ap.add_argument("manifest")
    ap.add_argument("out")
    ap.add_argument("--windows", type=int, default=4, help="plain clips per view, spread over the video")
    ap.add_argument("--aug", type=int, default=8, help="turned and zoomed clips per view")
    ap.add_argument(
        "--clip-frames",
        type=int,
        default=16,
        help="frames per clip; 1 = single images through the encoder's image path",
    )
    ap.add_argument("--limit", type=int, default=None, help="only the first N views")
    ap.add_argument("--batch", type=int, default=4, help="clips per encoder pass")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--encoder", default="real", choices=("real", "stub"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    with open(a.manifest) as f:
        views = json.load(f)["views"]
    if a.limit:
        views = views[: a.limit]
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    enc = load_encoder(a.encoder, a.repo, a.ckpt, a.device)
    T = a.clip_frames
    per_view = a.windows + a.aug
    cells = CH.GRID[0] * CH.GRID[1]
    feats = np.lib.format.open_memmap(
        os.path.join(a.out, "features.npy"), mode="w+", dtype=np.float16, shape=(len(views) * per_view, cells, 768)
    )
    samples, t0, failed = [], time.time(), []

    def job(v):
        return None if v.get("flags") else decode(v["video"], sampled_frames(v["n"]))

    def one_view(vi, v, frames):
        """Samples of one view: features into their rows, records returned."""
        row0 = vi * per_view
        g = G.GroundCamera(*v["numbers"])
        view_wh = (2.0 * g.cx, 2.0 * g.cy)
        starts = window_starts(len(frames), T, a.windows)
        clips, grids, recs = [], [], []
        for k in range(per_view):
            if k < a.windows:  # plain: the view as it is, at one of the spread-out times
                new, back, par, start = g, np.eye(3), dict(pitch=0.0, roll=0.0, zoom=1.0, flip=False), starts[k]
            else:
                new, back, par = CH.sample_augmentation(g, rng)
                start = int(rng.integers(max(1, len(frames) - T + 1)))
            clips.append(torch.from_numpy(clip(frames, start, T).copy()))
            grids.append(CH.sampling_grid(back, (BASE[1], BASE[0]), view_wh, INPUT))
            recs.append(
                dict(
                    view=vi,
                    id=v["id"],
                    ok=True,
                    plain=k < a.windows,
                    start=int(start),
                    y=[float(x) for x in CH.targets(new)],
                    par=par,
                )
            )
        clips, grids = torch.stack(clips), torch.stack(grids)
        for b in range(0, per_view, a.batch):
            out = encode(enc, clips[b : b + a.batch], grids[b : b + a.batch], a.device)
            feats[row0 + b : row0 + b + out.shape[0]] = out.cpu().numpy().astype(np.float16)
        return recs

    skipped = 0
    with ThreadPoolExecutor(4) as pool:
        for vi, (v, frames) in enumerate(zip(views, ahead(pool, job, views))):
            if vi % 25 == 0:
                print("  view %d of %d  (%.0f s)" % (vi, len(views), time.time() - t0), flush=True)
            why = None
            if v.get("flags"):  # its label is not to be trusted: not learned from
                why, skipped = "flagged", skipped + 1
            elif frames is None:
                why = "could not read the video"
            else:
                try:  # one bad view must not end a run of many minutes
                    samples += one_view(vi, v, frames)
                except Exception as e:
                    why = "%s: %s" % (type(e).__name__, e)
            if why is not None:
                samples += [dict(view=vi, id=v["id"], ok=False, why=why) for _ in range(per_view)]
                if why != "flagged":
                    failed.append([v["id"], why])
                    print("  failed %s: %s" % (v["id"], why), flush=True)
    feats.flush()
    with open(os.path.join(a.out, "samples.json"), "w") as f:
        json.dump(
            dict(
                samples=samples,
                per_view=per_view,
                windows=a.windows,
                aug=a.aug,
                clip_frames=T,
                step=STEP,
                grid=list(CH.GRID),
                encoder=a.encoder,
                input=list(INPUT),
                failed=failed,
                skipped=skipped,
            ),
            f,
        )
    print(
        "views %d (%d flagged and skipped), samples %d, failures %d, %.0f s"
        % (len(views), skipped, sum(1 for x in samples if x["ok"]), len(failed), time.time() - t0),
        flush=True,
    )


if __name__ == "__main__":
    main()
