"""Encoder features of background videos at full grid resolution, for the heads that
need to know where things are in the picture (step 3, the occlusion mask).

Clips of the video (16 frames at every 8th frame, 384 x 672) go through the frozen
V-JEPA 2.1 ViT-B encoder as video. The features are averaged over time and over the
clips: one feature per 16 px block, 24 x 42 of them, float16. The camera is taken to be
static. Runs in its own interpreter with -I because it imports the downloaded encoder
code:

    python -I vj_tokens.py REPO CKPT --manifest MANIFEST --out DIR [--windows 2] [--limit N]
        writes DIR/tokens.npy [views, 24 * 42, 768] and DIR/tokens.json
    python -I vj_tokens.py REPO CKPT --video VIDEO --out FILE.npy [--windows 2]
        writes FILE.npy [24 * 42, 768] and prints one line of JSON

--encoder stub replaces the encoder by a fixed random projection (no checkpoint, runs on
the CPU): for testing the plumbing only.
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.append(ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import vj_numbers as VN  # noqa: E402
import vj_views as V  # noqa: E402
from compositor import camhead as CH  # noqa: E402

CELLS = (V.INPUT[0] // 16) * (V.INPUT[1] // 16)


def tokens_of(enc, frames, size_wh, windows, clip_frames, device):
    """Features of one video's sampled frames [n, BASE rows, BASE cols, 3]: [CELLS, 768]."""
    starts = V.window_starts(len(frames), clip_frames, windows)
    grid = CH.sampling_grid(np.eye(3), (V.BASE[1], V.BASE[0]), size_wh, V.INPUT)
    total = None
    for s in starts:
        clip = torch.from_numpy(V.clip(frames, s, clip_frames).copy())[None]
        out = V.encode(enc, clip, grid[None], device, pool=False)[0]
        total = out if total is None else total + out
    return (total / len(starts)).cpu().numpy().astype(np.float16)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("repo")
    ap.add_argument("ckpt")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--video", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--windows", type=int, default=2, help="clips per video, spread over it")
    ap.add_argument("--clip-frames", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="only the first N views of the manifest")
    ap.add_argument("--encoder", default="real", choices=("real", "stub"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if (a.manifest is None) == (a.video is None):
        ap.error("give either --manifest or --video")
    t0 = time.time()
    enc = V.load_encoder(a.encoder, a.repo, a.ckpt, a.device)
    if a.video:
        w, h, n = VN.probe(a.video)
        if abs(w / float(h) - 16.0 / 9.0) > 0.02:
            raise SystemExit("the heads were trained on 16:9 pictures; this video is %d x %d" % (w, h))
        frames = V.decode(a.video, V.sampled_frames(n))
        if frames is None:
            raise SystemExit("could not read frames from %s" % a.video)
        np.save(a.out, tokens_of(enc, frames, (float(w), float(h)), a.windows, a.clip_frames, a.device))
        print(
            json.dumps(
                dict(width=w, height=h, frames=n, windows=a.windows, cells=CELLS, seconds=round(time.time() - t0, 2))
            )
        )
        return
    with open(a.manifest) as f:
        views = json.load(f)["views"]
    if a.limit:
        views = views[: a.limit]
    os.makedirs(a.out, exist_ok=True)
    feats = np.lib.format.open_memmap(
        os.path.join(a.out, "tokens.npy"), mode="w+", dtype=np.float16, shape=(len(views), CELLS, 768)
    )
    ok, failed = [], []

    def left_out(v):
        """Views nothing is trained or tested on: a flagged label, or the unused strip of the split."""
        return bool(v.get("flags")) or v.get("split") == "buffer"

    def job(v):
        return None if left_out(v) else V.decode(v["video"], V.sampled_frames(v["n"]))

    with ThreadPoolExecutor(4) as pool:
        for vi, (v, frames) in enumerate(zip(views, V.ahead(pool, job, views))):
            if vi % 50 == 0:
                print("  view %d of %d  (%.0f s)" % (vi, len(views), time.time() - t0), flush=True)
            if left_out(v):
                ok.append(False)
                continue
            try:
                if frames is None:
                    raise RuntimeError("could not read the video")
                feats[vi] = tokens_of(enc, frames, (float(v["W"]), float(v["H"])), a.windows, a.clip_frames, a.device)
                ok.append(True)
            except Exception as e:  # one bad view must not end the run
                ok.append(False)
                failed.append([v["id"], "%s: %s" % (type(e).__name__, e)])
                print("  failed %s: %s" % (v["id"], failed[-1][1]), flush=True)
    feats.flush()
    with open(os.path.join(a.out, "tokens.json"), "w") as f:
        json.dump(
            dict(
                ids=[v["id"] for v in views],
                ok=ok,
                failed=failed,
                windows=a.windows,
                clip_frames=a.clip_frames,
                encoder=a.encoder,
                input=list(V.INPUT),
                grid=[V.INPUT[0] // 16, V.INPUT[1] // 16],
            ),
            f,
        )
    print(
        "views %d, read %d, left out %d, failures %d, %.0f s"
        % (len(views), sum(ok), len(views) - sum(ok) - len(failed), len(failed), time.time() - t0),
        flush=True,
    )


if __name__ == "__main__":
    main()
