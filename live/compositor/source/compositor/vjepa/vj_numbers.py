"""The four numbers of path B for one background video, from the trained head.

Clips of the video (16 frames at every 8th frame) go through the frozen V-JEPA 2.1 ViT-B
encoder as video and through the head (compositor/camhead.py); the predictions are
averaged over the clips (static camera). Runs in its own interpreter with -I because it
imports the downloaded encoder code:

    python -I vj_numbers.py REPO CKPT HEAD VIDEO [--windows 2]

Prints one line of JSON: the four target values ("y"), the video's size and frame count,
and the spread of the per-clip predictions. Inputs are the video and nothing else.
"""

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.append(ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import vj_views as V  # noqa: E402
from compositor import camhead as CH  # noqa: E402


def probe(path):
    """(width, height, frames) of a video."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_packets",
        "-show_entries",
        "stream=width,height,nb_read_packets",
        "-of",
        "json",
        path,
    ]
    st = json.loads(subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, check=True).stdout)["streams"][0]
    return int(st["width"]), int(st["height"]), int(st["nb_read_packets"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("repo")
    ap.add_argument("ckpt")
    ap.add_argument("head")
    ap.add_argument("video")
    ap.add_argument("--windows", type=int, default=2, help="clips taken from the video, spread over it")
    ap.add_argument(
        "--clip-frames", type=int, default=16, help="frames per clip; must be what the head was trained with"
    )
    ap.add_argument("--encoder", default="real", choices=("real", "stub"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    t0 = time.time()
    w, h, n = probe(a.video)
    if abs(w / float(h) - 16.0 / 9.0) > 0.02:
        raise SystemExit("the head was trained on 16:9 pictures; this video is %d x %d" % (w, h))
    frames = V.decode(a.video, V.sampled_frames(n))
    if frames is None:
        raise SystemExit("could not read frames from %s" % a.video)
    enc = V.load_encoder(a.encoder, a.repo, a.ckpt, a.device)
    head, extra = CH.load(a.head, a.device)
    starts = V.window_starts(len(frames), a.clip_frames, a.windows)
    clips = torch.stack([torch.from_numpy(V.clip(frames, s, a.clip_frames).copy()) for s in starts])
    grid = CH.sampling_grid(np.eye(3), (V.BASE[1], V.BASE[0]), (float(w), float(h)), V.INPUT)
    ys = []
    for b in range(len(starts)):
        feats = V.encode(enc, clips[b : b + 1], grid[None], a.device)
        with torch.no_grad():
            ys.append(head(feats).double().cpu().numpy()[0])
    y = np.array(ys)
    print(
        json.dumps(
            dict(
                y=[float(x) for x in y.mean(axis=0)],
                spread=[float(x) for x in y.std(axis=0)],
                width=w,
                height=h,
                frames=n,
                clips=len(starts),
                clip_frames=a.clip_frames,
                seconds=round(time.time() - t0, 2),
                head=extra,
            )
        )
    )


if __name__ == "__main__":
    main()
