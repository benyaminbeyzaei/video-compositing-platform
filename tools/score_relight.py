"""Scores the background relighting (web/README.md, The user's light) against rendered truth and prints a markdown table.

Each test takes one background picture, turns the light on the page to another still's sun, and compares the page's
picture with that still (mean absolute colour difference 0-255, as tools/measure.py computes it), next to "do nothing"
(the page's unrelit picture against the same still; both come through the page's video, so its encoding error is in
both). Whole picture, and over the pixels that change (8 x 8 blocks whose mean change is above 8) between the rendered
input and the rendered truth: the shadows and shading that moved.
- lawn-sunmove-v1: frame 0 relit to the sun of frames 50, 100, 149 (the sun turns 60 deg over 150 frames).
- park-sunturn-v1: park-v1's background (the same scene as still 0) relit to the suns of stills 1 to 4 (15 deg apart),
  with ?gbuffer=exact and estimated; and with the fox standing at its frame-51 place, against reference/ (--fox).
The server must already run (web/README.md). Captures go to data/out/relight/, made anew on every run.
--bg: another background with park-v1's picture and gbuffer/ (prep/README.md, Depth for occlusion) for the park rows.
Usage: .venv/bin/python tools/score_relight.py [--port 8000] [--fox] [--bg park-v1]"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

CLIPS = Path("data/clips")


def load(path):
    return np.asarray(Image.open(path).convert("RGB")).astype(np.int16)


def capture(name, query, frame, port, track=None):
    out = Path(f"data/out/relight/{name}/{frame:04d}.png")
    subprocess.run(["node", "tools/capture.mjs", f"relight/{name}", "--query", query, "--frames", str(frame),
                    "--port", str(port)] + (["--track", str(track)] if track else []), check=True,
                   stdout=subprocess.DEVNULL)
    return load(out)


def changed(a, b):
    """Pixels in 8 x 8 blocks whose mean change between a and b is above 8 (render noise in the grass drops out)."""
    d = np.abs(a - b).max(-1)
    h, w = d.shape[0] // 8 * 8, d.shape[1] // 8 * 8
    blocks = d[:h, :w].reshape(h // 8, 8, w // 8, 8).mean((1, 3)) > 8
    m = np.zeros(d.shape, bool)
    m[:h, :w] = np.repeat(np.repeat(blocks, 8, 0), 8, 1)
    return m


def row(label, before, page, truth, truth0):
    m = changed(truth0, truth)
    err = lambda x, m=np.ones(m.shape, bool): float(np.abs(x[m] - truth[m]).mean())
    return f"| {label} | {err(page):.3f} | {err(before):.3f} | {err(page, m):.3f} | {err(before, m):.3f} | {100 * m.mean():.1f} % |"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", default=8000, type=int)
    p.add_argument("--fox", action="store_true", help="also park-sunturn-v1 with the fox against reference/")
    p.add_argument("--bg", default="park-v1", help="the background for the park rows")
    a = p.parse_args()
    print("| test | relit, whole | do nothing, whole | relit, changed | do nothing, changed | changed share |")
    print("|---|---|---|---|---|---|")
    sm = CLIPS / "lawn-sunmove-v1"
    before = capture("sunmove-0", "obj=lawn-sunmove-v1&bg=lawn-sunmove-v1&noobject=1&light=off", 0, a.port)
    for k in (50, 100, 149):
        turn = 60 * k / 149
        page = capture(f"sunmove-{k}", f"obj=lawn-sunmove-v1&bg=lawn-sunmove-v1&noobject=1&light=off&turn={turn:.1f},0", 0,
                       a.port)
        print(row(f"lawn-sunmove-v1 frame 0 to {k} ({turn:.1f} deg), estimated", before, page,
                  load(sm / f"background/{k:04d}.png"), load(sm / "background/0000.png")))
    st = CLIPS / "park-sunturn-v1"
    tag = "" if a.bg == "park-v1" else f"{a.bg}-"  # keeps the default run's captures
    for kind in ("exact", "estimated"):
        before = capture(f"{tag}park-{kind}-0", f"obj=park-v1&bg={a.bg}&noobject=1&gbuffer={kind}", 0, a.port)
        for k in range(1, 5):
            page = capture(f"{tag}park-{kind}-{k}", f"obj=park-v1&bg={a.bg}&noobject=1&gbuffer={kind}&turn={15 * k},0", 0,
                           a.port)
            print(row(f"park-sunturn-v1 still 0 to {k} ({15 * k} deg), {kind}", before, page,
                      load(st / f"background/{k:04d}.png"), load(st / "background/0000.png")))
    if a.fox:  # park-v1's background with the fox at its frame-51 place; page frame k shows object pose k, as still k
        walk = Path("data/out/relight/fox-walk.json")
        walk.parent.mkdir(parents=True, exist_ok=True)
        f51 = json.loads((CLIPS / "park-v1/track.json").read_text())["frames"][51]
        walk.write_text(json.dumps({"frames": [{"x": f51["x"], "z": f51["z"]}] * 150}))
        for kind in ("exact", "estimated"):
            q = f"obj=park-v1&bg=park-v1&gbuffer={kind}"
            for k in range(1, 5):
                before = capture(f"fox-{kind}-unturned-{k}", q, k, a.port, walk)
                page = capture(f"fox-{kind}-{k}", f"{q}&turn={15 * k},0", k, a.port, walk)
                print(row(f"park-sunturn-v1 with the fox, still {k}, {kind}", before, page,
                          load(st / f"reference/{k:04d}.png"), load(st / "reference/0000.png")))

if __name__ == "__main__":
    main()
