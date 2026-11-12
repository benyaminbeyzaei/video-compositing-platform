"""Measures how dark the reference shadow is: the mean reference / background ratio per colour channel
over pixels near the feet where every channel is clearly darker (the colourful object is brighter in some channel).
Usage: shadow_ratio.py <clip folder> <frame> [frame ...] > web/clips/<clip>.json
Prints each frame's ratios to stderr and their mean as {"shadow": [r, g, b]} to stdout."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def shadow_ratio(ref, bg, foot, head):
    """ref, bg: HxWx3 float arrays; foot, head: (u, v) pixels. Returns the three channel ratios."""
    size = foot[1] - head[1]  # object height in pixels
    v0, v1 = int(foot[1] - size / 4), int(foot[1] + size / 4)
    u0, u1 = int(foot[0] - 2 * size), int(foot[0] + 2 * size)
    r = ref[max(v0, 0):v1, max(u0, 0):u1] / np.maximum(bg[max(v0, 0):v1, max(u0, 0):u1], 1)
    shadow = (r.mean(axis=2) < 0.8) & (r.max(axis=2) < 0.9)
    if shadow.sum() < 50:
        raise SystemExit(f'only {shadow.sum()} shadow pixels found')
    return r[shadow].mean(axis=0)


def load(path):
    return np.asarray(Image.open(path).convert('RGB'), dtype=float)


if __name__ == '__main__':
    clip, frames = Path(sys.argv[1]), [int(i) for i in sys.argv[2:]]
    track = json.load(open(clip / 'track.json'))['frames']
    ratios = []
    for i in frames:
        name = f'{i:04d}.png'
        ratios.append(shadow_ratio(load(clip / 'reference' / name), load(clip / 'background' / name),
                                   track[i]['foot'], track[i]['head']))
        print(i, ' '.join(f'{x:.3f}' for x in ratios[-1]), file=sys.stderr)
    print(json.dumps({'shadow': [round(float(x), 3) for x in np.mean(ratios, axis=0)]}))
