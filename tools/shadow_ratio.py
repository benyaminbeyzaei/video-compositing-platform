"""Measures how dark the reference shadow is: the mean reference / background ratio per colour channel
over pixels near the feet where every channel is clearly darker, leaving out the object itself: its alpha from object/,
scaled to the frame and placed at the foot pixel (a dark animal would otherwise count as shadow).
Usage: shadow_ratio.py <clip folder> <frame> [frame ...] > web/clips/<clip>.json
Prints each frame's ratios to stderr and their mean as {"shadow": [r, g, b]} to stdout."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def shadow_ratio(ref, bg, foot, head, obj=None):
    """ref, bg: HxWx3 float arrays; foot, head: (u, v) pixels; obj: HxW bool, True on the object.
    Returns the three channel ratios."""
    size = foot[1] - head[1]  # object height in pixels
    v0, v1 = int(foot[1] - size / 4), int(foot[1] + size / 4)
    u0, u1 = int(foot[0] - 2 * size), int(foot[0] + 2 * size)
    r = ref[max(v0, 0):v1, max(u0, 0):u1] / np.maximum(bg[max(v0, 0):v1, max(u0, 0):u1], 1)
    shadow = (r.mean(axis=2) < 0.8) & (r.max(axis=2) < 0.9)
    if obj is not None:
        shadow &= ~obj[max(v0, 0):v1, max(u0, 0):u1]
    print(f'{shadow.sum()} shadow pixels', file=sys.stderr)
    if shadow.sum() < 50:
        raise SystemExit(f'only {shadow.sum()} shadow pixels found')
    return r[shadow].mean(axis=0)


def object_mask(tile_png, tile, height, foot, head, shape, size_filter=ImageFilter.MaxFilter(7), level=0):
    """The object's alpha tile scaled so `height` metres match foot - head (track.json puts the head one object
    height above the foot), its foot pixel on `foot`, grown by 3 px (or changed by `size_filter`), alpha above `level`."""
    s = (foot[1] - head[1]) / (height * tile['px_per_m'])
    alpha = Image.open(tile_png).getchannel('A')
    alpha = alpha.resize((round(alpha.width * s), round(alpha.height * s)), Image.BILINEAR)
    canvas = Image.new('L', (shape[1], shape[0]))
    canvas.paste(alpha, (round(foot[0] - tile['foot'][0] * s), round(foot[1] - tile['foot'][1] * s)))
    return np.asarray(canvas.filter(size_filter)) > level


def load(path):
    return np.asarray(Image.open(path).convert('RGB'), dtype=float)


if __name__ == '__main__':
    clip, frames = Path(sys.argv[1]), [int(i) for i in sys.argv[2:]]
    track = json.load(open(clip / 'track.json'))['frames']
    info = json.load(open(clip / 'clip.json'))
    ratios = []
    for i in frames:
        name, (foot, head) = f'{i:04d}.png', (track[i]['foot'], track[i]['head'])
        ref = load(clip / 'reference' / name)
        obj = object_mask(clip / 'object' / f'{i % info["loop"]:04d}.png', info['tile'], info['object_height'],
                          foot, head, ref.shape)
        ratios.append(shadow_ratio(ref, load(clip / 'background' / name), foot, head, obj))
        print(i, ' '.join(f'{x:.3f}' for x in ratios[-1]), file=sys.stderr)
    print(json.dumps({'shadow': [round(float(x), 3) for x in np.mean(ratios, axis=0)]}))
