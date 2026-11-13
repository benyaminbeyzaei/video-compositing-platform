"""Estimates the sun's strength per frame from the background video alone and writes <clip>/light_estimated.json
in the shape of light.json. The ground (lower half of the picture) gets brighter or darker with the light: its mean
colour divided by frame 0's, in linear values (sRGB through a 2.2 power), smoothed over 5 frames, is the ground's gain G.
With the frame-0 shadow ratio r from web/clips/<clip>.json, the sun-to-sky part on the ground is q = 1/r - 1 and
G = (1 + k q) / (1 + q), so k = (G (1 + q) - 1) / q, averaged over the colour channels. The sky's strength is taken as
constant, and the sun's direction is frame 0's (clip.json "sun"): brightness says nothing about direction.
Prints per frame G (three channels) and k, and, when light.json exists, the largest difference to its sun_strength.
Usage: estimate_light.py <clip folder>"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def sun_strength(gain, ratio):
    """gain: Nx3 ground gains; ratio: the three frame-0 shadow ratios (sRGB). Returns N sun strengths."""
    q = 1 / np.asarray(ratio) ** 2.2 - 1
    return ((gain * (1 + q) - 1) / q).mean(axis=1)


def smooth(x, n=5):
    """Mean over n frames centred on each frame (fewer at the ends)."""
    return np.array([x[max(0, i - n // 2):i + n // 2 + 1].mean(axis=0) for i in range(len(x))])


if __name__ == '__main__':
    clip = Path(sys.argv[1])
    means = []
    for p in sorted((clip / 'background').glob('*.png')):
        a = np.asarray(Image.open(p).convert('RGB'), dtype=float) / 255
        means.append((a[a.shape[0] // 2:] ** 2.2).mean(axis=(0, 1)))
    gain = smooth(np.array(means) / means[0])
    ratio = json.loads((Path('web/clips') / f'{clip.name}.json').read_text())['shadow']
    k = sun_strength(gain, ratio)
    sun = json.loads((clip / 'clip.json').read_text())['sun']
    frames = [{'sun': sun, 'sun_strength': round(float(x), 6), 'sky_strength': 1.0} for x in k]
    (clip / 'light_estimated.json').write_text(json.dumps({'frames': frames}))
    for i, (g, x) in enumerate(zip(gain, k)):
        print(i, ' '.join(f'{v:.4f}' for v in g), f'{x:.4f}')
    exact = clip / 'light.json'
    if exact.exists():
        true = np.array([f['sun_strength'] for f in json.loads(exact.read_text())['frames']])
        worst = int(np.argmax(np.abs(k - true)))
        print(f'largest difference to light.json: {abs(k - true)[worst]:.4f} at frame {worst} '
              f'(estimated {k[worst]:.4f}, exact {true[worst]:.4f}); mean {np.abs(k - true).mean():.4f}')
