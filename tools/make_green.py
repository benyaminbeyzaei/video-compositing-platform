"""A test video for the live key with known truth: an object's frames (same-size RGBA PNG files, straight alpha) put
over a plain colour and encoded as H.264 (yuv420p, like a camera), with the true alpha frames kept beside it.
Writes <out>/green.mp4 and <out>/alpha/NNNN.png (frame i of the video is alpha frame i).
Always 30 fps, as tools/check_live.mjs reads it.
Usage: make_green.py <folder of PNG files> <out folder under data/live-test/> [--color 00b140] [--crf 18]"""
import argparse
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image


def over(rgba, color):
    """rgba: HxWx4 uint8, straight alpha; color: 3 values 0-255. The object over the colour, rounded to uint8."""
    a = rgba[..., 3:].astype(np.uint32)
    return ((rgba[..., :3] * a + np.array(color, np.uint32) * (255 - a) + 127) // 255).astype(np.uint8)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('frames', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--color', default='00b140', help='backdrop colour, six hex digits')
    p.add_argument('--crf', type=int, default=18)
    args = p.parse_args()
    color = [int(args.color[i:i + 2], 16) for i in (0, 2, 4)]
    files = sorted(args.frames.glob('*.png'))
    (args.out / 'alpha').mkdir(parents=True, exist_ok=True)
    h, w = np.asarray(Image.open(files[0])).shape[:2]
    ff = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}',
                           '-r', '30', '-i', '-', '-c:v', 'libx264', '-crf', str(args.crf), '-pix_fmt', 'yuv420p',
                           '-movflags', '+faststart', str(args.out / 'green.mp4')], stdin=subprocess.PIPE)
    for i, f in enumerate(files):
        rgba = np.asarray(Image.open(f).convert('RGBA'))
        ff.stdin.write(over(rgba, color).tobytes())
        Image.fromarray(rgba[..., 3]).save(args.out / 'alpha' / f'{i:04d}.png')
    ff.stdin.close()
    if ff.wait():
        raise SystemExit('ffmpeg failed')
    print(f'{len(files)} frames of {w}x{h} over #{args.color} at 30 fps: {args.out / "green.mp4"}')
