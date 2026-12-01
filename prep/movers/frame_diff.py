# Movers stage, frame_diff method: per frame, the pixels that differ clearly from the clean plate are moving things.
# inputs: {"video": <the background video>, "plate": <plate folder>, "light": <folder with light.json>}   params: none
#   -> out/movers/movers.json, out/movers/atlas.mp4, out/movers/movers.png (docs/CONTRACTS.md). No model, CPU only.
# Per frame, at the layer's size (the picture shrunk by `scale`): the plate times the light stage's gain is what the frame
# would show with nothing moving; a pixel moves when it differs from that by more than NOISE and is not shadow-like
# (darker, but with the ground's colour: CHROMA). The mask loses its specks and closes its holes, splits into blobs, and
# each blob's pixels get its ground row: the row of its lowest pixel, where it touches the ground.
# The layer goes into the black band of a copy of the plate's atlas video (the plate's own atlas is left as it is), so the
# page plays one video as before and every frame's layer arrives with that frame: grey value = the blob's ground row.
import json, os, subprocess, sys

import numpy as np
from PIL import Image
from scipy.ndimage import binary_closing, binary_fill_holes, binary_opening, label

from models import ROOT

sys.path.insert(0, os.path.join(ROOT, "render"))
from encoding import ENCODE, TO_YUV, read_code

VERSION = 1
NOISE = 0.1  # a pixel differs when a channel is off by more than this (sRGB, 0..1): above grass and codec noise
CHROMA = 0.1  # a darker pixel whose colour (r, g, b over their sum) moved less than this is a shadow, not a thing
DARKEST = 0.05  # darker than this share of the expected brightness (linear) is a thing even with the ground's colour
MIN_BLOB = 40  # blobs smaller than this many layer pixels (160 picture pixels at scale 2) are left out
ROW_CODE = {"offset": 64, "span": 191}  # grey = offset + round(span * row / (height - 1)); 0 = nothing moving


def lin(a):
    return (np.asarray(a, np.float32) / 255) ** 2.2


def layer_scale(clip):
    """The smallest shrink (at least 2) that fits the layer in the band left of the frame code."""
    a, w, h = clip["atlas"], clip["width"], clip["height"]
    return max(2, -(-h // (a["height"] - h)), -(-w // a["frame_code"][0]))


def small(a, s):
    """Mean over s x s blocks (cropped to whole blocks)."""
    h, w = a.shape[0] // s * s, a.shape[1] // s * s
    return a[:h, :w].reshape(h // s, s, w // s, s, -1).mean(axis=(1, 3))


def moving(frame, expected):
    """Linear RGB pictures of the same size -> True where the frame shows something that is not in expected."""
    diff = np.abs(frame ** (1 / 2.2) - expected ** (1 / 2.2)).max(axis=2)
    fs, es = frame.sum(axis=2) + 1e-4, expected.sum(axis=2) + 1e-4
    chroma = np.abs(frame / fs[..., None] - expected / es[..., None]).sum(axis=2)
    shadow = (fs < es) & (fs > DARKEST * es) & (chroma < CHROMA)
    return (diff > NOISE) & ~shadow


def blobs(mask):
    """The cleaned mask split into blobs -> (labels, number of blobs), blobs under MIN_BLOB pixels dropped."""
    mask = binary_fill_holes(binary_closing(binary_opening(mask), iterations=2))
    lab, n = label(mask)
    sizes = np.bincount(lab.ravel())
    keep = np.flatnonzero(sizes >= MIN_BLOB)
    keep = keep[keep > 0]
    lab = np.where(np.isin(lab, keep), lab, 0)
    return lab, len(keep)


def row_codes(lab, s, height):
    """uint8 picture: each blob's pixels hold its ground row (its lowest layer row's bottom edge in picture rows), coded."""
    codes = np.zeros(lab.shape, np.uint8)
    for i in np.unique(lab[lab > 0]):
        row = min(height - 1, (np.flatnonzero((lab == i).any(axis=1)).max() + 1) * s)
        codes[lab == i] = ROW_CODE["offset"] + round(ROW_CODE["span"] * row / (height - 1))
    return codes


def gains(folder, n):
    """N x 3 linear gains of each frame against the plate: the light stage's (relative to frame 0) over their median,
    which is about the plate's own (the plate is a per-pixel median over time)."""
    frames = json.load(open(f"{folder}/light.json"))["frames"]
    if not frames:
        return np.ones((n, 3), np.float32)
    g = np.array([f["gain"] for f in frames], np.float32)
    g = g / np.median(g, axis=0)
    return g[np.minimum(np.arange(n), len(g) - 1)]


def video_frames(video, clip):
    """The video's frames as the plate's atlas has them (same rate, size and count), RGB arrays, one at a time."""
    w, h = clip["width"], clip["height"]
    p = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            video,
            "-vf",
            f"fps={clip['fps']},scale={w}:{h}",
            "-frames:v",
            str(clip["frames"]),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        stdout=subprocess.PIPE,
    )
    while chunk := p.stdout.read(w * h * 3):
        yield np.frombuffer(chunk, np.uint8).reshape(h, w, 3)
    assert p.wait() == 0, f"ffmpeg could not read {video}"


def detections(inputs):
    """(clip, scale, then per frame (frame, row codes, blob pixels)) for the inputs."""
    clip = json.load(open(f"{inputs['plate']}/plate.json"))
    s = layer_scale(clip)
    plate = small(lin(Image.open(f"{inputs['plate']}/plate.png").convert("RGB")), s)
    g = gains(inputs["light"], clip["frames"])

    def each():
        for i, f in enumerate(video_frames(inputs["video"], clip)):
            lab, _ = blobs(moving(small(lin(f), s), plate * g[i]))
            yield f, row_codes(lab, s, clip["height"]), int((lab > 0).sum())

    return clip, s, each()


def measure(clip, s, per_frame):
    """How much of the video moves: the share of frames with a blob and the mean share of pixels in blobs."""
    pixels = [n for *_, n in per_frame]
    area = (clip["height"] // s) * (clip["width"] // s)
    return {
        "frames_share": round(sum(n > 0 for n in pixels) / len(pixels), 4),
        "pixel_share": round(sum(pixels) / len(pixels) / area, 6),
    }


def write(inputs, out, method, reason, measured=None):
    """Runs the detection and writes the layer into a copy of the atlas, the record and the picture of the busiest frame."""
    clip, s, per_frame = detections(inputs)
    a, w, h = clip["atlas"], clip["width"], clip["height"]
    lw, lh = w // s, h // s
    os.makedirs(f"{out}/movers", exist_ok=True)
    enc = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{a['width']}x{a['height']}",
            "-r",
            f"{clip['fps']}",
            "-i",
            "-",
            "-vf",
            TO_YUV,
            *ENCODE,
            f"{out}/movers/atlas.mp4",
        ],
        stdin=subprocess.PIPE,
    )
    cx, cy, sq, bits = a["frame_code"][0], a["frame_code"][1], a["code_square"], a["code_bits"]
    pixels, best = [], (-1, None)
    for i, (f, codes, n) in enumerate(per_frame):
        frame = np.zeros((a["height"], a["width"], 3), np.uint8)
        frame[:h, :w] = f
        frame[h : h + lh, :lw] = codes[..., None]
        for k in range(bits):  # the frame code as prep/plate/median.py draws it (render/encoding.py frame_code)
            if i >> (bits - 1 - k) & 1:
                frame[cy : cy + sq, cx + sq * k : cx + sq * (k + 1)] = 255
        enc.stdin.write(frame.tobytes())
        pixels.append(n)
        if n > best[0]:
            best = (n, (small(f.astype(np.float32), s), codes))
    enc.stdin.close()
    assert enc.wait() == 0, "ffmpeg could not write movers/atlas.mp4"
    check_codes(f"{out}/movers/atlas.mp4", a, len(pixels))
    picture, codes = best[1]
    picture[codes > 0] = 0.4 * picture[codes > 0] + 0.6 * np.array([255, 40, 40])
    Image.fromarray(picture.round().astype(np.uint8)).save(f"{out}/movers/movers.png")
    measured = measured or measure(clip, s, [(None, None, n) for n in pixels])
    record = {
        "path": "frame_diff",
        "method": method,
        "reason": reason,
        "measured": measured,
        "atlas": {"width": a["width"], "height": a["height"]},
        "layer": [0, h, lw, lh],
        "scale": s,
        "row_code": {**ROW_CODE, "rows": h - 1},
    }
    json.dump(record, open(f"{out}/movers/movers.json", "w"), indent=2)
    print(
        f"movers: {measured['frames_share']:.0%} of frames, {measured['pixel_share']:.2%} of pixels move; layer "
        f"{lw} x {lh} at scale {s} -> {out}/movers/atlas.mp4"
    )


def check_codes(path, a, n):
    """Every frame of the written atlas reads its own frame code back, as the page needs."""
    W, H = a["width"], a["height"]
    p = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE
    )
    codes = []
    while chunk := p.stdout.read(W * H * 3):
        codes.append(read_code(np.frombuffer(chunk, np.uint8).reshape(H, W, 3), *a["frame_code"][:2], a["code_bits"]))
    assert p.wait() == 0 and codes == list(range(n)), f"{path}: frame codes do not read 0..{n - 1}"


def run(inputs, out, params):
    write(inputs, out, "frame_diff", "forced by the config")
