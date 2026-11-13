# Cuts the object out of a plain object video (the object in its own scene, no mask) for the live page:
# object/NNNN.png (straight alpha, like a rendered clip's), object_sheet.png and clip.json.
# Run: prep/.venv/bin/python prep/object.py <video> <name> [--method key|birefnet] [--height M]
#      -> data/prepared/<name>/
# It never reads a truth file. The video is taken as one loop: frame 0 follows the last frame.
import argparse, json, os, subprocess, sys

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from make_sheet import make_sheet

os.environ.setdefault("HF_HOME", os.path.join(ROOT, "data", "weights", "hf"))  # model weights stay in data/
BIREFNET = ("onnx-community/BiRefNet-ONNX", "onnx/model.onnx")  # BiRefNet general, MIT
THREADS = 6                  # CPU threads per model run: the machine is shared with renders and other jobs
KEY_LO, KEY_HI = 10, 60      # colour distance (0-255) at which the key's alpha starts and reaches 1
SHADOW_R = (0.38, 1.0)       # brightness ratios to the backdrop that may be shadow; darker is a dark object part
TONE_LO, TONE_HI = 0.13, 0.22  # the same for the colour-tone distance (relative) in that brightness range


def read_video(video):
    """All frames as an N x H x W x 3 uint8 array."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                          "-of", "csv=p=0", video], check=True, capture_output=True, text=True).stdout
    w, h = map(int, out.split(",")[:2])
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", video, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def backdrop(frames):
    """The plain backdrop behind the object: on the per-pixel median over time, a quadratic surface per colour
    channel, fitted separately above and below the wall-floor edge, refitted without the outliers (object, shadow)."""
    med = np.median(frames, 0).astype(np.float32)
    h, w = med.shape[:2]
    edge = int(np.abs(np.diff(med[:, : w // 8].mean((1, 2)))).argmax()) + 1  # the strongest row change at the left
    y, x = np.mgrid[0:h, 0:w] / max(h, w)
    terms = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)
    out = np.empty_like(med)
    row = np.mgrid[0:h, 0:w][0]
    for region in row < edge, row >= edge:
        X, Y = terms[region], med[region]
        keep = np.ones(len(Y), bool)
        for _ in range(4):
            coef = np.linalg.lstsq(X[keep], Y[keep], rcond=None)[0]
            res = np.abs(Y - X @ coef).max(1)
            keep = res < max(3 * np.median(res), 2)
        out[region] = X @ coef
    return out


def key_alpha(frames, back):
    """Alpha from the colour distance to the backdrop. A pixel darker than the backdrop with the backdrop's colour
    tone is taken as shadow: only its distance to the darkened backdrop counts. Holes inside the mask are filled."""
    f = frames.astype(np.float32)
    r = f.mean(-1) / back.mean(-1)
    full = np.abs(f - back).max(-1)
    tone = np.abs(f / (r[..., None] * back) - 1).max(-1)
    a = np.where((r > SHADOW_R[0]) & (r < SHADOW_R[1]), (tone - TONE_LO) / (TONE_HI - TONE_LO),
                 (full - KEY_LO) / (KEY_HI - KEY_LO)).clip(0, 1)
    for t in range(len(a)):
        solid = ndimage.binary_fill_holes(a[t] > 0.5)
        a[t] = np.maximum(a[t], solid)
        a[t][~ndimage.binary_dilation(largest_part(solid), iterations=3)] = 0  # specks away from the object
    return a


def largest_part(mask):
    lab, n = ndimage.label(mask)
    return lab == (np.bincount(lab.ravel())[1:].argmax() + 1) if n else mask


def birefnet_alpha(frames):
    """Alpha per frame from the BiRefNet model (ONNX export, onnxruntime on the CPU) at its 1024 x 1024 input size."""
    import onnxruntime
    from huggingface_hub import hf_hub_download
    opts = onnxruntime.SessionOptions()
    opts.intra_op_num_threads = THREADS
    model = onnxruntime.InferenceSession(hf_hub_download(*BIREFNET), opts, providers=["CPUExecutionProvider"])
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    h, w = frames.shape[1:3]
    out = []
    for f in frames:
        x = np.asarray(Image.fromarray(f).resize((1024, 1024), Image.BILINEAR)) / 255.0
        y = model.run(None, {"input_image": ((x - mean) / std).transpose(2, 0, 1)[None].astype(np.float32)})[0][0, 0]
        y = 1 / (1 + np.exp(-y))  # the export gives logits
        out.append(np.asarray(Image.fromarray(y.astype(np.float32)).resize((w, h), Image.BILINEAR)))
    return np.clip(np.stack(out), 0, 1)


def foreground(frames, a):
    """Object colour without the old backdrop colour mixed into the edge pixels (pymatting), cropped to the mask."""
    from pymatting import estimate_foreground_ml
    out = frames.copy()
    for t in range(len(a)):
        ys, xs = np.nonzero(a[t] > 0)
        if not len(ys):
            continue
        sl = np.s_[max(ys.min() - 8, 0):ys.max() + 9, max(xs.min() - 8, 0):xs.max() + 9]
        fg = estimate_foreground_ml(frames[t][sl] / 255.0, a[t][sl].astype(np.float64))
        out[t][sl] = np.clip(fg * 255 + 0.5, 0, 255).astype(np.uint8)
    return out


def foot_and_height(a):
    """The foot point (middle of the lowest mask row) and the object's height in pixels, medians over the frames."""
    feet, heights = [], []
    for t in a:
        rows = np.nonzero((t > 0.5).any(1))[0]
        if not len(rows):
            continue
        xs = np.nonzero(t[rows[-1]] > 0.5)[0]
        feet.append(((xs.min() + xs.max() + 1) / 2, rows[-1] + 1.0))
        heights.append(rows[-1] - rows[0] + 1.0)
    assert feet, "no frame has a mask"
    return np.median(feet, 0).tolist(), float(np.median(heights))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("name")
    p.add_argument("--method", choices=["key", "birefnet"], default="birefnet")
    p.add_argument("--height", type=float, help="the object's real height in metres, if known (default 1.0)")
    args = p.parse_args()

    frames = read_video(args.video)
    assert frames.shape[1] == frames.shape[2], "the object video must be square (prep/pair.py pads it)"
    a = {"key": lambda f: key_alpha(f, backdrop(f)), "birefnet": birefnet_alpha}[args.method](frames)
    a8 = np.round(a * 255).astype(np.uint8)
    color = foreground(frames, a8 / 255.0)
    tiles = [np.dstack([np.where(m[..., None] > 0, c, 0), m]) for c, m in zip(color, a8)]

    out = os.path.join(ROOT, "data", "prepared", args.name)
    os.makedirs(os.path.join(out, "object"), exist_ok=True)
    for t, tile in enumerate(tiles):
        Image.fromarray(tile).save(os.path.join(out, "object", f"{t:04d}.png"))
    sheet, layout = make_sheet(tiles)
    Image.fromarray(sheet).save(os.path.join(out, "object_sheet.png"))
    foot, height_px = foot_and_height(a8 / 255.0)
    height = args.height or 1.0
    clip = {"name": args.name, "prepared": True, "source": os.path.basename(args.video), "method": args.method,
            "loop": len(tiles), "object_height": height, "height_source": "given" if args.height else "default",
            "tile": {"size": int(frames.shape[1]), "foot": foot, "px_per_m": height_px / height},
            "sun": None, "object_sheet": layout}
    with open(os.path.join(out, "clip.json"), "w") as fh:
        json.dump(clip, fh, indent=2)
    print(json.dumps({"out": out, "foot": foot, "height_px": height_px, "frames": len(tiles)}))


if __name__ == "__main__":
    main()
