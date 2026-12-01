# Camera stage, vjepa_head method: the frozen V-JEPA 2.1 video model reads the background video and a small trained head
# turns its features into the horizon, roll, focal length and camera height (the model part, prep/camera/vjepa/, is
# adapted from a teammate's standalone compositor; the head was trained on rendered street scenes only). Needs the
# V-JEPA code and checkpoint under $TORCH_HOME (tools/cluster_env.sh); runs on the cluster.
# inputs: {"plate": <folder with atlas.mp4 and plate.json>}   params: {}
#   -> out/camera.json (docs/CONTRACTS.md)
import json, math, os, subprocess

import numpy as np

VERSION = 1
PARAMS = {}
HERE = os.path.dirname(os.path.abspath(__file__))
STEP, LENGTH = 8, 16  # every 8th frame; 16 kept frames per clip
BASE = (480, 840)  # rows, columns each kept frame is decoded to
CKPT = "vjepa2_1_vitb_dist_vitG_384.pt"


def model_view(w, h):
    """[x0, y0, Wc, Hc]: the part of a w x h plate the model sees, the whole plate when it is 16:9, else the centre
    16:9 crop."""
    if abs(w / h - 16 / 9) <= 0.02:
        return [0, 0, w, h]
    wc, hc = min(w, round(h * 16 / 9)) // 2 * 2, min(h, round(w * 9 / 16)) // 2 * 2
    return [(w - wc) // 2, (h - hc) // 2, wc, hc]


def clips(frames):
    """Per clip, the 16 source frame numbers: the first clip and the last, padded with the last kept frame."""
    kept = list(range(0, frames, STEP))
    last = max(0, len(kept) - LENGTH)
    return [[kept[min(s + i, len(kept) - 1)] for i in range(LENGTH)] for s in ([0, last] if last else [0])]


def decode(atlas, view, frames):
    """Every 8th of the first `frames` frames of the atlas' picture, cropped to view and scaled to 840 x 480, as uint8
    [n, 480, 840, 3]."""
    x0, y0, wc, hc = view
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-i",
        atlas,
        "-vf",
        f"crop={wc}:{hc}:{x0}:{y0}:exact=1,scale={BASE[1]}:{BASE[0]}:flags=area",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    size, kept, n = BASE[0] * BASE[1] * 3, [], 0
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    while True:
        buf = p.stdout.read(size)
        if not buf:
            break
        if len(buf) < size:
            p.kill()
            raise RuntimeError(f"{atlas}: frame {n} is cut short")
        if n < frames and n % STEP == 0:
            kept.append(np.frombuffer(buf, np.uint8).reshape(BASE[0], BASE[1], 3))
        n += 1
    err = p.stderr.read().decode()
    if p.wait() != 0:
        raise RuntimeError(f"ffmpeg failed on {atlas}: {err.strip()}")
    if n < frames:
        raise RuntimeError(f"{atlas}: {n} frames, plate.json says {frames}")
    return np.stack(kept)


def outputs(plate, view):
    """The head's four numbers per clip of the plate's video, the frame step and the clip starts (in kept frames)."""
    import torch
    from camera.vjepa import model
    from models import device

    torch_home = os.environ.get("TORCH_HOME", os.path.join(HERE, "..", "..", "data", "weights", "torch"))
    code, ckpt = os.path.join(torch_home, "vjepa2"), os.path.join(torch_home, "hub", "checkpoints", CKPT)
    if not (os.path.isdir(code) and os.path.isfile(ckpt)):
        raise RuntimeError(
            f"V-JEPA code or checkpoint missing: need {code} and {ckpt} ($TORCH_HOME, else data/weights/torch "
            "in the checkout; tools/cluster_env.sh fetches both)"
        )
    frames = json.load(open(f"{plate}/plate.json"))["frames"]
    kept, dev = decode(f"{plate}/atlas.mp4", view, frames), device()
    encoder, head = model.load_encoder(code, ckpt, dev), model.load_head(f"{HERE}/vjepa/head.pt", dev)
    ys = []
    for c in clips(frames):
        feats, info = model.encode(encoder, kept[[i // STEP for i in c]], dev)
        print(f"  vjepa_head: encoder in {info['in']} out {info['out']} {info['dtype']} on {dev}")
        with torch.no_grad():
            ys.append(head(feats).double().cpu().numpy()[0].tolist())
    return ys, STEP, [c[0] // STEP for c in clips(frames)]


def camera(ys, w, h, view, step=STEP, starts=(0,)):
    """The camera.json content from the head's numbers per clip ys, for a w x h plate whose part view the model saw."""
    hc = view[3]
    y0, r, lf, lh = np.mean(np.array(ys, dtype=np.float64), axis=0).tolist()
    f, theta = hc * math.exp(lf), math.degrees(math.atan(-y0 * math.cos(r) / math.exp(lf)))
    roll, hv = math.degrees(r), [h / 2 + y[0] * hc for y in ys]
    cam = {"f": f, "cx": w / 2, "cy": h / 2, "h": math.exp(lh), "theta_deg": theta}
    spread = max(hv) - min(hv)
    # shortcut: guessed limits, not tuned on any clip; tune them on the benchmark if this method is kept.
    high = spread <= 10 and 0.3 <= cam["h"] <= 7 and -5 <= theta <= 40
    warnings = []
    if abs(roll) > 2:
        warnings.append(f"estimated roll {roll:.2f} deg; the page assumes none")
    if view[2:] != [w, h]:
        warnings.append(f"the model saw only the centre {view[2]}x{hc} of the {w}x{h} picture (16:9)")
    est = {
        "vjepa_head": {
            "y": [y0, r, lf, lh],
            "y_per_clip": ys,
            "roll_deg": roll,
            "horizon_v": h / 2 + y0 * hc,
            "model_view": view,
            "step": step,
            "clip_starts": list(starts),
        }
    }
    return {
        "camera": cam,
        "confidence": "high" if high else "low",
        "horizon_spread_px": spread,
        "scale_source": "learned: the V-JEPA camera head's height (trained on rendered street scenes only)",
        "estimates": est,
        "warnings": warnings,
    }


def run(inputs, out, params):
    p = json.load(open(f"{inputs['plate']}/plate.json"))
    view = model_view(p["width"], p["height"])
    ys, step, starts = outputs(inputs["plate"], view)
    c = camera(ys, p["width"], p["height"], view, step, starts)
    print(
        "  camera          "
        + "  ".join(f"{q}={v:.4g}" for q, v in c["camera"].items())
        + f"  confidence={c['confidence']}"
    )
    for line in c["warnings"]:
        print("  warning:", line)
    with open(f"{out}/camera.json", "w") as fh:
        json.dump(c, fh, indent=2)
