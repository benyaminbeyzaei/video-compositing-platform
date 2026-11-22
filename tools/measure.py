"""Compare compositor output frames with reference frames and print consistency numbers."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def load_frames(folder):
    paths = sorted(Path(folder).glob("[0-9][0-9][0-9][0-9].png"))
    if not paths:
        sys.exit(f"error: no frames named 0000.png, 0001.png, ... in {folder}")
    try:
        return np.stack([np.asarray(Image.open(p).convert("RGB")) for p in paths])
    except ValueError:
        sys.exit(f"error: frames in {folder} differ in size")


def object_boxes(track_file, n, height, width):
    """One (top, bottom, left, right) box per frame; the whole picture without a track."""
    if track_file is None:
        return [(0, height, 0, width)] * n
    frames = json.loads(Path(track_file).read_text())["frames"]
    if len(frames) != n:
        sys.exit(f"error: track has {len(frames)} frames, the folders have {n}")
    boxes = []
    for i, f in enumerate(frames):
        (fu, fv), (_, hv) = f["foot"], f["head"]
        size = fv - hv
        # square around the object, then 50% of its size added on every side
        top, bottom = np.clip([np.floor(hv - size / 2), np.ceil(fv + size / 2)], 0, height).astype(int)
        left, right = np.clip([np.floor(fu - size), np.ceil(fu + size)], 0, width).astype(int)
        if top >= bottom or left >= right:
            sys.exit(f"error: the object box of frame {i} is empty (object outside the picture or head at foot)")
        boxes.append((top, bottom, left, right))
    return boxes


def mad(a, b, box):
    t, b_, l, r = box
    return float(np.abs(a[t:b_, l:r].astype(np.int16) - b[t:b_, l:r]).mean())


def error_stats(per_frame):
    worst = int(np.argmax(per_frame))
    return {"mean": float(np.mean(per_frame)), "max": float(per_frame[worst]), "max_frame": worst}


def gradient_strength(frame, mask):
    """Mean length of the brightness gradient inside the mask."""
    gy, gx = np.gradient(frame.astype(np.float32).mean(axis=2))
    return float(np.hypot(gx, gy)[mask].mean())


def detail_ratio(out, ref, masks):
    """Gradient strength inside the masks, output over reference: 1.0 is as sharp as the reference, below 1 blurrier."""
    used = [i for i, m in enumerate(masks) if m.any()]
    return (sum(gradient_strength(out[i], masks[i]) for i in used) /
            sum(gradient_strength(ref[i], masks[i]) for i in used))


def object_masks(clip_dir, shape):
    """Per frame, the inside of the reference's object: its alpha tile (above half) at the track's foot pixel,
    shrunk by 2 px so the object's outline against the background does not count as detail."""
    from shadow_ratio import object_mask
    clip = Path(clip_dir)
    info, track = json.loads((clip / "clip.json").read_text()), json.loads((clip / "track.json").read_text())["frames"]
    return [object_mask(clip / "object" / f"{i % info['loop']:04d}.png", info["tile"], info["object_height"],
                        f["foot"], f["head"], shape, ImageFilter.MinFilter(5), 127) for i, f in enumerate(track)]


def measure(out_dir, ref_dir, track_file=None, times_file=None, mask_file=None, clip_dir=None):
    out, ref = load_frames(out_dir), load_frames(ref_dir)
    if out.shape != ref.shape:
        sys.exit(f"error: output frames {out.shape[:3]} and reference frames {ref.shape[:3]} "
                 "differ in count or size (count, height, width)")
    n, h, w = out.shape[:3]
    boxes = object_boxes(track_file, n, h, w)
    whole = (0, h, 0, w)

    result = {
        "error_picture": error_stats([mad(out[i], ref[i], whole) for i in range(n)]),
        "error_box": error_stats([mad(out[i], ref[i], boxes[i]) for i in range(n)]),
    }

    if mask_file is not None:  # error only where the object box overlaps the mask (an occluder), on frames with overlap
        # one mask, or a list of one per frame (a clip whose occluders move)
        files = mask_file if isinstance(mask_file, list) else [mask_file] * n
        per = {}
        for i, (t, b, l, r) in enumerate(boxes):
            m = (np.asarray(Image.open(files[i]).convert("L")) > 127)[t:b, l:r]
            if m.any():
                per[i] = float(np.abs(out[i, t:b, l:r].astype(np.int16) - ref[i, t:b, l:r])[m].mean())
        if per:
            worst = max(per, key=per.get)
            result["error_overlap"] = {"mean": float(np.mean(list(per.values()))), "max": per[worst],
                                       "max_frame": worst, "frames": len(per)}

    if clip_dir is not None:
        result["detail"] = detail_ratio(out, ref, object_masks(clip_dir, (h, w)))

    if n > 1:
        e = np.array([mad(out[t], out[t - 1], boxes[t]) - mad(ref[t], ref[t - 1], boxes[t])
                      for t in range(1, n)])
        limit = e.mean() + 3 * e.std()
        result["flicker"] = {"mean": float(e.mean()), "max": float(e.max()),
                             "spikes": [t for t in range(1, n) if e[t - 1] > limit]}

    if times_file is not None:
        t = json.loads(Path(times_file).read_text())
        ms = np.array(t["frame_ms"], dtype=np.float64)
        median = float(np.median(ms))
        result["times"] = {"median_ms": median, "p95_ms": float(np.percentile(ms, 95)),
                           "max_ms": float(ms.max()), "fps": 1000 / median,
                           "long_share": float((ms > 1.5 * 1000 / t["fps_target"]).mean())}
    return result


def print_table(r):
    rows = []
    for key, label in (("error_picture", "error, whole picture"), ("error_box", "error, object box")):
        s = r[key]
        rows.append((f"{label}, mean", f"{s['mean']:.3f} (0-255)"))
        rows.append((f"{label}, max", f"{s['max']:.3f} (0-255) at frame {s['max_frame']}"))
    if "error_overlap" in r:
        s = r["error_overlap"]
        rows.append(("error, overlap region, mean", f"{s['mean']:.3f} (0-255) over {s['frames']} frames"))
        rows.append(("error, overlap region, max", f"{s['max']:.3f} (0-255) at frame {s['max_frame']}"))
    if "detail" in r:
        rows.append(("detail (gradient inside the object, output / reference)", f"{r['detail']:.3f}"))
    if "flicker" in r:
        f = r["flicker"]
        rows.append(("extra flicker, mean", f"{f['mean']:.3f} (0-255)"))
        rows.append(("extra flicker, max", f"{f['max']:.3f} (0-255)"))
        rows.append(("flicker spike frames", ", ".join(map(str, f["spikes"])) or "none"))
    if "times" in r:
        t = r["times"]
        rows.append(("frame time, median", f"{t['median_ms']:.1f} ms ({t['fps']:.1f} fps)"))
        rows.append(("frame time, 95th percentile", f"{t['p95_ms']:.1f} ms"))
        rows.append(("frame time, max", f"{t['max_ms']:.1f} ms"))
        rows.append(("frames over 1.5x target", f"{100 * t['long_share']:.1f} %"))
    width = max(len(k) for k, _ in rows)
    for k, v in rows:
        print(f"{k:<{width}}  {v}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, help="folder of output frames 0000.png, 0001.png, ...")
    p.add_argument("--ref", required=True, help="folder of reference frames, same names and size")
    p.add_argument("--track", help="JSON with frames[i].foot and frames[i].head as [u, v]")
    p.add_argument("--times", help="JSON with fps_target and frame_ms")
    p.add_argument("--mask", help="PNG, white where an occluder is: adds the error where it overlaps the object box")
    p.add_argument("--detail", metavar="CLIP", help="clip folder (object/, clip.json, track.json): adds the detail ratio")
    p.add_argument("--json", help="also write all numbers to this file")
    a = p.parse_args(argv)
    r = measure(a.out, a.ref, a.track, a.times, a.mask, a.detail)
    print_table(r)
    if a.json:
        Path(a.json).write_text(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
