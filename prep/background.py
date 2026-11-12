# Prepares a background from a plain video for the live page: atlas.mp4 (background plus frame code),
# plate.png (the clean plate) and clip.json with a camera estimated once from the plate and then frozen.
# Run: prep/.venv/bin/python prep/background.py <video> <name>      -> data/prepared/<name>/
# Conventions (render/README.md): camera at (0, h, 0) pitched down by theta, no roll; v = cy - f*tan(theta) is the horizon.
import argparse, json, math, os, subprocess, sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "render"))
from encoding import CODE_BITS, CODE_SQUARE, ENCODE, TO_YUV, frame_code, read_code

os.environ.setdefault("HF_HOME", os.path.join(ROOT, "data", "weights", "hf"))  # model weights stay in data/
MAX_SIDE, BAND, PLATE_FRAMES = 1280, 512, 30
GROUND = 0.4      # the lower 40% of the picture is taken as ground
WARN_PX = 15      # horizon estimates further apart than this need the user's correction
SKY_CLEAR = 3     # the sky edge counts when it is this many times stronger than any other row change
DEPTHPRO = "apple/DepthPro-hf"
DAV2 = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf"


def probe(video):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                          "stream=width,height,r_frame_rate,nb_read_packets:stream_side_data=rotation",
                          "-of", "json", video], check=True, capture_output=True, text=True).stdout
    s = json.loads(out)["streams"][0]
    num, den = s["r_frame_rate"].split("/")
    w, h = s["width"], s["height"]
    if any(abs(d.get("rotation", 0)) == 90 for d in s.get("side_data_list", [])):  # ffmpeg decodes it upright
        w, h = h, w
    return w, h, int(num) / int(den), int(s["nb_read_packets"])


def target_size(w, h):
    """Long side down to MAX_SIDE if larger; both sides even."""
    k = min(1.0, MAX_SIDE / max(w, h))
    return round(w * k / 2) * 2, round(h * k / 2) * 2


def read_frames(video, w, h, keep):
    """The frames whose index is in keep, as RGB arrays of size w x h."""
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", video, "-vf", f"scale={w}:{h}", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    frames, i = [], 0
    while chunk := p.stdout.read(w * h * 3):
        if i in keep:
            frames.append(np.frombuffer(chunk, np.uint8).reshape(h, w, 3))
        i += 1
    assert p.wait() == 0, f"ffmpeg could not read {video}"
    return frames


def write_atlas(video, out, w, h, fps):
    """Background on rows 0..h-1, a black band of BAND rows below it, the frame code at its right end."""
    code_x = w - CODE_BITS * CODE_SQUARE
    graph = f"fps={fps},scale={w}:{h},format=rgb24,pad={w}:{h + BAND}:0:0:black,{frame_code(code_x, h)},{TO_YUV}"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-vf", graph, *ENCODE,
                    f"{out}/atlas.mp4"], check=True)
    return code_x


def ground_rows(h):
    return np.arange(int(h * (1 - GROUND)), h)


def line_fit(depth):
    """On flat ground 1/depth is linear in the image row and zero at the horizon. Returns (horizon row, slope)."""
    h, w = depth.shape
    rows = ground_rows(h)
    inv = np.median(1 / depth[rows, int(w * 0.3):int(w * 0.7)], axis=1)  # central columns: depth ~ distance
    v = rows + 0.5
    a, b = np.polyfit(v, inv, 1)
    for _ in range(3):  # drop rows far off the line (an object on the ground), refit
        r = np.abs(inv - (a * v + b))
        ok = r <= 3 * np.median(r) + 1e-12
        a, b = np.polyfit(v[ok], inv[ok], 1)
    return -b / a, a


def plane_fit(points, rng, iters=500):
    """RANSAC plane through (N, 3) points, refined on the inliers. Returns unit normal n, offset d (n.p = d), inlier share."""
    tol = 0.01 * np.median(np.linalg.norm(points, axis=1))
    best = None
    for _ in range(iters):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        ok = np.abs(points @ n - n @ a) < tol
        if best is None or ok.sum() > best.sum():
            best = ok
    p = points[best]
    centre = p.mean(axis=0)
    n = np.linalg.svd(p - centre)[2][-1]
    return n, n @ centre, best.mean()


def depthpro(plate):
    """Metric depth (camera z, metres) and focal length in pixels from Apple's DepthPro."""
    import torch
    from transformers import AutoImageProcessor, DepthProForDepthEstimation
    proc = AutoImageProcessor.from_pretrained(DEPTHPRO)
    model = DepthProForDepthEstimation.from_pretrained(DEPTHPRO).eval()
    with torch.no_grad():
        outputs = model(**proc(images=Image.fromarray(plate), return_tensors="pt"))
    r = proc.post_process_depth_estimation(outputs, target_sizes=[plate.shape[:2]])[0]
    return r["predicted_depth"].numpy().astype(np.float64), float(r["focal_length"])


def dav2(plate):
    """Metric depth from Depth Anything V2 (outdoor); no focal length."""
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    proc = AutoImageProcessor.from_pretrained(DAV2)
    model = AutoModelForDepthEstimation.from_pretrained(DAV2).eval()
    with torch.no_grad():
        outputs = model(**proc(images=Image.fromarray(plate), return_tensors="pt"))
    r = proc.post_process_depth_estimation(outputs, target_sizes=[plate.shape[:2]])[0]
    return r["predicted_depth"].numpy().astype(np.float64)


def sky_edge(plate):
    """Row of the strongest change in the row-mean colour (the sky/ground line) and how much it beats the runner-up."""
    m = plate.astype(np.float64).mean(axis=1)
    g = np.linalg.norm(m[1:] - m[:-1], axis=1)  # g[r]: change between rows r and r + 1
    r = int(g.argmax())
    rest = np.delete(g, range(max(0, r - 2), min(len(g), r + 3)))
    return {"horizon_v": r + 1.0, "strength_ratio": float(g[r] / max(rest.max(), 1e-9))}


def estimate(plate):
    """Every single estimate, keyed by method. Angles in degrees, rows in pixels (continuous, v down)."""
    h, w = plate.shape[:2]
    cx, cy = w / 2, h / 2
    est = {}

    depth, f = depthpro(plate)
    # Point map in camera coordinates (x right, y down, z forward) for the ground rows, plane fit.
    rows = ground_rows(h)
    v, u = np.meshgrid(rows + 0.5, np.arange(w) + 0.5, indexing="ij")
    z = depth[rows]
    pts = np.stack([(u - cx) * z / f, (v - cy) * z / f, z], axis=-1).reshape(-1, 3)
    rng = np.random.default_rng(0)
    n, d, share = plane_fit(pts[rng.choice(len(pts), min(20000, len(pts)), replace=False)], rng)
    if n[1] > 0:  # make n point up: up has negative y in camera coordinates (y down)
        n, d = -n, -d
    theta = math.atan2(-n[2], -n[1])  # up is (0, -cos theta, -sin theta) in camera coordinates
    est["depthpro_plane"] = {"f": f, "theta_deg": math.degrees(theta), "roll_deg": math.degrees(math.atan2(n[0], -n[1])),
                             "h": abs(d), "horizon_v": cy - f * math.tan(theta), "inlier_share": float(share)}
    vh, slope = line_fit(depth)
    est["depthpro_line"] = {"horizon_v": vh, "slope": slope}
    est["dav2_line"] = {"horizon_v": line_fit(dav2(plate))[0]}
    est["sky_edge"] = sky_edge(plate)
    return est


def combine(est, w, h):
    """f: median of the f estimates. Horizon: the sky edge when it is clear, else the median of the depth-based rows;
    theta from that row and f. h: the metric plane fit when plausible, else 1.6 m."""
    cx, cy = w / 2, h / 2
    f = float(np.median([e["f"] for e in est.values() if "f" in e]))
    rows = [e["horizon_v"] for e in est.values()]
    sky = est["sky_edge"]
    if sky["strength_ratio"] >= SKY_CLEAR:
        vh = sky["horizon_v"]
    else:
        vh = float(np.median([e["horizon_v"] for k, e in est.items() if k != "sky_edge"]))
    warnings = []
    if max(rows) - min(rows) > WARN_PX:
        warnings.append(f"horizon estimates differ by {max(rows) - min(rows):.1f} px: check the horizon by hand")
    roll = est["depthpro_plane"]["roll_deg"]
    if abs(roll) > 1:
        warnings.append(f"estimated roll {roll:.2f} deg; the page assumes none")
    cam_h, scale_source = est["depthpro_plane"]["h"], "depthpro plane fit (metric depth model)"
    if not 0.2 <= cam_h <= 50:
        cam_h, scale_source = 1.6, f"default 1.6 m (depthpro gave an implausible {cam_h:.3g} m)"
        warnings.append("camera height not measured: set the object size by hand")
    cam = {"f": f, "cx": cx, "cy": cy, "h": cam_h, "theta_deg": math.degrees(math.atan2(cy - vh, f))}
    return cam, warnings, scale_source


def main():
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("name")
    a = p.parse_args()
    out = os.path.join(ROOT, "data", "prepared", a.name)
    os.makedirs(out, exist_ok=True)

    w0, h0, fps, n = probe(a.video)
    w, h = target_size(w0, h0)
    assert w >= CODE_BITS * CODE_SQUARE, "the picture must be at least 256 px wide for the frame code"
    assert n <= 2 ** CODE_BITS, f"{n} frames: the 8-bit frame code counts only to 256 (8.5 s at 30 fps)"
    keep = set(np.linspace(0, n - 1, min(PLATE_FRAMES, n)).round().astype(int).tolist())
    plate = np.median(np.stack(read_frames(a.video, w, h, keep)), axis=0).round().astype(np.uint8)
    Image.fromarray(plate).save(f"{out}/plate.png")
    code_x = write_atlas(a.video, out, w, h, fps)
    codes = [read_code(f, code_x, h) for f in read_frames(f"{out}/atlas.mp4", w, h + BAND, range(2 ** CODE_BITS + 1))]
    n = len(codes)  # frames after the constant-rate conversion
    assert codes == list(range(n)), f"atlas frame codes do not read 0..{n - 1}"
    print(f"{a.video}: {w0}x{h0} -> {w}x{h}, {n} frames at {fps:g} fps; plate from {len(keep)} frames")

    est = estimate(plate)
    cam, warnings, scale_source = combine(est, w, h)
    for k, e in est.items():
        print(f"  {k:15s} " + "  ".join(f"{q}={x:.4g}" for q, x in e.items()))
    print("  camera          " + "  ".join(f"{q}={x:.4g}" for q, x in cam.items()))
    for line in warnings:
        print("  warning:", line)

    clip = {
        "name": a.name, "prepared": True, "source": os.path.basename(a.video),
        "width": w, "height": h, "fps": fps, "frames": n,
        "camera": cam, "scale_source": scale_source, "estimates": est, "warnings": warnings,
        "sun": None,
        "atlas": {"width": w, "height": h + BAND, "background": [0, 0, w, h],
                  "frame_code": [code_x, h, CODE_BITS * CODE_SQUARE, BAND],
                  "code_bits": CODE_BITS, "code_square": CODE_SQUARE},
    }
    with open(f"{out}/clip.json", "w") as fh:
        json.dump(clip, fh, indent=2)
    print(f"wrote {out}/atlas.mp4, plate.png, clip.json")


if __name__ == "__main__":
    main()
