# Prepares a background from a plain video for the live page: atlas.mp4 (background plus frame code),
# plate.png (the clean plate), clip.json with a camera estimated once from the plate and then frozen, light.json
# (prep/light.py: how the light changes over the video) and depth/rows.png (prep/depth.py: the ground rows for occlusion).
# Run: prep/.venv/bin/python prep/background.py <video> <name>      -> data/prepared/<name>/
# Conventions (render/README.md): camera at (0, h, 0) pitched down by theta, no roll; v = cy - f*tan(theta) is the horizon.
import argparse, hashlib, json, math, os, subprocess, sys

import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter1d

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "render"))
from encoding import CODE_SQUARE, ENCODE, TO_YUV, frame_code, read_code
import light

os.environ.setdefault("HF_HOME", os.path.join(ROOT, "data", "weights", "hf"))  # model weights stay in data/
MIN_SHORT, BAND, PLATE_FRAMES = 720, 512, 30
# shortcut: the frame code counts to 4096 (2 min 16 s at 30 fps), so a longer video is cut to its first 4096 frames, and
# the page holds the whole atlas in memory; upgrade (more bits, a server with Range requests) for longer backgrounds.
CODE_BITS = 12
MAX_FRAMES = 2 ** CODE_BITS
GROUND = 0.4      # the lower 40% of the picture is taken as ground
WARN_PX = 15      # horizon estimates further apart than this need the user's correction
SKY_CLEAR = 3     # the sky edge counts when it is this many times stronger than any other row change
MARGIN, BLOCKS, SPAN = 0.04, 16, 0.6   # sky edge: rows ignored at top and bottom, column blocks, share that must agree
MOTION_PX = 3     # a background drifting more than this is warned about (the page assumes a fixed camera)
AGREE_PX = 25     # horizon rows this close count as agreeing (confidence)
FOV_RANGE, FOV_DEFAULT = (35, 80), 55   # horizontal field of view in degrees of real and game cameras for such shots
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
    """Short side down to MIN_SHORT if larger (never below it: the course needs 720 lines); both sides even."""
    k = min(1.0, MIN_SHORT / min(w, h))
    return round(w * k / 2) * 2, round(h * k / 2) * 2


def read_frames(video, w, h, n):
    """The first n frames as RGB arrays of size w x h, one at a time."""
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", video, "-frames:v", str(n), "-vf", f"scale={w}:{h}", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    while chunk := p.stdout.read(w * h * 3):
        yield np.frombuffer(chunk, np.uint8).reshape(h, w, 3)
    assert p.wait() == 0, f"ffmpeg could not read {video}"


def write_atlas(video, out, w, h, fps):
    """Background on rows 0..h-1, a black band of BAND rows below it, the frame code at its right end."""
    code_x = w - CODE_BITS * CODE_SQUARE
    graph = f"fps={fps},scale={w}:{h},format=rgb24,pad={w}:{h + BAND}:0:0:black,{frame_code(code_x, h, CODE_BITS)},{TO_YUV}"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-vf", graph, "-frames:v", str(MAX_FRAMES), *ENCODE,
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


def dav2(plate, repo=DAV2):
    """Metric depth from Depth Anything V2 (outdoor); no focal length. Another repo: that model's output (prep/depth.py)."""
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    proc = AutoImageProcessor.from_pretrained(repo)
    model = AutoModelForDepthEstimation.from_pretrained(repo).eval()
    with torch.no_grad():
        outputs = model(**proc(images=Image.fromarray(plate), return_tensors="pt"))
    r = proc.post_process_depth_estimation(outputs, target_sizes=[plate.shape[:2]])[0]
    return r["predicted_depth"].numpy().astype(np.float64)


def sky_edge(plate):
    """Row of the strongest change in the row-mean colour (the sky/ground line) that spans most of the width, and how much
    it beats any other row change. The top and bottom MARGIN of the rows and dark rows of one colour (letterbox bars) are
    ignored; a row spans a column block when the block's own colour changes at least half as much within 3 rows."""
    p = plate.astype(np.float64)
    h, w = p.shape[:2]
    m = p.mean(axis=1)
    g = np.linalg.norm(m[1:] - m[:-1], axis=1)  # g[r]: change between rows r and r + 1
    b = p[:, :w // BLOCKS * BLOCKS].reshape(h, BLOCKS, -1, 3).mean(axis=2)
    gb = maximum_filter1d(np.linalg.norm(b[1:] - b[:-1], axis=2), 7, axis=0)
    span = (gb >= 0.5 * g[:, None]).mean(axis=1)
    # shortcut: only dark bars count, because a flat rendered sky is one colour too; upgrade if light bars turn up.
    bar = (p.std(axis=1).max(axis=1) < 2) & (m.max(axis=1) < 24)
    ok = ~bar[:-1] & ~bar[1:]
    margin = round(MARGIN * h)
    ok[:margin] = ok[h - 1 - margin:] = False
    r = int(np.where(ok & (span >= SPAN), g, -1).argmax())
    if not (ok[r] and span[r] >= SPAN):  # no edge across the picture
        return {"horizon_v": r + 1.0, "strength_ratio": 0.0, "span": float(span[r])}
    rest = np.where(ok, g, 0)
    rest[max(0, r - 2):r + 3] = 0
    return {"horizon_v": r + 1.0, "strength_ratio": float(g[r] / max(rest.max(), 1e-9)), "span": float(span[r])}


def camera_motion(frames, plate):
    """Largest shift in pixels of any frame against the plate, by phase correlation of the grey pictures (whole pixels)."""
    h, w = plate.shape[:2]
    win = np.outer(np.hanning(h), np.hanning(w))
    ref = np.conj(np.fft.rfft2(plate.mean(axis=2) * win))
    worst = 0.0
    for fr in frames:
        c = np.fft.rfft2(fr.mean(axis=2) * win) * ref
        r = np.fft.irfft2(c / (np.abs(c) + 1e-9), (h, w))
        dy, dx = np.unravel_index(r.argmax(), r.shape)
        worst = max(worst, math.hypot((dy + h // 2) % h - h // 2, (dx + w // 2) % w - w // 2))
    return worst


def cached(path, run):
    """The model's outputs from path if saved there, else run() and save them (float32 arrays, as the models give)."""
    if os.path.exists(path):
        z = np.load(path)
        return [z[k].astype(np.float64) for k in sorted(z.files)]
    out = run()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, *[np.asarray(x, np.float32) for x in out])
    return [np.asarray(x, np.float64) for x in out]


def dav2_cached(plate, cache, repo=DAV2):
    """Depth Anything V2 on the plate, kept in the folder cache under a hash of the plate (background.py, depth.py and
    gbuffer.py all need it for the same plate)."""
    key = hashlib.sha1(plate.tobytes()).hexdigest()[:8]
    name = "dav2" if repo == DAV2 else repo.split("/")[-1].lower()
    return cached(f"{cache}/{name}-{key}.npz", lambda: [dav2(plate, repo)])[0]


def input_record(video):
    s = os.stat(video)
    return {"path": os.path.realpath(video), "size": s.st_size, "mtime": s.st_mtime}


def check_input(folder, video, force, setup=None):
    """The version for the folder's clip.json: the recorded one, or one more when another input was recorded and force is
    given (the saved set-up web/clips/<setup>.json, default <folder name>, is then removed). Stops when another input was
    recorded and force is not given, so a reused name cannot show the old video or the old set-up."""
    path = f"{folder}/clip.json"
    old = json.load(open(path)) if os.path.exists(path) else {}
    if old and "input" not in old:
        print(f"warning: {folder} was made before inputs were recorded, so it cannot be checked against {video}; "
              "if it was made from another video, run again with --force")
    if old.get("input", input_record(video)) == input_record(video):
        return old.get("version", 1)
    if not force:
        sys.exit(f"{folder} was made from {old['input']['path']}, not from {os.path.realpath(video)} (or that file changed "
                 "since): use another --name, or --force to replace it (this also removes its saved set-up)")
    settings = os.path.join(ROOT, "web", "clips", f"{setup or os.path.basename(folder)}.json")
    if os.path.exists(settings):
        os.remove(settings)
        print(f"removed the saved set-up {settings}")
    return old.get("version", 1) + 1


def estimate(plate, cache):
    """Every single estimate, keyed by method. Angles in degrees, rows in pixels (continuous, v down).
    The depth models' outputs are kept in the folder cache, under a hash of the plate."""
    h, w = plate.shape[:2]
    cx, cy = w / 2, h / 2
    est = {}

    key = hashlib.sha1(plate.tobytes()).hexdigest()[:8]
    depth, f = cached(f"{cache}/depthpro-{key}.npz", lambda: depthpro(plate))
    f = float(f)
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
    est["dav2_line"] = {"horizon_v": line_fit(dav2_cached(plate, cache))[0]}
    est["sky_edge"] = sky_edge(plate)
    return est


def fov_deg(f, w):
    return math.degrees(2 * math.atan(w / 2 / f))


def combine(est, w, h):
    """Confidence is high when a clear sky edge has a depth-based row within AGREE_PX of it, or the depth-based rows
    agree within AGREE_PX. High: f is the median of the f estimates (the default field of view when outside the usual
    range); the horizon is the sky edge when it is clear, else the median of the depth-based rows; h is the metric plane
    fit when plausible, else 1.6 m. Low: a plausible start instead, from no single doubtful number: the median of all
    rows, the default field of view, h 1.6 m and occlusion off. theta follows from the horizon row and f.
    Returns the camera, the warnings, where h came from, and the fields for clip.json."""
    cx, cy = w / 2, h / 2
    f = float(np.median([e["f"] for e in est.values() if "f" in e]))
    sky = est["sky_edge"]
    depth_rows = [e["horizon_v"] for k, e in est.items() if k != "sky_edge"]
    rows = depth_rows + ([sky["horizon_v"]] if sky["strength_ratio"] > 0 else [])  # 0: no edge across the picture
    clear = sky["strength_ratio"] >= SKY_CLEAR
    high = (clear and min(abs(r - sky["horizon_v"]) for r in depth_rows) <= AGREE_PX
            or max(depth_rows) - min(depth_rows) <= AGREE_PX)
    fields = {"confidence": "high" if high else "low", "horizon_spread_px": float(max(rows) - min(rows))}
    warnings = []
    f_default = w / 2 / math.tan(math.radians(FOV_DEFAULT) / 2)
    if high and not FOV_RANGE[0] <= fov_deg(f, w) <= FOV_RANGE[1]:
        warnings.append(f"estimated field of view {fov_deg(f, w):.0f} deg is outside {FOV_RANGE[0]}..{FOV_RANGE[1]}: "
                        f"using {FOV_DEFAULT} deg")
        f = f_default
    if not high:
        f, vh = f_default, float(np.median(rows))
        fields["occlusion"] = "off"
        warnings.append(f"camera uncertain (horizon estimates {min(rows):.0f} to {max(rows):.0f}): started from their "
                        f"median, {FOV_DEFAULT} deg field of view, 1.6 m and the metric depth test off (hiding by "
                        "ground row does not use the camera)")
    elif clear:
        vh = sky["horizon_v"]
    else:
        vh = float(np.median(depth_rows))
    if high and max(rows) - min(rows) > WARN_PX:
        warnings.append(f"horizon estimates differ by {max(rows) - min(rows):.1f} px: check the horizon by hand")
    roll = est["depthpro_plane"]["roll_deg"]
    if abs(roll) > 1:
        warnings.append(f"estimated roll {roll:.2f} deg; the page assumes none")
    cam_h, scale_source = est["depthpro_plane"]["h"], "depthpro plane fit (metric depth model)"
    if not high:
        cam_h, scale_source = 1.6, "default 1.6 m (camera uncertain)"
    elif not 0.2 <= cam_h <= 50:
        cam_h, scale_source = 1.6, f"default 1.6 m (depthpro gave an implausible {cam_h:.3g} m)"
        warnings.append("camera height not measured: set the object size by hand")
    cam = {"f": f, "cx": cx, "cy": cy, "h": cam_h, "theta_deg": math.degrees(math.atan2(cy - vh, f))}
    return cam, warnings, scale_source, fields


def main():
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("name")
    p.add_argument("--force", action="store_true", help="replace a folder made from another video")
    a = p.parse_args()
    out = os.path.join(ROOT, "data", "prepared", a.name)
    version = check_input(out, a.video, a.force)
    os.makedirs(out, exist_ok=True)

    w0, h0, fps, n = probe(a.video)
    w, h = target_size(w0, h0)
    assert w >= CODE_BITS * CODE_SQUARE, f"the picture must be at least {CODE_BITS * CODE_SQUARE} px wide for the frame code"
    if n > MAX_FRAMES:
        print(f"warning: {n} frames; only the first {MAX_FRAMES} ({MAX_FRAMES / fps:.1f} s) are used, "
              f"because the {CODE_BITS}-bit frame code counts only to {MAX_FRAMES}")
        n = MAX_FRAMES
    keep = set(np.linspace(0, n - 1, min(PLATE_FRAMES, n)).round().astype(int).tolist())
    plate = [f for i, f in enumerate(read_frames(a.video, w, h, max(keep) + 1)) if i in keep]
    plate = np.median(np.stack(plate), axis=0).round().astype(np.uint8)
    Image.fromarray(plate).save(f"{out}/plate.png")
    code_x = write_atlas(a.video, out, w, h, fps)
    codes = []

    def pictures():  # the atlas frame by frame, reading each frame code on the way
        for f in read_frames(f"{out}/atlas.mp4", w, h + BAND, MAX_FRAMES + 1):
            codes.append(read_code(f, code_x, h, CODE_BITS))
            yield f[:h]
    motion = camera_motion(pictures(), plate)
    n = len(codes)  # frames after the constant-rate conversion
    assert codes == list(range(n)), f"atlas frame codes do not read 0..{n - 1}"
    print(f"{a.video}: {w0}x{h0} -> {w}x{h}, {n} frames at {fps:g} fps; plate from {len(keep)} frames")

    est = estimate(plate, f"{out}/cache")
    cam, warnings, scale_source, fields = combine(est, w, h)
    for k, e in est.items():
        print(f"  {k:15s} " + "  ".join(f"{q}={x:.4g}" for q, x in e.items()))
    print("  camera          " + "  ".join(f"{q}={x:.4g}" for q, x in cam.items()) + f"  confidence={fields['confidence']}")
    if motion > MOTION_PX:
        warnings.append(f"the camera moves up to {motion:.0f} px against the plate; the page assumes a fixed camera")
    print(f"  camera motion   {motion:.1f} px")
    for line in warnings:
        print("  warning:", line)

    clip = {
        "name": a.name, "prepared": True, "source": os.path.basename(a.video), "input": input_record(a.video),
        "version": version,
        "width": w, "height": h, "fps": fps, "frames": n,
        "camera": cam, **fields, "camera_motion_px": motion, "scale_source": scale_source, "estimates": est, "warnings": warnings,
        "sun": None,
        "atlas": {"width": w, "height": h + BAND, "background": [0, 0, w, h],
                  "frame_code": [code_x, h, CODE_BITS * CODE_SQUARE, BAND],
                  "code_bits": CODE_BITS, "code_square": CODE_SQUARE},
    }
    with open(f"{out}/clip.json", "w") as fh:
        json.dump(clip, fh, indent=2)
    print(f"wrote {out}/atlas.mp4, plate.png, clip.json")
    light.run(out)
    from depth import write_rows  # depth.py imports this file
    write_rows(out)
    import shadow  # the object's first shadow from the scene's own (prep/shadow.py), with the camera just estimated
    shadow.run(out, a.name)


if __name__ == "__main__":
    main()
