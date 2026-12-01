"""Pure helpers shared by renderer, QC and tests. No simulator needed.

Conventions (CARLA / Unreal): world x forward, y right, z up, metres; rotations in
degrees (pitch, yaw, roll). A pose is [x, y, z, pitch, yaw, roll].
"""

import json
import math
import os
import subprocess
import threading
import queue

import numpy as np

W, H = 1280, 720
FPS = 30
N_FRAMES = 300
SETTLE_TICKS = 60  # ticks between spawning everything and the first recorded frame
# Town10HD needs longer: with 60 its colour still drifts between runs for ~75 more ticks
SETTLE_TICKS_BY_MAP = {"Town10HD_Opt": 150, "Town10HD": 150}


def settle_ticks_for(map_name):
    return SETTLE_TICKS_BY_MAP.get(map_name, SETTLE_TICKS)


STD_STREAMS = ["rgb", "depth", "normals", "instance", "gbuffer_a", "gbuffer_b", "gbuffer_c"]
BASE_STREAMS = ["rgb", "depth", "normals", "instance"]
DERIVED_STREAMS = ["mask", "object_on_green"]
GREEN = (0, 255, 0)  # RGB of the uniform background in object_on_green


# ---------------------------------------------------------------- decoding

LINEAR8_DEPTH_ENCODING = "linear8_0_100m"
LINEAR8_DEPTH_MAX_M = 100.0


def _depth_encoding_name(encoding):
    if isinstance(encoding, dict):
        if "encoding" not in encoding:
            raise ValueError("depth metadata must name its encoding")
        name = encoding["encoding"]
        if name == LINEAR8_DEPTH_ENCODING:
            if "range_m" in encoding and list(encoding["range_m"]) != [0.0, LINEAR8_DEPTH_MAX_M]:
                raise ValueError("linear8 depth has one fixed range: 0 to 100 metres")
            if "metres_per_code" in encoding and not math.isclose(
                float(encoding["metres_per_code"]), LINEAR8_DEPTH_MAX_M / 255.0, rel_tol=1e-7, abs_tol=0.0
            ):
                raise ValueError("linear8 depth must use 100/255 metres per code")
        return name
    return encoding


def depth_encoding(run):
    """Explicit stored depth encoding, or None for legacy CARLA 24-bit depth."""
    return ((run or {}).get("storage") or {}).get("depth")


def depth_to_metres(bgr, encoding=None):
    """Decode depth to float32 metres; omitted encoding always means CARLA's 24-bit bytes.

    ``linear8_0_100m`` is the one fixed compact encoding: q=0..255 maps to 0..100 m.
    A normal BGR video reader repeats q in its channels, so use the B channel; a
    single grayscale plane is accepted too. Stored values beyond 100 m were clipped
    by the exporter and decode as 100 m. Never infer the encoding from grey pixels.
    """
    name = _depth_encoding_name(encoding)
    if name == LINEAR8_DEPTH_ENCODING:
        q = np.asarray(bgr)
        if q.ndim >= 3:
            q = q[..., 0]
        return (q.astype(np.float32) * (LINEAR8_DEPTH_MAX_M / 255.0)).astype(np.float32)
    if name not in (None, "carla24", "carla24_0_1000m"):
        raise ValueError("unsupported depth encoding: %r" % name)
    a = bgr.astype(np.float64)
    return (1000.0 * (a[..., 2] + a[..., 1] * 256.0 + a[..., 0] * 65536.0) / (256.0**3 - 1.0)).astype(np.float32)


def instance_ids(bgr):
    """Instance image (B, G, R byte order) -> instance id = G + 256 * B (int32)."""
    return bgr[..., 1].astype(np.int32) + 256 * bgr[..., 0].astype(np.int32)


def object_mask(bgr, actor_id):
    """Boolean mask of pixels whose instance id equals the actor id."""
    return (bgr[..., 1] == (actor_id & 0xFF)) & (bgr[..., 0] == ((actor_id >> 8) & 0xFF))


def object_on_green(rgb_bgr, mask):
    """Composite colour where mask, uniform green elsewhere (B, G, R byte order)."""
    import cv2

    out = np.empty_like(rgb_bgr)
    out[...] = (GREEN[2], GREEN[1], GREEN[0])
    cv2.copyTo(rgb_bgr, mask.view(np.uint8), out)
    return out


def normals_to_vectors(bgr, stream="normals"):
    """Normals image -> world-frame vectors in [-1, 1], order (x, y, z), CARLA/UE world axes.
    stream "normals" (the normals camera, normals.mkv): world (x, y, z) = (n_R, -n_G, n_B), its y
    axis is stored negated (measured: docs/dataset.md section 6). stream "gbuffer_a" (GBufferA):
    world (x, y, z) = (n_R, n_G, n_B). n = byte / 255 * 2 - 1."""
    if stream not in ("normals", "gbuffer_a"):
        raise ValueError("stream must be 'normals' or 'gbuffer_a', got %r" % (stream,))
    v = bgr[..., [2, 1, 0]].astype(np.float32) / 255.0 * 2.0 - 1.0
    if stream == "normals":
        v[..., 1] *= -1.0
    return v


# ---------------------------------------------------------------- geometry


def pinhole_intrinsics(fov_deg, w=W, h=H):
    """CARLA perspective camera: fov is horizontal; square pixels; centre principal point."""
    f = w / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    return np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]])


def fisheye_focal(fov_deg, w=W, h=H):
    """Equidistant model r = f * theta. Measured on this build (fov 150, 1280x720): the
    fov spans the image HEIGHT, i.e. the image circle has diameter min(w, h)."""
    return (min(w, h) / 2.0) / (math.radians(fov_deg) / 2.0)


def pose_matrix(pose):
    """[x, y, z, pitch, yaw, roll] -> 4x4 local-to-world matrix (same formula as carla.Transform.get_matrix)."""
    x, y, z, pitch, yaw, roll = pose
    cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    cr, sr = math.cos(math.radians(roll)), math.sin(math.radians(roll))
    cp, sp = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    return np.array(
        [
            [cp * cy, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr, x],
            [sy * cp, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr, y],
            [sp, -cp * sr, cp * cr, z],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


def world_to_camera(points, cam_pose):
    """World points (N, 3) -> camera optical frame (right, down, forward)."""
    m = np.linalg.inv(pose_matrix(cam_pose))
    p = np.c_[np.asarray(points, dtype=np.float64), np.ones(len(points))] @ m.T
    return np.stack([p[:, 1], -p[:, 2], p[:, 0]], axis=1)


def project(points, cam_pose, cam):
    """Project world points into pixels. cam is a camera entry of the spec
    (needs 'fov' and 'model'). Returns (uv (N, 2), in_front (N,))."""
    c = world_to_camera(points, cam_pose)
    front = c[:, 2] > 0.05
    if cam.get("model", "pinhole") == "fisheye":
        f = fisheye_focal(cam["fov"])
        r_xy = np.hypot(c[:, 0], c[:, 1])
        theta = np.arctan2(r_xy, c[:, 2])
        scale = np.where(r_xy > 1e-9, f * theta / np.maximum(r_xy, 1e-9), 0.0)
        uv = np.stack([W / 2.0 + c[:, 0] * scale, H / 2.0 + c[:, 1] * scale], axis=1)
        front = theta < math.radians(cam["fov"]) / 2.0
    else:
        k = pinhole_intrinsics(cam["fov"])
        z = np.where(front, c[:, 2], 1.0)
        uv = np.stack([k[0, 0] * c[:, 0] / z + k[0, 2], k[1, 1] * c[:, 1] / z + k[1, 2]], axis=1)
    return uv, front


def anchor_to_world(anchor, ahead, side):
    """Anchor frame (ahead along anchor yaw, side to its right) -> world (x, y)."""
    yaw = math.radians(anchor["yaw"])
    fx, fy = math.cos(yaw), math.sin(yaw)
    rx, ry = -math.sin(yaw), math.cos(yaw)
    return anchor["x"] + ahead * fx + side * rx, anchor["y"] + ahead * fy + side * ry


def path_at(keys, t):
    """Piecewise-linear path. keys: [[tick, x, y], ...] sorted by tick; holds the
    end values outside the range. Returns (x, y)."""
    if t <= keys[0][0]:
        return keys[0][1], keys[0][2]
    for (t0, x0, y0), (t1, x1, y1) in zip(keys[:-1], keys[1:]):
        if t <= t1:
            a = 0.0 if t1 == t0 else (t - t0) / float(t1 - t0)
            return x0 + a * (x1 - x0), y0 + a * (y1 - y0)
    return keys[-1][1], keys[-1][2]


def walker_segments(keys):
    """Path keyframes -> walker controls [(start_tick, dir_x, dir_y, speed_mps)].
    A segment with no displacement becomes a stop (speed 0)."""
    out = []
    for (t0, x0, y0), (t1, x1, y1) in zip(keys[:-1], keys[1:]):
        d = math.hypot(x1 - x0, y1 - y0)
        dt = (t1 - t0) / float(FPS)
        if d < 1e-6 or dt <= 0:
            out.append((t0, 0.0, 0.0, 0.0))
        else:
            out.append((t0, (x1 - x0) / d, (y1 - y0) / d, d / dt))
    out.append((keys[-1][0], 0.0, 0.0, 0.0))
    return out


def dilate(mask, radius):
    import cv2

    if radius <= 0:
        return mask.copy()
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.dilate(mask.astype(np.uint8), k) > 0


# ---------------------------------------------------------------- video I/O


class LossyStorageError(ValueError):
    """An exact capture check was requested on compact, lossy RGB storage."""


def _compact_storage(storage):
    return (
        storage.get("profile") in ("gencompositor", "all_lossy")
        or storage.get("lossy") is True
        or storage.get("lossy_scene_rgb") is True
    )


def stream_path(run_dir, cam, stream, run=None):
    """Resolve a logical stream using run.json's file map, then existing MKV/MP4 files.

    Explicit mappings are relative to the camera directory and remain authoritative
    even when a mapped file is missing. Unmapped absent streams retain the historical
    .mkv path so callers report a missing source rather than inventing an MP4 path.
    """
    run_dir = os.fspath(run_dir)
    if run is None:
        rp = os.path.join(run_dir, "run.json")
        run = load_json(rp) if os.path.isfile(rp) else {}
    name = ((run.get("stream_files") or {}).get(cam) or {}).get(stream)
    cam_dir = os.path.abspath(os.path.join(run_dir, cam))
    if name is not None:
        if not isinstance(name, str) or os.path.isabs(name):
            raise ValueError("stream file must be relative to its camera directory: %r" % name)
        path = os.path.abspath(os.path.join(cam_dir, name))
        if os.path.commonpath([cam_dir, path]) != cam_dir:
            raise ValueError("stream file escapes its camera directory: %r" % name)
        return path
    path = os.path.join(run_dir, cam, stream + ".mkv")
    if os.path.isfile(path):
        return path
    mp4 = os.path.join(run_dir, cam, stream + ".mp4")
    return mp4 if os.path.isfile(mp4) else path


def lossy_rgb_run(run_dir, run=None):
    """Whether a run stores compact RGB rather than the lossless capture."""
    if run is None:
        rp = os.path.join(run_dir, "run.json")
        run = load_json(rp) if os.path.isfile(rp) else {}
    storage = run.get("storage") or {}
    if _compact_storage(storage):
        return True
    cams = set((run.get("streams") or {}).keys()) | set((run.get("stream_files") or {}).keys())
    if os.path.isdir(run_dir):
        cams.update(c for c in os.listdir(run_dir) if c.startswith("cam") and os.path.isdir(os.path.join(run_dir, c)))
    return any(os.path.splitext(stream_path(run_dir, c, "rgb", run))[1].lower() == ".mp4" for c in cams)


def require_lossless_capture(path, operation="capture QC"):
    """Reject exact checks or foreground rewrites on a compact take/run.

    Capture reports in compact exports describe the original lossless capture.
    Recomputing them from lossy RGB would replace that provenance with different
    pixel comparisons. Some compact profiles also approximate auxiliary streams.
    """
    path = os.fspath(path)
    meta_path = os.path.join(path, "meta.json")
    meta = load_json(meta_path) if os.path.isfile(meta_path) else {}
    storage = meta.get("storage") or {}
    compact = _compact_storage(storage)
    if os.path.isdir(os.path.join(path, "comp")) or meta:
        dirs = [os.path.normpath(os.path.join(path, meta.get("comp_dir", "comp")))]
        if meta.get("bg_dir"):
            dirs.append(os.path.normpath(os.path.join(path, meta["bg_dir"])))
    else:
        dirs = [path]
    if compact or any(lossy_rgb_run(d) for d in dirs):
        raise LossyStorageError(
            "%s requires the original lossless capture, not compact lossy RGB; "
            "use the preserved capture_qc.json/qc.json reports in the export" % operation
        )


def ffmpeg_writer_cmd(path, w=W, h=H, fps=FPS, preset="faster"):
    return [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "%dx%d" % (w, h),
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264rgb",
        "-crf",
        "0",
        "-preset",
        preset,
        "-threads",
        "4",
        path,
    ]


class StreamWriter:
    """Lossless writer fed (H, W, 3) uint8 frames in B, G, R byte order, through a
    background thread so that the simulator loop is not blocked by the encoder."""

    def __init__(self, path, preset="faster", max_queue=60):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path = path
        self.count = 0
        self.proc = subprocess.Popen(
            ffmpeg_writer_cmd(path, preset=preset), stdin=subprocess.PIPE, stderr=subprocess.PIPE
        )
        self.q = queue.Queue(max_queue)
        self.err = None
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        while True:
            a = self.q.get()
            if a is None:
                break
            try:
                self.proc.stdin.write(a.tobytes())
            except Exception as e:  # keep draining so the producer never blocks forever
                self.err = e

    def write(self, a):
        assert a.shape == (H, W, 3) and a.dtype == np.uint8, (a.shape, a.dtype)
        self.q.put(np.ascontiguousarray(a))
        self.count += 1

    def close(self):
        self.q.put(None)
        self.t.join()
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        rc = self.proc.wait()
        err = self.proc.stderr.read().decode(errors="replace")
        self.proc.stderr.close()
        if rc != 0 or self.err is not None:
            raise RuntimeError("encoder failed for %s: rc=%s %s %s" % (self.path, rc, self.err, err))
        return self.count


def read_frames(path, w=W, h=H):
    """Yield decoded frames (H, W, 3) uint8, B, G, R byte order."""
    p = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    n = w * h * 3
    try:
        while True:
            buf = p.stdout.read(n)
            if len(buf) < n:
                if buf:
                    raise RuntimeError("truncated frame in %s" % path)
                break
            yield np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3)
    finally:
        p.stdout.close()
        rc = p.wait()
        err = p.stderr.read().decode(errors="replace").strip()
        p.stderr.close()
    if rc != 0 or err:
        raise RuntimeError("decode error in %s: rc=%s %s" % (path, rc, err))


def read_frames_at(path, indices, w=W, h=H):
    """Decode once, return {index: frame} for the requested indices."""
    want, out = set(indices), {}
    for i, f in enumerate(read_frames(path, w, h)):
        if i in want:
            out[i] = f.copy()
            if len(out) == len(want):
                break
    return out


def depth_frames(run_dir, cam, run=None, w=W, h=H):
    """Yield metric depth from the run's explicit encoding and mapped depth MKV/MP4.

    Legacy runs without storage.depth retain CARLA's packed 24-bit interpretation.
    Width and height default to the capture dimensions; small fixtures can override
    them explicitly. The fixed compact model input itself is simply q/255.
    """
    if run is None:
        rp = os.path.join(run_dir, "run.json")
        run = load_json(rp) if os.path.isfile(rp) else {}
    encoding = depth_encoding(run)
    path = stream_path(run_dir, cam, "depth", run)
    for frame in read_frames(path, w, h):
        yield depth_to_metres(frame, encoding)


def pair_stats(bg, comp, mask, dilate_px=25):
    """Outside a dilated object mask: fraction identical and fraction differing by > 8 levels."""
    out = ~dilate(mask, dilate_px)
    d = np.abs(bg.astype(np.int16) - comp.astype(np.int16)).max(axis=2)[out]
    return float((d == 0).mean()), float((d > 8).mean())


# ---------------------------------------------------------------- colour sanity
# The simulator sometimes renders corrupt colour (neon magenta / blue, glitter, blown
# out to white) while depth and masks stay correct. Two statistics per colour frame:
#   neon: share of pixels with HSV saturation > 0.5, value > 0.6, hue 170-330 deg
#         (the investigator's guard; OpenCV hue units are degrees / 2)
#   clip: share of ALL pixels that are blown out (any channel >= 250) AND not sky, the sky
#         taken from the semantic tag of the same camera's instance stream (R byte, tag 11).
#         Sky is excluded because a wide view towards a low sun legitimately clips its sky
#         (pilot3 t052, wide cam3 on grass_yard: 5.7 % clipped, 99.7 % of it tag 11).
# Thresholds (tuner, 2026-11-11, table in docs/team/report_tuner.md): non-sky clip on every
# sampled frame of 99 clean streams (all pilots, faulttest; incl. fisheye) at most 0.92 %;
# the four corrupt city backgrounds of the builder's run 2 (measured on contact-sheet tiles)
# 51-89 %. Limit 10 %: 11x the clean maximum, 5x below the corrupt minimum.
# Without an instance image the clip share falls back to all pixels (stricter).
COLOUR_CHECK_EVERY = 30
NEON_MAX = 0.03
CLIP_MAX = 0.10
SKY_TAG = 11


def colour_stats(bgr, instance=None):
    """-> (neon, clip_nonsky, clip_all). instance: the camera's instance image (B, G, R = tag)."""
    import cv2

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    neon = (h >= 85) & (h <= 165) & (s > 127) & (v > 153)
    clip = bgr.max(axis=2) >= 250
    clip_all = float(clip.mean())
    if instance is None:
        return float(neon.mean()), clip_all, clip_all
    return float(neon.mean()), float((clip & (instance[..., 2] != SKY_TAG)).mean()), clip_all


def colour_problems(samples, neon_max=None, clip_max=None):
    """samples: {cam: [[frame, neon, clip_nonsky(, clip_all)], ...]} -> list of problem strings."""
    neon_max = NEON_MAX if neon_max is None else neon_max
    clip_max = CLIP_MAX if clip_max is None else clip_max
    out = []
    for cam, rows in sorted(samples.items()):
        for row in rows:
            i, neon, clip = row[:3]
            if neon > neon_max or clip > clip_max:
                out.append(
                    "%s frame %d: colour corrupt? neon %.2f %%, clipped outside the sky %.1f %%"
                    % (cam, i, 100 * neon, 100 * clip)
                )
    return out


# Fault injection, for testing the runner's corruption recovery only. OFF unless the
# environment variable is set. Value: comma-separated "take_id:N" entries; the colour
# check of that take's composite run then reports corrupt on attempts 1..N ("all" =
# every attempt). The runner passes the attempt number in ATTEMPT_ENV to render.py;
# without it (warm-up, manual render.py calls) nothing is injected.
FAULT_ENV = "COLLECT_FAULT_COLOUR"
ATTEMPT_ENV = "COLLECT_ATTEMPT"


def parse_fault_spec(value):
    """'t001:1,t002:all' -> {'t001': 1, 't002': None} (None = every attempt)."""
    out = {}
    for item in (value or "").split(","):
        item = item.strip()
        if not item:
            continue
        tid, _, n = item.partition(":")
        n = n.strip() or "1"
        out[tid.strip()] = None if n == "all" else int(n)
    return out


def fault_injected(take_id, attempt, value):
    """True if the fault spec `value` asks for a corrupt colour report on this take and attempt."""
    if attempt is None or not value:
        return False
    spec = parse_fault_spec(value)
    if take_id not in spec:
        return False
    n = spec[take_id]
    return n is None or int(attempt) <= n


# A pair is broken when, for a camera, the MEDIAN over sampled frames of the share of
# outside-mask pixels differing by > 8 levels exceeds this. Measured: good pairs 0.3 to
# 4.5 % per frame (a near car's shadow reaches 11.6 % in single frames); broken pairs
# (tone shift, corruption) 16 to 99.9 % in every frame.
PAIR_BROKEN_GT8 = 0.10
QUICK_SAMPLES = 7


def quick_pair_check(bg_dir, comp_dir, cams, n, samples=None):
    """Fast pair check after rendering, a few frames per camera. Returns a list of warnings
    (dicts: check, camera, run, median_gt8, per_frame_gt8, frames, limit, message); empty if fine.
    Colour is not re-checked here: render.py checks every 30th frame of every camera and run."""
    require_lossless_capture(bg_dir, "pair QC")
    require_lossless_capture(comp_dir, "pair QC")
    from concurrent.futures import ThreadPoolExecutor

    idx = samples or sorted({int(round(k * (n - 1) / float(QUICK_SAMPLES - 1))) for k in range(QUICK_SAMPLES)})
    jobs = {}
    mask_name = visible_names_on_disk(comp_dir, cams[0])[0] if cams else "mask"
    with ThreadPoolExecutor(12) as ex:
        for c in cams:
            for tag, path in (
                ("bg", stream_path(bg_dir, c, "rgb")),
                ("comp", stream_path(comp_dir, c, "rgb")),
                ("mask", stream_path(comp_dir, c, mask_name)),
            ):
                jobs[(c, tag)] = ex.submit(read_frames_at, path, idx)
        frames = {k: f.result() for k, f in jobs.items()}
    out = []
    for c in cams:
        gt8s = []
        for i in idx:
            b, k, m = frames[(c, "bg")][i], frames[(c, "comp")][i], frames[(c, "mask")][i][..., 0] > 127
            gt8s.append(pair_stats(b, k, m)[1])
        med = float(np.median(gt8s))
        if med > PAIR_BROKEN_GT8:
            out.append(
                {
                    "check": "pair",
                    "camera": c,
                    "run": "bg+comp",
                    "median_gt8": round(med, 4),
                    "per_frame_gt8": [round(g, 4) for g in gt8s],
                    "frames": idx,
                    "limit": PAIR_BROKEN_GT8,
                    "message": "%s: pair broken? median %.1f %% of outside pixels differ by > 8 levels (limit %.0f %%)"
                    % (c, 100 * med, 100 * PAIR_BROKEN_GT8),
                }
            )
    return out


def colour_warnings(run, run_name):
    """Structured colour warnings from a run.json's colour_check (one per camera, worst frame)."""
    out = []
    cc = (run or {}).get("colour_check") or {}
    for cam, rows in sorted((cc.get("samples") or {}).items()):
        bad = [r for r in rows if r[1] > NEON_MAX or r[2] > CLIP_MAX]
        if bad:
            w = max(bad, key=lambda r: max(r[1] / NEON_MAX, r[2] / CLIP_MAX))
            out.append(
                {
                    "check": "colour",
                    "camera": cam,
                    "run": run_name,
                    "frames_flagged": len(bad),
                    "frames_sampled": len(rows),
                    "worst_frame": w[0],
                    "neon": w[1],
                    "clip_nonsky": w[2],
                    "clip_all": w[3] if len(w) > 3 else None,
                    "limit_neon": NEON_MAX,
                    "limit_clip_nonsky": CLIP_MAX,
                    "message": "%s %s: colour corrupt? %d of %d sampled frames flagged, worst f%d neon %.2f %% (limit %.0f %%), "
                    "clipped outside the sky %.1f %% (limit %.0f %%)"
                    % (
                        run_name,
                        cam,
                        len(bad),
                        len(rows),
                        w[0],
                        100 * w[1],
                        100 * NEON_MAX,
                        100 * w[2],
                        100 * CLIP_MAX,
                    ),
                }
            )
    if cc.get("injected_fault"):
        out.append(
            {
                "check": "colour",
                "camera": "-",
                "run": run_name,
                "injected_fault": True,
                "message": "%s: INJECTED FAULT (test switch)" % run_name,
            }
        )
    return out


def read_frame(path, index, w=W, h=H):
    """Decode a single frame by index (decodes from the start; fine for QC sheets)."""
    for i, f in enumerate(read_frames(path, w, h)):
        if i == index:
            return f.copy()
    raise IndexError("%s has no frame %d" % (path, index))


def save_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1)
    os.replace(tmp, path)


def load_json(path):
    with open(path) as fh:
        return json.load(fh)


# ---------------------------------------------------------------- foreground run (fg)
# The foreground run renders the object with the same cameras and the same object pose per frame
# as the composite run, with the scenery in front of it hidden for the whole take, so that the object
# is complete. Streams in takes/<id>/fg/<cam>/ (lead's definition, 2026-11-12):
#   object_on_green       MERGED complete object: the composite's colour where the object is visible
#                         in the composite, the foreground run's colour where it is hidden there (and in
#                         a FG_BAND_PX band on the visible side of that internal boundary); green elsewhere
#   object_alone_on_green the foreground run's own render of the object (lacks the shade of hidden scenery)
#   mask_full             complete mask = foreground-run mask united with the visible mask, 255 / 0
#   mask_alone            the foreground run's own object mask (pairs with object_alone_on_green)
#   depth, normals, gbuffer_a/b/c  from the foreground run, limited to mask_full (zero bytes elsewhere)
# In a take with a foreground run the composite's cut streams are named mask_visible /
# object_visible_on_green (new takes; old takes after run_batch --add-fg --rename-cut-streams).
FG_STREAMS_MASKED = ["depth", "normals", "gbuffer_a", "gbuffer_b", "gbuffer_c"]
FG_DERIVED = ["object_on_green", "object_alone_on_green", "mask_full"]  # required in every take with a fg run
FG_RENDER_STREAMS = [
    "object_alone_on_green",
    "mask_alone",
    "mask_full",
]  # written by the render; object_on_green by fg_merge.py
FG_STREAMS_DOC = (
    "fg/<cam>/object_on_green.mkv: complete object, composite colour where visible, foreground-run colour where "
    "hidden (tone-matched); object_alone_on_green.mkv + mask_alone.mkv: foreground-run render alone; mask_full.mkv: complete mask; depth, "
    "normals, gbuffer_a/b/c: foreground run, limited to mask_full"
)
FG_BAND_PX = 2
VISIBLE_NAMES = {"mask": "mask_visible", "object_on_green": "object_visible_on_green"}
FG_MIN_HALF = 0.5  # object volume: each half-extent at least this share of the largest one
FG_MARGIN_M = 0.2  # object volume grown by this in every direction (limbs, motion between samples)
FG_FRAME_STEP = 3  # occluder test on every 3rd frame (+ last); motion between samples < margin
FG_EDGE_SAMPLES = 12  # points per box edge for the projected outline
FG_RECT_MARGIN_PX = 6
FG_MAX_HALF_EXTENT = 40.0  # never hide a box with a horizontal half-extent above this (ground, roads)
# Measured 2026-11-12: every instanced foliage box (grass tufts, trees; 244k in Town07) comes back
# from get_environment_objects with z extent 0, lying at the ground. Such flat boxes are treated as
# columns FG_FLAT_COLUMN_M tall standing on that ground point.
FG_FLAT_COLUMN_M = 30.0
# Ground-like classes are never hidden: a static-mesh entry hides its WHOLE actor with its collision
# (a walker would fall through a hidden sidewalk), and a road / terrain mesh only hides an object
# where the ground itself rises in front of it. Measured on t015: one Sidewalks and one RoadLines
# actor were otherwise selected.
FG_KEEP_LABELS = {"Roads", "Sidewalks", "RoadLines", "Terrain", "Ground", "Water", "Bridge", "RailTrack", "Sky"}


def visible_names_on_disk(comp_dir, cam):
    """(mask, object) names of the visible-part streams that exist on disk for one camera (new names
    preferred; a take part-way through the rename still resolves)."""
    rp = os.path.join(comp_dir, "run.json")
    run = load_json(rp) if os.path.isfile(rp) else {}
    mapping = (run.get("stream_files") or {}).get(cam) or {}
    if "mask_visible" in mapping or os.path.exists(stream_path(comp_dir, cam, "mask_visible", run)):
        return "mask_visible", "object_visible_on_green"
    return "mask", "object_on_green"


def is_foliage_name(name):
    """Environment objects of instanced foliage (cannot be hidden by enable_environment_objects)."""
    return str(name).startswith("InstancedFoliageActor")


def fg_map_name(map_name, available):
    """Map for the foreground run: the _Opt (layered) variant, loaded with the Ground layer only.
    Town07 and Town07_Opt have identical ground heights (measured), also with Ground only."""
    base = str(map_name).split("/")[-1]
    names = set(str(m).split("/")[-1] for m in available)
    if base.endswith("_Opt"):
        return base
    return base + "_Opt" if base + "_Opt" in names else base


def visible_stream_names(run):
    """(mask, object_on_green) stream names of the composite's cut (visible-part) streams in a
    composite run.json: new names when present, else the batch01 names."""
    ss = set(s for v in ((run or {}).get("streams") or {}).values() for s in v)
    ss.update(s for files in ((run or {}).get("stream_files") or {}).values() for s in files)
    if "mask_visible" in ss:
        return "mask_visible", "object_visible_on_green"
    return "mask", "object_on_green"


def box_corners(pose, center, extent):
    """Oriented box -> (8, 3) world corners. pose [x, y, z, pitch, yaw, roll] of the box frame,
    center/extent in that frame (CARLA BoundingBox: extent = half size)."""
    s = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=np.float64)
    local = np.asarray(center, dtype=np.float64)[None, :] + s * np.asarray(extent, dtype=np.float64)[None, :]
    m = pose_matrix(pose)
    return (np.c_[local, np.ones(8)] @ m.T)[:, :3]


_EDGES = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]


def box_outline_points(corners, k=FG_EDGE_SAMPLES):
    """Corners (..., 8, 3) -> points along the 12 edges (..., 12 * k, 3)."""
    t = np.linspace(0.0, 1.0, k)[:, None]
    a = np.stack([corners[..., i, :] for i, _ in _EDGES], axis=-2)  # (..., 12, 3)
    b = np.stack([corners[..., j, :] for _, j in _EDGES], axis=-2)
    p = a[..., :, None, :] + (b - a)[..., :, None, :] * t  # (..., 12, k, 3)
    return p.reshape(p.shape[:-3] + (12 * k, 3))


def screen_extent(points, cam_pose, cam, near=0.05):
    """World points -> (umin, vmin, umax, vmax, dist_min, dist_max) in pixels / metres, or None
    when nothing is in front of the camera. Pinhole: points behind the near plane are dropped
    (dense edge samples make the outline conservative enough). Fisheye: every direction maps."""
    pts = np.asarray(points, dtype=np.float64)
    c = world_to_camera(pts, cam_pose)
    dist = np.linalg.norm(c, axis=1)
    if cam.get("model", "pinhole") == "fisheye":
        keep = dist > 1e-6
    else:
        keep = c[:, 2] > near
    if not keep.any():
        return None
    uv, _ = project(pts[keep], cam_pose, cam)
    return (
        float(uv[:, 0].min()),
        float(uv[:, 1].min()),
        float(uv[:, 0].max()),
        float(uv[:, 1].max()),
        float(dist[keep].min()),
        float(dist.max()),
    )


def object_volume(bbox_center, bbox_extent, min_half=FG_MIN_HALF, margin=FG_MARGIN_M):
    """Conservative object box: CARLA's prop boxes can be too thin (the bin's reads 0.09 m half
    width for a 0.69 m bin), so each half-extent is raised to min_half * the largest, plus margin."""
    e = np.asarray(bbox_extent, dtype=np.float64)
    e = np.maximum(e, min_half * e.max()) + margin
    return list(bbox_center), e.tolist()


def occluders(
    env,
    obj_poses,
    cam_poses,
    cams,
    bbox_center,
    bbox_extent,
    step=FG_FRAME_STEP,
    rect_margin=FG_RECT_MARGIN_PX,
    max_half_extent=FG_MAX_HALF_EXTENT,
    base_clearance=0.05,
):
    """Which scene boxes can hide the object from any camera in any frame.

    env: list of dicts {id, center (3, world), extent (3), rotation (pitch, yaw, roll), label (optional,
         CityObjectLabel name)} - CARLA EnvironmentObject.bounding_box in world coordinates. Entries
         whose label is in FG_KEEP_LABELS are never selected.
    obj_poses: per frame object pose [x, y, z, pitch, yaw, roll]; cam_poses: {cam: [pose per frame]};
    cams: {cam: spec camera entry (fov, model)}; bbox_center / bbox_extent: the actor's bounding box
    in its own frame (run.json actors.object); the test uses the grown object_volume() of it.
    A box is selected when, for some camera and sampled frame, its projected outline overlaps the
    object's (grown by rect_margin px, clipped to the image) and its nearest point is closer to the
    camera than the object's farthest point. Boxes lying entirely below the object's lowest point
    plus base_clearance (flat ground, road) and boxes wider than max_half_extent are never selected;
    the latter are returned separately so that a missed large occluder is visible. The lowest point
    is that of the actor's own box, not of the grown volume.
    Returns (selected ids (sorted), skipped_large ids that would have been selected)."""
    n = len(obj_poses)
    frames = sorted(set(list(range(0, n, max(1, step))) + [n - 1]))
    if not env:
        return [], []
    env = [e for e in env if e.get("label") not in FG_KEEP_LABELS]
    if not env:
        return [], []
    ids = np.array([e["id"] for e in env], dtype=np.uint64)
    env = [flat_to_column(e) for e in env]
    centre = np.array([e["center"] for e in env], dtype=np.float64)
    ext = np.array([e["extent"] for e in env], dtype=np.float64)
    rot = np.array([e["rotation"] for e in env], dtype=np.float64)
    rad = np.linalg.norm(ext, axis=1)
    large = np.maximum(ext[:, 0], ext[:, 1]) > max_half_extent
    corner_cache = {}

    def corners_of(i):
        if i not in corner_cache:
            corner_cache[i] = box_corners(list(centre[i]) + list(rot[i]), [0, 0, 0], ext[i])
        return corner_cache[i]

    top = centre[:, 2] + ext[:, 2]  # exact when pitch and roll are 0 (yaw only)
    tilted = np.nonzero((np.abs(rot[:, 0]) > 1e-3) | (np.abs(rot[:, 2]) > 1e-3))[0]
    for i in tilted:
        top[i] = corners_of(i)[:, 2].max()
    sel = np.zeros(len(env), bool)
    obj_center, obj_extent = object_volume(bbox_center, bbox_extent)
    for f in frames:
        oc = box_corners(obj_poses[f], obj_center, obj_extent)
        base = box_corners(obj_poses[f], bbox_center, bbox_extent)[:, 2].min()
        opts = box_outline_points(oc)
        ocen = oc.mean(axis=0)
        orad = float(np.linalg.norm(oc - ocen, axis=1).max())
        below = top < base + base_clearance
        for cname, poses in cam_poses.items():
            cp = poses[f]
            cam = cams[cname]
            r = screen_extent(opts, cp, cam)
            if r is None:
                continue
            u0, v0, u1, v1, _, odmax = r
            u0, v0, u1, v1 = (
                max(u0, 0.0) - rect_margin,
                max(v0, 0.0) - rect_margin,
                min(u1, W) + rect_margin,
                min(v1, H) + rect_margin,
            )
            if u0 >= u1 or v0 >= v1:
                continue  # object outside the image
            # coarse cone test, vectorised
            cpos = np.asarray(cp[:3], dtype=np.float64)
            dvec = centre - cpos
            dist = np.linalg.norm(dvec, axis=1)
            near = (dist - rad) < odmax
            to = ocen - cpos
            dto = float(np.linalg.norm(to))
            cosang = (dvec @ to) / np.maximum(dist * dto, 1e-9)
            ang = np.arccos(np.clip(cosang, -1.0, 1.0))
            half_cone = math.asin(min(1.0, orad / max(dto, 1e-6))) + np.arcsin(
                np.clip(rad / np.maximum(dist, 1e-6), 0.0, 1.0)
            )
            inside = (dist <= rad) | (ang <= half_cone + math.radians(2.0))
            cand = np.nonzero(near & inside & ~below & ~sel)[0]
            for i in cand:
                re = screen_extent(box_outline_points(corners_of(i)), cp, cam)
                if re is None:
                    continue
                if re[0] <= u1 and re[2] >= u0 and re[1] <= v1 and re[3] >= v0 and re[4] < odmax:
                    sel[i] = True
    chosen = sel & ~large
    return sorted(int(v) for v in ids[chosen]), sorted(int(v) for v in ids[sel & large])


def flat_to_column(e, height=FG_FLAT_COLUMN_M, flat=0.01):
    """A box with (near) zero height -> a column of the given height standing on it."""
    if e["extent"][2] >= flat:
        return e
    c = list(e["center"])
    c[2] += height / 2.0
    return dict(e, center=c, extent=[e["extent"][0], e["extent"][1], height / 2.0])


def mask_relation(visible, complete):
    """Visible (composite) mask vs complete (foreground run) mask, booleans of one frame.
    -> dict: visible_px, complete_px, inside (share of visible inside complete; 1.0 when visible is
    empty), deficit_px (visible - complete, > 0 means the complete mask is smaller), iou."""
    v, c = int(visible.sum()), int(complete.sum())
    inter = int((visible & complete).sum())
    union = v + c - inter
    return {
        "visible_px": v,
        "complete_px": c,
        "inside": (inter / v) if v else 1.0,
        "deficit_px": v - c,
        "iou": (inter / union) if union else 1.0,
    }


# Mask relation warnings (user: warnings, never errors). A frame is checked when the visible mask
# has at least FG_MIN_VISIBLE_PX pixels.
FG_MIN_VISIBLE_PX = 50
FG_INSIDE_MIN = 0.99
FG_DEFICIT_MAX_PX = 10


def tone_offset(bg, comp, mask, dilate_px=25, max_abs=8):
    """Whole-image exposure offset of a pair: mean signed difference comp - bg (levels, mean over
    B, G, R) outside the dilated object mask, over pixels whose largest channel difference is at
    most max_abs (drops the cast shadow and other real local changes)."""
    out = ~dilate(mask, dilate_px)
    d = comp.astype(np.int16) - bg.astype(np.int16)
    keep = out & (np.abs(d).max(axis=2) <= max_abs)
    if not keep.any():
        return 0.0
    return float(d[keep].mean())


# Per frame and camera in fg/run.json record (lists of one value per frame, keyed by camera).
FG_RECORD_DOC = {
    "visible_px": "object pixels visible in the composite (visible mask)",
    "fg_px": "object pixels in the foreground run's own render",
    "complete_px": "pixels of mask_full (fg_px united with visible_px)",
    "filled_px": "complete pixels not visible in the composite (taken from the foreground run)",
    "visible_not_in_fg_px": "visible pixels missing from the foreground run's mask (pose or animation mismatch)",
    "shade_mad": "mean abs colour difference foreground run - composite on visible pixels (eroded 1 px); "
    "large values mean hidden scenery shaded the object; null below 50 px",
    "residual_box_px": "pixels inside the object's projected box, not the object, nearer than the object by "
    "0.3 m or more, not ground: scenery still in front in the foreground run",
    "residual_hull_px": "the same inside the convex hull of the foreground run's mask",
    "box_px": "area of the projected box (clipped to the image); null when the box is not in front",
    "box_inside": "the projected box lies inside the image",
    "object_dist_m": "distance camera - object box centre",
}
FG_RECORD_KEYS = list(FG_RECORD_DOC)
GROUND_TAGS = (1, 2, 10, 24, 25)  # Roads, Sidewalks, Terrain, RoadLines, Ground (semantic tag = R byte)
FG_NEAR_MARGIN_M = 0.3


def object_box_px(obj_pose, actor, cam_pose, cam):
    """Projected box of the object's own bounding box -> (u0, v0, u1, v1, inside_image) or None."""
    r = screen_extent(
        box_outline_points(box_corners(obj_pose, actor["bbox_center"], actor["bbox_extent"])), cam_pose, cam
    )
    if r is None:
        return None
    u0, v0, u1, v1 = r[:4]
    inside = u0 >= 0 and v0 >= 0 and u1 <= W - 1 and v1 <= H - 1
    return (
        int(max(np.floor(u0), 0)),
        int(max(np.floor(v0), 0)),
        int(min(np.ceil(u1), W - 1)),
        int(min(np.ceil(v1), H - 1)),
        inside,
    )


def object_distance(obj_pose, actor, cam_pose):
    c = (pose_matrix(obj_pose) @ np.array(list(actor["bbox_center"]) + [1.0]))[:3]
    return float(np.linalg.norm(c - np.asarray(cam_pose[:3], dtype=np.float64)))


def merge_fg(comp_bgr, fg_bgr, visible, fg_mask, band=FG_BAND_PX):
    """Merged complete object on green and mask_full. Visible pixels keep the composite colour except a
    `band` px band next to the filled part (anti-aliased with the occluder in the composite), which comes
    from the foreground run, as do the filled pixels. -> (merged BGR, full mask, filled mask)."""
    full = visible | fg_mask
    filled = full & ~visible
    out = np.empty_like(comp_bgr)
    out[...] = (GREEN[2], GREEN[1], GREEN[0])
    out[visible] = comp_bgr[visible]
    if filled.any():
        edge = visible & dilate(filled, band) & fg_mask
        take = (filled | edge) & fg_mask
        out[take] = fg_bgr[take]
    return out, full, filled


def nearer_scenery(region, mask, depth_m, tags, obj_depth, margin=FG_NEAR_MARGIN_M):
    """Pixels of `region` that are not the object, show non-ground scenery and are nearer than the object."""
    return int((region & ~mask & (depth_m < obj_depth - margin) & ~np.isin(tags, GROUND_TAGS)).sum())


def fg_frame(arrs, m, visible, comp_rgb, box=None, obj_dist=None, full_from_fg=False):
    """One camera, one frame of the foreground run -> (streams to write, per-frame record values).
    arrs: the foreground run's decoded streams (rgb, depth, instance, normals, gbuffer_*), m: its object
    mask, visible: the composite's visible mask, comp_rgb: the composite colour; box from object_box_px.
    full_from_fg: keep the raw FG mask for independently lit inputs; the default retains the legacy
    union with COMP. Spatial mismatch diagnostics still compare the two masks in either mode."""
    import cv2

    full = m if full_from_fg else visible | m
    filled = full & ~visible
    out = {
        "object_alone_on_green": object_on_green(arrs["rgb"], m),
        "mask_alone": np.repeat((m.view(np.uint8) * np.uint8(255))[..., None], 3, axis=2),
        "mask_full": np.repeat((full.view(np.uint8) * np.uint8(255))[..., None], 3, axis=2),
    }
    f8 = full.view(np.uint8)[..., None]
    for st in FG_STREAMS_MASKED:
        if st in arrs:
            out[st] = arrs[st] * f8
    st = {
        "visible_px": int(visible.sum()),
        "fg_px": int(m.sum()),
        "complete_px": int(full.sum()),
        "filled_px": int(filled.sum()),
        "visible_not_in_fg_px": int((visible & ~m).sum()),
        "shade_mad": None,
        "residual_box_px": 0,
        "residual_hull_px": 0,
        "box_px": None,
        "box_inside": False,
        "object_dist_m": None if obj_dist is None else round(obj_dist, 4),
    }
    common = cv2.erode((visible & m).view(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if common.sum() >= FG_MIN_VISIBLE_PX:
        st["shade_mad"] = round(
            float(np.abs(arrs["rgb"].astype(np.int16) - comp_rgb.astype(np.int16)).mean(axis=2)[common].mean()), 3
        )
    depth = depth_to_metres(arrs["depth"])
    tags = arrs["instance"][..., 2]
    if m.any():
        od = float(np.median(depth[m]))
    elif obj_dist is not None:
        od = obj_dist
    else:
        od = None
    if box is not None:
        u0, v0, u1, v1, inside = box
        st["box_inside"] = bool(inside)
        if u1 > u0 and v1 > v0:
            st["box_px"] = int((u1 - u0 + 1) * (v1 - v0 + 1))
            if od is not None:
                reg = np.zeros(m.shape, bool)
                reg[v0 : v1 + 1, u0 : u1 + 1] = True
                st["residual_box_px"] = nearer_scenery(reg, m, depth, tags, od)
    if m.sum() >= 3 and od is not None:
        ys, xs = np.nonzero(m)
        hull = cv2.convexHull(np.stack([xs, ys], axis=1).astype(np.int32))
        reg = np.zeros(m.shape, np.uint8)
        cv2.fillConvexPoly(reg, hull, 1)
        st["residual_hull_px"] = nearer_scenery(reg > 0, m, depth, tags, od)
    return out, st


FG_DIP_RATIO = 0.6  # warn when area x distance^2 falls below this share of its local median
FG_DIP_WINDOW = 60  # frames on each side for the local median
FG_RESIDUAL_HULL_PX = 30  # warn above this many nearer-scenery pixels inside the hull
FG_RESIDUAL_BOX_SHARE = 0.05  # or above this share of the projected box (and at least 30 px)


def area_dist_dips(complete_px, dist, inside, ratio=FG_DIP_RATIO, window=FG_DIP_WINDOW):
    """Frames where complete_px * dist^2 dips below ratio * the median of that value over the frames
    within +-window whose box is fully inside the image. For a rigid object the value is constant within
    about 1 % when nothing is in front (labeller, t015/t016); a walker wobbles about 8 %.
    -> (dip frames, values) (values None where not computed)."""
    n = len(complete_px)
    val = [
        complete_px[i] * dist[i] ** 2 if (inside[i] and dist[i] and complete_px[i] is not None) else None
        for i in range(n)
    ]
    dips = []
    for i in range(n):
        if val[i] is None:
            continue
        ref = [v for v in val[max(0, i - window) : i + window + 1] if v is not None and v > 0]
        if len(ref) < 10:
            continue
        if val[i] < ratio * float(np.median(ref)):
            dips.append(i)
    return dips, val


def rename_cut_streams(take_dir, log=print):
    """Rename a finished take's composite cut streams to the visible-part names (mask.mkv ->
    mask_visible.mkv, object_on_green.mkv -> object_visible_on_green.mkv) and update the metadata that
    names them (comp/run.json streams, qc.json frame_counts keys). Safe to rerun: done parts are
    skipped; never overwrites an existing target. -> list of actions."""
    require_lossless_capture(take_dir, "capture-stream rename")
    comp = os.path.join(take_dir, "comp")
    acts = []
    for cam in sorted(d for d in os.listdir(comp) if os.path.isdir(os.path.join(comp, d))):
        for old, new in (("mask", "mask_visible"), ("object_on_green", "object_visible_on_green")):
            po, pn = os.path.join(comp, cam, old + ".mkv"), os.path.join(comp, cam, new + ".mkv")
            if os.path.exists(po) and os.path.exists(pn):
                raise RuntimeError("both %s and %s exist; not touching them" % (po, pn))
            if os.path.exists(po):
                os.rename(po, pn)
                acts.append("renamed %s/%s -> %s" % (cam, old, new))
    rp = os.path.join(comp, "run.json")
    run = load_json(rp)
    changed = False
    for cam, ss in (run.get("streams") or {}).items():
        new = sorted(VISIBLE_NAMES.get(x, x) for x in ss)
        if new != sorted(ss):
            run["streams"][cam] = new
            changed = True
    if changed:
        save_json(rp, run)
        acts.append("comp/run.json streams updated")
    qp = os.path.join(take_dir, "qc.json")
    if os.path.exists(qp):
        q = load_json(qp)
        fc = q.get("frame_counts") or {}
        nfc = {}
        for k, v in fc.items():
            parts = k.split("/")
            if len(parts) == 3 and parts[0] == "comp" and parts[2] in VISIBLE_NAMES:
                parts[2] = VISIBLE_NAMES[parts[2]]
            nfc["/".join(parts)] = v
        if nfc != fc:
            q["frame_counts"] = nfc
            save_json(qp, q)
            acts.append("qc.json frame_counts keys updated")
    for a in acts:
        log("%s: %s" % (os.path.basename(take_dir), a))
    return acts


# Colour guard of the FOREGROUND run on the object's own pixels (mask_alone), not the whole frame: the fg
# world is bare ground in full sun and clips widely (t006: 10-12 % outside the sky) while the object is
# fine. Measured on 30 takes with an fg run (90 cameras, every 30th frame, 987 samples, 2026-11-12):
# object neon share max 0.013 %, object clipped share max 20.9 % (t033 pedestrian's white shirt in sun;
# the composite clips the same 20.9 %). A corrupt render shows neon / blown-out colour on 4.7 % and
# 51-89 % of pixels (investigator, tuner). Limits: neon 3 % (as for whole frames), clipped 50 %.
FG_OBJ_NEON_MAX = NEON_MAX
FG_OBJ_CLIP_MAX = 0.50
FG_OBJ_MIN_PX = 50


def object_colour_stats(bgr, mask):
    """(neon share, clipped share) over the pixels of mask (same definitions as colour_stats), or None
    when the mask has fewer than FG_OBJ_MIN_PX pixels."""
    import cv2

    if int(mask.sum()) < FG_OBJ_MIN_PX:
        return None
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0][mask], hsv[..., 1][mask], hsv[..., 2][mask]
    neon = float(((h >= 85) & (h <= 165) & (s > 127) & (v > 153)).mean())
    clip = float((bgr[mask].max(axis=1) >= 250).mean())
    return neon, clip


def fg_colour_warnings(fg_run, fg_dir=None, n=None):
    """Colour warnings of a foreground run, on the object's pixels: from the run's object_colour_check
    samples (render.py since 2026-11-12 evening), else decoded from the stored streams (older runs)."""
    oc = (fg_run or {}).get("object_colour_check")
    if oc is not None:
        return object_colour_warnings(oc.get("samples") or {}, "fg")
    if fg_dir is None:
        return []
    import qc as Q

    n = n or int((fg_run or {}).get("frames") or N_FRAMES)
    return object_colour_warnings(Q.fg_object_colour(fg_dir, sorted((fg_run or {}).get("streams") or {}), n), "fg")


def object_colour_warnings(samples, run_name="fg"):
    """samples: {cam: [[frame, neon, clip], ...]} -> structured colour warnings (check "colour", like
    colour_warnings, so the runner's restart rule still reacts to a real corruption)."""
    out = []
    for cam, rows in sorted(samples.items()):
        bad = [r for r in rows if r[1] > FG_OBJ_NEON_MAX or r[2] > FG_OBJ_CLIP_MAX]
        if bad:
            w = max(bad, key=lambda r: max(r[1] / FG_OBJ_NEON_MAX, r[2] / FG_OBJ_CLIP_MAX))
            out.append(
                {
                    "check": "colour",
                    "camera": cam,
                    "run": run_name,
                    "scope": "object pixels",
                    "frames_flagged": len(bad),
                    "frames_sampled": len(rows),
                    "worst_frame": w[0],
                    "neon": w[1],
                    "clip_object": w[2],
                    "limit_neon": FG_OBJ_NEON_MAX,
                    "limit_clip_object": FG_OBJ_CLIP_MAX,
                    "message": "%s %s: object colour corrupt? %d of %d sampled frames flagged, worst f%d neon %.2f %% (limit %.0f %%), "
                    "object pixels clipped %.1f %% (limit %.0f %%)"
                    % (
                        run_name,
                        cam,
                        len(bad),
                        len(rows),
                        w[0],
                        100 * w[1],
                        100 * FG_OBJ_NEON_MAX,
                        100 * w[2],
                        100 * FG_OBJ_CLIP_MAX,
                    ),
                }
            )
    return out


# ---------------------------------------------------------------- provenance


def host_info():
    """Where a run was rendered: host name, the GPUs this process can see (name and driver),
    and the Slurm job when there is one. Written into every run.json."""
    import socket

    info = {"hostname": socket.gethostname(), "gpus": None}
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout
        info["gpus"] = [line.strip() for line in out.splitlines() if line.strip()]
    except Exception:  # no nvidia-smi, or it hangs: provenance must never stop a render
        pass
    for key in ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_JOB_PARTITION"):
        if os.environ.get(key):
            info[key.lower()] = os.environ[key]
    return info
