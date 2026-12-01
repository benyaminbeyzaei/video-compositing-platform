# Plate stage, median method: the clean plate (per-pixel median over PLATE_FRAMES evenly spaced frames) and the atlas
# video (the background on the top rows, a black band below it, the frame code at the band's right end) from a plain video.
# inputs: {"video": <video file>}   params: none   -> out/atlas.mp4, out/plate.png, out/plate.json (docs/CONTRACTS.md)
import json, math, os, subprocess, sys

import numpy as np
from PIL import Image

from models import ROOT

sys.path.insert(0, os.path.join(ROOT, "render"))
from encoding import CODE_SQUARE, ENCODE, TO_YUV, frame_code, read_code

VERSION = 1
MIN_SHORT, BAND, PLATE_FRAMES = 720, 512, 30
# shortcut: the frame code counts to 4096 (2 min 16 s at 30 fps), so a longer video is cut to its first 4096 frames, and
# the page holds the whole atlas in memory; upgrade (more bits, a server with Range requests) for longer backgrounds.
CODE_BITS = 12
MAX_FRAMES = 2**CODE_BITS
MOTION_PX = 3  # a background drifting more than this is warned about (the page assumes a fixed camera)


def probe(video):
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_packets",
            "-show_entries",
            "stream=width,height,r_frame_rate,nb_read_packets:stream_side_data=rotation",
            "-of",
            "json",
            video,
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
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
    p = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            video,
            "-frames:v",
            str(n),
            "-vf",
            f"scale={w}:{h}",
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


def write_atlas(video, out, w, h, fps):
    """Background on rows 0..h-1, a black band of BAND rows below it, the frame code at its right end."""
    code_x = w - CODE_BITS * CODE_SQUARE
    graph = (
        f"fps={fps},scale={w}:{h},format=rgb24,pad={w}:{h + BAND}:0:0:black,{frame_code(code_x, h, CODE_BITS)},{TO_YUV}"
    )
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            video,
            "-vf",
            graph,
            "-frames:v",
            str(MAX_FRAMES),
            *ENCODE,
            f"{out}/atlas.mp4",
        ],
        check=True,
    )
    return code_x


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


def input_record(video):
    s = os.stat(video)
    return {"path": os.path.realpath(video), "size": s.st_size, "mtime": s.st_mtime}


def run(inputs, out, params):
    video = inputs["video"]
    w0, h0, fps, n = probe(video)
    w, h = target_size(w0, h0)
    assert w >= CODE_BITS * CODE_SQUARE, (
        f"the picture must be at least {CODE_BITS * CODE_SQUARE} px wide for the frame code"
    )
    if n > MAX_FRAMES:
        print(
            f"warning: {n} frames; only the first {MAX_FRAMES} ({MAX_FRAMES / fps:.1f} s) are used, "
            f"because the {CODE_BITS}-bit frame code counts only to {MAX_FRAMES}"
        )
        n = MAX_FRAMES
    keep = set(np.linspace(0, n - 1, min(PLATE_FRAMES, n)).round().astype(int).tolist())
    plate = [f for i, f in enumerate(read_frames(video, w, h, max(keep) + 1)) if i in keep]
    plate = np.median(np.stack(plate), axis=0).round().astype(np.uint8)
    Image.fromarray(plate).save(f"{out}/plate.png")
    code_x = write_atlas(video, out, w, h, fps)
    codes = []

    def pictures():  # the atlas frame by frame, reading each frame code on the way
        for f in read_frames(f"{out}/atlas.mp4", w, h + BAND, MAX_FRAMES + 1):
            codes.append(read_code(f, code_x, h, CODE_BITS))
            yield f[:h]

    motion = camera_motion(pictures(), plate)
    n = len(codes)  # frames after the constant-rate conversion
    assert codes == list(range(n)), f"atlas frame codes do not read 0..{n - 1}"
    print(f"{video}: {w0}x{h0} -> {w}x{h}, {n} frames at {fps:g} fps; plate from {len(keep)} frames")
    warnings = []
    if motion > MOTION_PX:
        warnings.append(f"the camera moves up to {motion:.0f} px against the plate; the page assumes a fixed camera")
    print(f"  camera motion   {motion:.1f} px")
    record = {
        "source": os.path.basename(video),
        "input": input_record(video),
        "width": w,
        "height": h,
        "fps": fps,
        "frames": n,
        "camera_motion_px": motion,
        "warnings": warnings,
        "atlas": {
            "width": w,
            "height": h + BAND,
            "background": [0, 0, w, h],
            "frame_code": [code_x, h, CODE_BITS * CODE_SQUARE, BAND],
            "code_bits": CODE_BITS,
            "code_square": CODE_SQUARE,
        },
    }
    with open(f"{out}/plate.json", "w") as fh:
        json.dump(record, fh, indent=2)
    print(f"wrote {out}/atlas.mp4, plate.png, plate.json")
