"""Scripted run of steps 1 (path B), 3 and 4: an object clip placed on a background clip
and moved by a key script, or along a smooth path on the ground, instead of the keyboard.
Writes a video for inspection.

This is not the live prototype (milestone 5): the keys come from a script, and decoding
and encoding run through ffmpeg pipes. The four numbers of step 1 and the occlusion mask
of step 3 come from the trained heads, which read them off the background video
(scene.py); there is no other source to choose.

    python -m compositor.render --bg t036 --obj t030 --keys "d:1.5,w:2,a:3,s:2,d:1.5" \
        --out data/compositor_demo/t036_t030.mp4
    python -m compositor.render --bg t018 --obj t008 --path "circle:r=1.8,T=10" \
        --out data/compositor_demo/circle.mp4 --trail data/compositor_demo/circle.png

Key script: comma-separated "keys:seconds" parts, keys from w a s d (several at once, or
"idle" for none), for example "d:1,wd:0.5,idle:1,s:2". After the script ends no key is
pressed.

Smooth path: instead of keys, the ground position follows a curve, given in metres from
the start (X to the right, Y away from the camera). See parse_path for the curves.
"""

import argparse
import math
import time

import numpy as np
import torch

from . import ground as G
from . import overlay as O
from .scene import Scene, clip_size_factors, true_size  # noqa: F401  (the last two are used from here by callers)
from .video import Reader, Writer, terminal_kept, write_png  # noqa: F401


def parse_keys(script):
    """ "d:1,wd:0.5,idle:1" -> [("d", 1.0), ("dw", 0.5), ("", 1.0)]"""
    parts = []
    for part in script.split(","):
        part = part.strip()
        if not part:
            continue
        keys, _, sec = part.partition(":")
        keys = "" if keys.strip().lower() in ("idle", "-", "") else "".join(sorted(set(keys.strip().lower())))
        G.key_direction(keys)  # rejects anything but w a s d
        seconds = float(sec)
        if seconds < 0:
            raise ValueError("negative duration in key script: %r" % part)
        parts.append((keys, seconds))
    return parts


def keys_at(parts, t):
    """Keys held at time t (seconds) for a parsed script."""
    end = 0.0
    for keys, seconds in parts:
        end += seconds
        if t < end - 1e-9:
            return keys
    return ""


def _spline(points, loop):
    """Catmull-Rom curve through the points, as a function of u in [0, 1]."""
    pts = np.asarray(points, dtype=np.float64)
    if loop:
        pts = np.vstack([pts, pts[:1]])
    n = len(pts) - 1

    def at(u):
        x = min(max(u, 0.0), 1.0) * n
        i = min(int(math.floor(x)), n - 1)
        f = x - i
        if loop:
            p0, p1, p2, p3 = pts[(i - 1) % n], pts[i], pts[i + 1], pts[(i + 2) % n]
        else:
            p0, p1, p2, p3 = pts[max(i - 1, 0)], pts[i], pts[i + 1], pts[min(i + 2, n)]
        q = 0.5 * (
            (2.0 * p1)
            + (p2 - p0) * f
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * f * f
            + (3.0 * p1 - p0 - 3.0 * p2 + p3) * f**3
        )
        return float(q[0]), float(q[1])

    return at


def parse_path(spec):
    """A smooth path on the ground from a spec string: "name:option=value,...".

    circle:r=1.8,T=10            a circle of radius r metres, once round in T seconds,
                                 setting off to the right and away
    eight:a=2.5,b=1.2,T=10       a figure of eight: a metres to each side, b metres
                                 nearer and farther
    wave:a=1.5,d=4,T=10,n=2      away by d metres and back in T seconds, swinging a metres
                                 to each side n times on the way
    spline:T=10,p=2:1,p=3:4      a smooth curve from the start through the points given as
                                 X:Y; loop=1 returns to the start
    For all: dir=-1 mirrors left and right, near=1 mirrors away and toward the camera,
    phase=0.25 sets off a quarter of the way along the curve (the curve is then shifted
    so that it still begins at the start).
    Returns (function of time in seconds -> (dX, dY) in metres from the start, T).
    """
    name, _, rest = spec.partition(":")
    name = name.strip().lower()
    args, pts = {}, [(0.0, 0.0)]
    for part in rest.split(","):
        part = part.strip()
        if not part:
            continue
        key, eq, val = part.partition("=")
        key = key.strip().lower()
        if not eq:
            raise ValueError("path option without a value: %r" % part)
        if key == "p":
            x, sep, y = val.partition(":")
            if not sep:
                raise ValueError("a path point is written X:Y, got %r" % val)
            pts.append((float(x), float(y)))
        else:
            args[key] = float(val)
    T = args.pop("t", 10.0)
    if not T > 0:
        raise ValueError("the path time T must be positive")
    mx = args.pop("dir", 1.0)
    my = -1.0 if args.pop("near", 0.0) else 1.0
    shift = args.pop("phase", 0.0) * T
    w = 2.0 * math.pi / T
    if name == "circle":
        r = args.pop("r", 1.5)
        f = lambda t: (r * math.sin(w * t), r * (1.0 - math.cos(w * t)))
    elif name == "eight":
        a, b = args.pop("a", 2.0), args.pop("b", 1.0)
        f = lambda t: (a * math.sin(w * t), b * math.sin(2.0 * w * t))
    elif name == "wave":
        a, d, n = args.pop("a", 1.0), args.pop("d", 3.0), args.pop("n", 2.0)
        f = lambda t: (a * math.sin(n * w * t), 0.5 * d * (1.0 - math.cos(w * t)))
    elif name == "spline":
        loop = bool(args.pop("loop", 0.0))
        if len(pts) < 2:
            raise ValueError("a spline path needs at least one point p=X:Y")
        curve = _spline(pts, loop)
        f = lambda t: curve((t / T) % 1.0 if loop else t / T)
    else:
        raise ValueError("unknown path: %r (circle, eight, wave or spline)" % name)
    if name != "spline" and len(pts) > 1:
        raise ValueError("points p=X:Y belong to a spline path")
    if args:
        raise ValueError("unknown path option(s): %s" % ", ".join(sorted(args)))
    x0, y0 = f(shift)
    return (lambda t: (mx * (f(t + shift)[0] - x0), my * (f(t + shift)[1] - y0))), T


STAGES = ("decode", "upload", "canvas", "matrix", "overlay", "occlusion", "download", "encode")


class _Clock:
    """Time per stage of a frame, in milliseconds. The GPU is synchronised at every lap,
    so each stage is charged with its own work."""

    def __init__(self, sync):
        self.sync, self.laps, self.last = sync, {k: [] for k in STAGES}, 0.0

    def start(self):
        """A new frame begins."""
        self.sync()
        for v in self.laps.values():
            v.append(0.0)
        self.last = time.perf_counter()

    def lap(self, stage):
        """The time since the last lap goes to this stage of the current frame (a stage
        may be charged more than once in a frame)."""
        self.sync()
        now = time.perf_counter()
        self.laps[stage][-1] += (now - self.last) * 1000.0
        self.last = now

    def within(self, fn, before, stage):
        """fn wrapped so that the time up to its call goes to `before` and its own time
        to `stage` (None stays None)."""
        if fn is None:
            return None

        def timed(*args):
            self.lap(before)
            out = fn(*args)
            self.lap(stage)
            return out

        return timed


def render(
    bg,
    obj,
    out,
    keys=None,
    cam="cam1",
    obj_cam=None,
    start=None,
    size=None,
    seconds=None,
    speed=1.5,
    device="cpu",
    soft=True,
    min_scale=0.05,
    max_scale=4.0,
    rescale=True,
    path=None,
    trail=None,
    trail_every=0.75,
    numbers="head",
    occlusion="head",
    log=print,
    *,
    recorded_poses=False,
):
    """Run the scripted composite and write it to `out`. Returns a summary dict.

    numbers, occlusion  as for scene.Scene: the trained heads unless a comparison or a
                  test hands in a camera or switches step 3 off
    recorded_poses  use the background's recorded camera poses and intrinsics to
                  reproject positions on the initial ground plane

    keys or path  what moves the object: a key script (parse_keys) or a smooth path on the
                  ground (parse_path); exactly one of the two
    min_scale, max_scale  bound the size relative to the start size; the object cannot be
                  pushed beyond the ground range where it would leave those bounds
    rescale       True rescales every object frame by the height of its mask, so that an
                  object that changes its distance in its own clip keeps one size
                  (clip.py); False leaves the clip as it is
    trail         optional PNG: the first background frame with the foot's track drawn
                  on it and the object as it stood every trail_every seconds

    The summary holds the frames per second over the loop (summary["fps"]), the frames
    that took longer than a frame lasts (summary["slow_frames"]) and the time per frame by
    stage (summary["stages"], median and 95th percentile in ms): decode (three frames off the ffmpeg pipes), upload (to the
    device), canvas (object canvas), matrix (C of step 1), overlay (resampling and
    blend), occlusion (the head of step 3, zero when it is off), download (output frame
    back to memory), encode (to the video encoder).
    ms_median and ms_p95 cover upload to download, the compositor's own share.
    """
    t_begin = time.perf_counter()
    if (keys is None) == (path is None):
        raise ValueError("give either a key script or a path")
    scene = Scene(
        bg,
        obj,
        cam=cam,
        obj_cam=obj_cam,
        start=start,
        size=size,
        min_scale=min_scale,
        max_scale=max_scale,
        rescale=rescale,
        soft=soft,
        device=device,
        numbers=numbers,
        occlusion=occlusion,
        recorded_poses=recorded_poses,
    )
    bg_t, H, W, cam_bg, path_b, y_range = scene.bg, scene.H, scene.W, scene.camera, scene.path_b, scene.y_range
    start, size, clip_info = scene.start, scene.size, scene.clip_info
    follow = None
    if path is not None:
        follow, period = parse_path(path) if isinstance(path, str) else path
        parts = []
        if seconds is None:
            seconds = period
    else:
        parts = parse_keys(keys)
        if seconds is None:
            seconds = max(sum(s for _, s in parts), 1.0 / bg_t.fps)
    n_out = min(int(round(seconds * bg_t.fps)), bg_t.n)

    state = G.GroundState(*path_b.start)
    r_bg, r_rgb, r_mask = scene.readers()
    writer = Writer(out, W, H, bg_t.fps)
    sync = torch.cuda.synchronize if str(device).startswith("cuda") else (lambda: None)
    scales, track, magnified, missing = [], [], 0, 0
    world_track = []
    clock = _Clock(sync)
    t_loop = time.perf_counter()
    trail_step = max(1, int(round(trail_every * bg_t.fps)))
    trail_bg, trail_first, trail_marks, trail_track = None, None, [], []
    try:
        for n in range(n_out):
            if follow is not None:
                dx, dy = follow(n / bg_t.fps)
                state.X, state.Y = scene.clamp(path_b.start[0] + dx, path_b.start[1] + dy)
            _, j = scene.frame_indices(n)
            clock.start()
            bg_np, rgb_np, mask_np = r_bg.frame(n), r_rgb.frame(j), r_mask.frame(j)
            clock.lap("decode")
            back, rgb_t, mask_t = scene.to_device(bg_np, rgb_np, mask_np)
            clock.lap("upload")
            canvas = scene.canvas(rgb_t, mask_t, j)
            clock.lap("canvas")
            C = scene.matrix(state.X, state.Y, frame=n, canvas=canvas)
            clock.lap("matrix")
            placed_canvas = canvas if C is not None else None
            frame, info = O.composite(
                back,
                placed_canvas,
                C,
                occlusion=clock.within(scene.hidden_by(back, placed_canvas, C), "overlay", "occlusion"),
            )
            clock.lap("overlay")
            frame_np = frame.cpu().numpy()
            clock.lap("download")
            writer.write(frame_np)
            clock.lap("encode")
            missing += canvas is None
            magnified += bool(info["magnified"])
            if info["scale"] is not None:
                scales.append(info["scale"][0])
            track.append(G.projected_placement(C) if C is not None else (None, None, None))
            if recorded_poses:
                world_track.append(path_b.world_point(state.X, state.Y).tolist())
            if trail is not None:
                if trail_bg is None:
                    trail_bg, trail_first = back.clone(), back.clone()
                first_view = scene.matrix(state.X, state.Y, frame=0, canvas=canvas) if recorded_poses else C
                if first_view is not None:
                    trail_track.append(G.projected_placement(first_view))
                    if n % trail_step == 0 and canvas is not None:
                        trail_marks.append((canvas, first_view))
            if follow is None:
                state.step(keys_at(parts, n / bg_t.fps), 1.0 / bg_t.fps, speed, y_range=y_range)
    finally:
        for r in (r_bg, r_rgb, r_mask):
            r.close()
        writer.close()
    if trail is not None and trail_bg is not None:
        dot = torch.tensor([255, 0, 255], dtype=torch.uint8, device=trail_bg.device)
        for u, v, _ in trail_track:
            x, y = int(round(u)), int(round(v))
            if 1 <= x < W - 1 and 1 <= y < H - 1:
                trail_bg[y - 1 : y + 2, x - 1 : x + 2] = dot
        for canvas, C in trail_marks:
            trail_bg, _ = O.composite(trail_bg, canvas, C, occlusion=scene.hidden_by(trail_first, canvas, C))
        write_png(trail, trail_bg.cpu().numpy())
    loop_s = time.perf_counter() - t_loop
    laps = {k: np.array(v) for k, v in clock.laps.items()}
    own = sum(laps[k] for k in ("upload", "canvas", "matrix", "overlay", "occlusion", "download"))
    whole = sum(laps[k] for k in STAGES)
    summary = dict(
        out=out,
        frames=n_out,
        size=(W, H),
        start=tuple(float(x) for x in start),
        start_scale=float(size),
        scale_min=float(min(scales)) if scales else None,
        scale_max=float(max(scales)) if scales else None,
        magnified_frames=int(magnified),
        frames_without_object=int(missing),
        ms_median=float(np.median(own)),
        ms_p95=float(np.percentile(own, 95)),
        track=track,
        stages={k: (float(np.median(v)), float(np.percentile(v, 95))) for k, v in laps.items()},
        frame_ms=(float(np.median(whole)), float(np.percentile(whole, 95)), float(whole.max())),
        fps=float(n_out / loop_s),
        slow_frames=[int(i) for i in np.nonzero(whole > 1000.0 / bg_t.fps)[0]],
        clip_pass_s=float(scene.clip_pass_s),
        loop_s=float(loop_s),
        total_s=float(time.perf_counter() - t_begin),
        v0=cam_bg.v0,
        f=cam_bg.f,
        h=cam_bg.h,
        numbers=scene.numbers,
        **clip_info,
    )
    if scene.occluder is not None:
        summary["hidden"] = scene.occluder.hidden_shares()[:n_out]  # step 3: share of the object hidden, per frame
    if recorded_poses:
        summary.update(camera_motion="recorded background poses and intrinsics", world_track=world_track)
    if magnified:
        log(
            "note: the object is shown above its native size in %d of %d frames (up to %.2f x); detail cannot be added"
            % (magnified, n_out, summary["scale_max"])
        )
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Scripted run of steps 1 (path B), 3 and 4 on stored takes, with the trained heads."
    )
    ap.add_argument("--bg", required=True, help="take whose background clip is used")
    ap.add_argument("--obj", required=True, help="take whose object clip is inserted")
    ap.add_argument("--out", required=True)
    mover = ap.add_mutually_exclusive_group(required=True)
    mover.add_argument("--keys", help='key script, for example "d:1.5,w:2,a:3,s:2"')
    mover.add_argument(
        "--path",
        help='smooth path on the ground, for example "circle:r=1.8,T=10", '
        '"eight:a=2.5,b=1.2,T=10", "wave:a=1.5,d=4,T=10,n=2" or "spline:T=10,p=2:1,p=3:4"',
    )
    ap.add_argument("--trail", default=None, help="also write a PNG with the foot's track and the object at intervals")
    ap.add_argument(
        "--trail-every", type=float, default=0.75, help="seconds between the objects shown in the trail image"
    )
    ap.add_argument("--cam", default="cam1")
    ap.add_argument("--obj-cam", default=None)
    ap.add_argument(
        "--start",
        default=None,
        help="u,v: start pixel of the foot (default: where the background take's own object stood)",
    )
    ap.add_argument(
        "--size",
        type=float,
        default=None,
        help="start size in output pixels per object pixel (default: real size, from labels)",
    )
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--speed", type=float, default=1.5, help="metres per second")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument(
        "--recorded-poses",
        action="store_true",
        help="reproject the foreground with the recorded background camera track",
    )
    ap.add_argument("--hard", action="store_true", help="binary alpha, no edge cleaning")
    ap.add_argument(
        "--rescale",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="rescale each object frame by the height of its mask, so that the object's own size change "
        "in its clip does not show (default: on; --no-rescale leaves the clip as it is)",
    )
    a = ap.parse_args(argv)
    start = tuple(float(x) for x in a.start.split(",")) if a.start else None
    s = render(
        a.bg,
        a.obj,
        a.out,
        a.keys,
        cam=a.cam,
        obj_cam=a.obj_cam,
        start=start,
        size=a.size,
        seconds=a.seconds,
        speed=a.speed,
        device=a.device,
        soft=not a.hard,
        rescale=a.rescale,
        path=a.path,
        trail=a.trail,
        trail_every=a.trail_every,
        recorded_poses=a.recorded_poses,
    )
    print(
        "%s: %d frames at %dx%d | start pixel (%.1f, %.1f), start size %.3f | size on screen %.3f to %.3f of native"
        % (
            s["out"],
            s["frames"],
            s["size"][0],
            s["size"][1],
            s["start"][0],
            s["start"][1],
            s["start_scale"],
            s["scale_min"] or 0.0,
            s["scale_max"] or 0.0,
        )
    )
    if a.recorded_poses:
        print("World placement uses the learned ground plane and the recorded background camera track.")
    print(
        "time per frame on %s, median (95th percentile) in ms: %s"
        % (a.device, ", ".join("%s %.2f (%.2f)" % (k, s["stages"][k][0], s["stages"][k][1]) for k in STAGES))
    )
    print(
        "compositor's own share (upload to download) %.2f ms (%.2f); whole frame with decoding and encoding %.2f ms (%.2f) | "
        "pass over the object clip %.2f s, frame loop %.2f s, whole run %.2f s"
        % (s["ms_median"], s["ms_p95"], s["frame_ms"][0], s["frame_ms"][1], s["clip_pass_s"], s["loop_s"], s["total_s"])
    )
    print(
        "%.0f frames per second over the loop | slowest frame %.1f ms | frames over the %.1f ms a frame lasts: %d%s"
        % (
            s["fps"],
            s["frame_ms"][2],
            1000.0 / 30.0,
            len(s["slow_frames"]),
            (" (frame %s)" % ", ".join(str(i) for i in s["slow_frames"][:8])) if s["slow_frames"] else "",
        )
    )
    if s["rescale"]:
        print(
            "rescale on: the object's own size change in its clip (largest over smallest: %.2f) is taken out by the height "
            "of its mask (%s)"
            % (
                s["clip_size_change"],
                "rigid object, turns kept sharp"
                if s["mode"] == "keep"
                else "outline changes with every step, steps averaged",
            )
        )
    else:
        print("rescale off: the object keeps whatever size change it has in its own clip")


if __name__ == "__main__":
    with terminal_kept():
        main()
