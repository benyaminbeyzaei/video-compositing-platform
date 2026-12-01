"""Live streaming: input -> decode -> control and inference -> overlay -> play.

    python -m compositor.stream --bg take:t004 --obj take:t030

    python -m compositor.stream --bg camera --obj take:t030          # this machine's camera
    python -m compositor.stream --bg camera --obj walker_on_green.mp4

Its inputs are the two videos and the keys. The four numbers of step 1 come
from the trained head on the first sliding encoder feature result.
The default stream runs camera and occlusion from one shared 8+8+1 background
history. Use --heads all or name the heads to run. The foreground is paired with
the current background at composition time. Camera placement starts after the
first head result and uses that camera estimate for the ground plane. Tracked
playback also takes a frame-aligned camera track. --clip selects the legacy encoder.

    python -m compositor.stream --bg take:t004 --fg take:t030 --heads all \
        --window none --seconds 1 --head-output /tmp/compositor-frames

Each output archive holds the composited RGB frame, both source frame indices,
and the available head arrays for that frame. With camera disabled, placement
uses a level 1.7 m camera. The horizontal FOV defaults to 90°.

With --relight, the first pass estimates camera, occlusion and HDR lighting on
the clean background. The second pass estimates geometry and materials on the
rough composite. Use --single-frame for the retrained 1x1 placement and shared
dense heads, or add --dino-size b to use DINO for the second pass.
Select --dino-generation 3 with --dino-size b for the larger feature-only decoder.
By default the shadow uses a stabilized key light and a soft contact shadow.
Use --shadow-mode hdr for the full HDR integration.
Use --no-cast-shadow to disable the shadow during relighting.

A source is anything ffmpeg can read: a camera ("camera"), a network stream (udp://,
rtsp://, ...), another capture device, or a file. A file is read at its own frame rate
and looped, so that it stands in for a live stream. A background that is not 16:9 is
cut to that shape about its middle. Step 1 reads its four camera numbers from the first
feature result. With a supplied camera track, that result defines the world ground
plane and the foreground is projected through each background frame's camera.

The object video has to show where the object is without guessing: "take:<id>" (the
object clip of a stored take with its stored mask), a video with an alpha channel, a
video with a second one as its alpha, or a video of the object on a plain backdrop,
which is cut away (open_sources). Where the object video is a file, the object's own
size change within its clip is taken out first (one pass over the clip).

The loop is kept simple and aims at the least lag:

    one reader thread per source   ffmpeg decodes to raw frames on a pipe; only the newest
                                   frame is kept
    one worker thread              wakes on every new background frame: reads the keys,
                                   step 1 (the matrix), step 3 (the occlusion mask), overlay
    the main thread                shows the newest composite and handles the window
                                   shared inference and placed-object occlusion run on
                                   the same frame as the composite

The default path keeps the newest frame at each hand-over. With relighting or a
diffusion checkpoint, the decoded background and completed outputs are delivered
in order through bounded queues. Diffusion counts frames over its latency target.

Keys: W / S away from the camera / toward it, A / D left / right, mouse click puts the
foot there, + / - size, R back to the start, Q or Esc quits. Unattended: --keys "d:1,w:2",
--seconds, --window none.

At the end the run prints the frame rate, the delay from a key event to the picture that
shows it, and how long a frame takes from its arrival at the input to the screen. For a
live source the arrival is the moment ffmpeg reads the frame's data off the network or
the device, so receiving, buffering and decoding are counted. A file has no such
moment: its frames count as arrived when the paced reader hands them over, as a camera
would.
"""

import argparse
from collections import deque
from contextlib import ExitStack
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import tempfile
import threading
import time

import numpy as np
import torch

from . import clip as CL
from . import ground as G
from . import overlay as O
from . import sliding as SL
from .live import Keys, MOVE, open_window, script_events
from .raster import NATIVE_HW
from .scene import Scene
from .video import terminal_kept

FIRST_FRAMES = 3  # minimum background frames before enabling foreground placement
CLIP = (2, 1)  # default clip for the legacy encoder
DEFAULT_HEADS = ("camera", "occlusion")
HEAD_ROOT = Path(__file__).resolve().parents[1] / "data/heads"


def clip_of(text):
    """ "2x1" -> (2, 1): frames into the encoder, and one every how many frames of the stream."""
    try:
        frames, step = (int(x) for x in str(text).lower().split("x"))
    except ValueError:
        raise ValueError("--clip is FRAMESxSTEP, for example 2x1 or 16x8, not %r" % (text,))
    if frames < 2 or frames % 2 or frames > 64 or step < 1:
        raise ValueError(
            "--clip: an even number of frames from 2 to 64 (the encoder takes them in pairs), one every 1 or more frames"
        )
    return frames, step


# ---------------------------------------------------------------- hand-over


class Latest:
    """One slot that is overwritten: the newest item wins, older ones are dropped."""

    def __init__(self):
        self.cond = threading.Condition()
        self.item, self.seq, self.taken, self.dropped, self.closed = None, 0, 0, 0, False

    def put(self, item):
        with self.cond:
            if self.closed:
                return False
            if self.seq > self.taken:
                self.dropped += 1  # the last one was never looked at
            self.item, self.seq = item, self.seq + 1
            self.cond.notify_all()
            return True

    def get(self, after=0, timeout=None):
        """(number, item) of the newest item if it is newer than `after`; waits up to
        `timeout` seconds for one. (after, None) if none came, or the slot was closed."""
        with self.cond:
            if self.seq <= after and not self.closed:
                self.cond.wait(timeout)
            if self.seq <= after:
                return after, None
            self.taken = self.seq
            return self.seq, self.item

    def close(self):
        with self.cond:
            self.closed = True
            self.cond.notify_all()


class FrameFIFO:
    """Bounded hand-over for a single producer and consumer, with backpressure."""

    def __init__(self, capacity=4):
        self.capacity = capacity
        self.items = deque()
        self.cond = threading.Condition()
        self.closed = False
        self.dropped = 0
        self.seq = 0

    def put(self, item):
        with self.cond:
            self.cond.wait_for(lambda: self.closed or len(self.items) < self.capacity)
            if self.closed:
                return False
            self.items.append(item)
            self.cond.notify_all()
            return True

    def get(self, after=0, timeout=None):
        with self.cond:
            self.cond.wait_for(lambda: self.closed or self.items, timeout)
            if not self.items:
                return after, None
            self.seq += 1
            item = self.items.popleft()
            self.cond.notify_all()
            return self.seq, item

    def close(self):
        with self.cond:
            self.closed = True
            self.cond.notify_all()


class LatestHistory(Latest):
    """A latest-frame handover that also keeps its consecutive decoded inputs."""

    def __init__(self, size):
        super().__init__()
        self.history = deque(maxlen=size)

    def put(self, item):
        with self.cond:
            if not super().put(item):
                return False
            self.history.append(item[2])
            return True

    def get_window(self, after, timeout):
        with self.cond:
            seq, item = self.get(after, timeout)
            return seq, item, tuple(self.history) if item is not None else ()


# ---------------------------------------------------------------- input and decode

ASPECT = 16.0 / 9.0  # the shape of picture the heads were trained on
CAMERA = (*NATIVE_HW[::-1], 30)  # width, height, frames per second
KEY = (
    0.25,
    0.05,
)  # cutting an object off a plain backdrop: how near the backdrop's colour counts as backdrop, and the soft band


def is_live(url):
    """A network address or a device: read as it comes. Anything else is a file."""
    return "://" in url or url.startswith("/dev/")


def is_camera(url):
    return url.startswith("/dev/video")


def camera_device(name):
    """ "camera" -> the first camera of this machine, "camera:2" -> its third; None for
    anything that is not such a name."""
    if name == "camera":
        return "/dev/video0"
    if name.startswith("camera:") and name[7:].isdigit():
        return "/dev/video%d" % int(name[7:])
    return None


def camera_formats(text):
    """What a camera offers, from ffmpeg's listing of its formats:
    [(compressed?, format name, [sizes as "WxH"])]."""
    out = []
    for line in text.splitlines():
        m = re.search(r"(Compressed|Raw)\s*:\s*(\S+)\s*:.*:\s*((?:\d+x\d+\s*)+)$", line.strip())
        if m:
            out.append((m.group(1) == "Compressed", m.group(2), m.group(3).split()))
    return out


def camera_input(device, want=CAMERA, listing=None):
    """ffmpeg's input options for a camera: its compressed stream at the wanted size if
    it has one (a raw stream of that size is slow over USB), else its raw stream at
    that size, else whatever it gives when asked for nothing. Whatever comes is cut
    to the wanted shape and scaled afterwards (Source)."""
    if listing is None:
        res = subprocess.run(
            ["ffmpeg", "-nostdin", "-hide_banner", "-f", "v4l2", "-list_formats", "all", "-i", device],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=20,
        )
        listing = res.stderr.decode(errors="replace")
    size = "%dx%d" % tuple(want[:2])
    formats = camera_formats(listing)
    for compressed in (True, False):
        for is_compressed, name, sizes in formats:
            if is_compressed == compressed and size in sizes:
                return ["-f", "v4l2", "-input_format", name, "-video_size", size, "-framerate", str(want[2])]
    return ["-f", "v4l2"]


def probe(url, entries="width,height"):
    """(width, height) of a source's video; with other entries, the stream's record."""
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=" + entries, "-of", "json", url]
    res = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=30)
    st = json.loads(res.stdout or b"{}").get("streams") or []
    if res.returncode != 0 or not st:
        raise RuntimeError("could not probe %s: %s" % (url, res.stderr.decode(errors="replace").strip()))
    return (int(st[0]["width"]), int(st[0]["height"])) if entries == "width,height" else st[0]


def fitted(w, h, aspect=ASPECT):
    """The largest picture of the given shape inside one of w x h (even sides)."""
    if abs(w / float(h) - aspect) <= 0.01:
        return w, h
    cw = min(w, int(round(h * aspect)))
    ch = min(h, int(round(w / aspect)))
    return cw - cw % 2, ch - ch % 2


ALPHA_FORMATS = ("yuva", "rgba", "bgra", "argb", "abgr", "gbrap", "ya8", "ya16")


def object_form(url, alpha=None, key=None):
    """How an object video shows where the object is, in the order tried:

        alpha given    a second video whose grey value is the alpha (the stored masks)
        key given      (r, g, b): the object stands on a backdrop of that colour
        its own alpha  the video has an alpha channel
        a flat border  the first frame's border is one colour: that is the backdrop

    Returns the arguments for Source: dict(alpha=..., key=..., decoder=...). An object
    video of none of these kinds is refused: nothing here guesses a cut-out."""
    if alpha:
        return dict(alpha=alpha)
    if key:
        return dict(key=tuple(int(c) for c in key))
    st = probe(url, "pix_fmt,codec_name:stream_tags=alpha_mode")
    tagged = str((st.get("tags") or {}).get("alpha_mode", "")) == "1"  # VP8 and VP9 keep their alpha beside the picture
    if tagged or any(st.get("pix_fmt", "").startswith(f) for f in ALPHA_FORMATS):
        decoder = {"vp9": "libvpx-vp9", "vp8": "libvpx"}.get(st.get("codec_name")) if tagged else None
        return dict(alpha="channel", decoder=decoder)
    w, h = probe(url)
    res = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-i",
            url,
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=60,
    )
    if len(res.stdout) == w * h * 3:
        frame = np.frombuffer(res.stdout, np.uint8).reshape(h, w, 3).astype(np.int32)
        b = max(2, min(w, h) // 25)
        border = np.concatenate(
            [
                frame[:b].reshape(-1, 3),
                frame[-b:].reshape(-1, 3),
                frame[:, :b].reshape(-1, 3),
                frame[:, -b:].reshape(-1, 3),
            ]
        )
        colour = np.median(border, axis=0)
        if float((np.abs(border - colour).max(axis=1) <= 24).mean()) >= 0.97:
            return dict(key=tuple(int(c) for c in colour))
    raise ValueError(
        "%s has no alpha channel and no plain backdrop: give a video whose grey value is the alpha (--obj-alpha) "
        "or the backdrop's colour (--obj-key RRGGBB)" % url
    )


class Source(threading.Thread):
    """A video source decoded by ffmpeg. `latest` holds its newest frame as
    (frame number, time the decoded frame was read, uint8 [h, w, 3 or 4], time the
    frame's data arrived at the input). For a live source the last is when ffmpeg read
    the data off the network or the device: ffmpeg stamps every packet with the clock
    (use_wallclock_as_timestamps) and reports the stamp of every frame it puts out
    (showinfo). For a file the two times are the same.

    url     file, device or network address
    alpha   where the alpha channel comes from, for an object clip (frames are then
            RGBA): a second source of the same length and frame rate whose grey value
            is the alpha (the stored complete mask), or "channel" for the video's own alpha channel
    key     (r, g, b) of a plain backdrop the object stands on: that colour is cut away
    size    (w, h) to scale to; None keeps the source's own size (probed). A camera is
            asked for CAMERA and delivered at that size
    fit     the shape (width over height) the picture is cut to, about its middle,
            before it is scaled: the heads were trained on 16:9 backgrounds
    keep    the first so many frames are also kept in `first`, for the heads
    decoder ffmpeg decoder to ask for (VP8 and VP9 show their alpha only to libvpx)
    A file is read at its own frame rate and looped. A live source is read as it comes,
    with ffmpeg's input buffering switched off.
    """

    def __init__(self, url, alpha=None, size=None, keep=0, name="", key=None, fit=None, decoder=None):
        super().__init__(daemon=True, name="source " + (name or url))
        self.url, self.alpha, self.key, self.keep, self.decoder = url, alpha, key, keep, decoder
        self.camera = is_camera(url)
        self.crop = None
        if self.camera:
            self.w, self.h = size or CAMERA[:2]
            self.scale, self.crop = (
                True,
                fit or self.w / float(self.h),
            )  # whatever the camera gives is cut to shape, then scaled
        else:
            self.w, self.h = size or probe(url)
            self.scale = size is not None
            if fit and size is not None:
                self.crop = fit
            elif fit and fitted(self.w, self.h, fit) != (self.w, self.h):
                self.w, self.h = fitted(self.w, self.h, fit)
                self.crop = fit
        self.channels = 4 if (alpha or key) else 3
        self.latest, self.first, self.count = Latest(), [], 0
        self.halt, self.error, self.proc = threading.Event(), None, None
        self.live = is_live(url)
        self.stamps, self.said, self.unstamped = queue.Queue(), [], 0
        self.low_latency = False
        self.stamp_timeout = 1.0
        self.next_stamp = None

    def filters(self, stamped=True):
        """The picture's way through ffmpeg after decoding: cut out of its backdrop, cut
        to shape, scaled, and (a live source) its time stamp reported."""
        chain = []
        if self.key:
            chain.append("colorkey=0x%02X%02X%02X:%g:%g" % (tuple(self.key) + KEY))
        if self.crop:
            chain.append("crop='min(iw,ih*%.6f)':'min(ih,iw/%.6f)'" % (self.crop, self.crop))
        if self.scale:
            chain.append("scale=%d:%d" % (self.w, self.h))
        if self.live and stamped:
            chain.append("showinfo=checksum=0")
        return chain

    def command(self, paced=True):
        """paced=False reads a file once, as fast as it decodes (the pass over an object
        clip before it is played)."""

        def opened(u, stamp=False):
            pick = ["-c:v", self.decoder] if self.decoder and u == self.url else []
            threads = ["-threads", "1"] if self.low_latency else []
            if is_camera(u):
                return (
                    camera_input(u)
                    + ["-fflags", "nobuffer", "-flags", "low_delay"]
                    + (["-use_wallclock_as_timestamps", "1"] if stamp else [])
                    + threads
                    + ["-i", u]
                )
            if is_live(u):
                # In this low-delay MPEG-TS profile, the demuxer already delivers
                # complete compressed frames. Parsing them again can hold a frame.
                transport = (
                    ["-f", "mpegts", "-fflags", "nobuffer+nofillin+noparse"]
                    if self.low_latency and u.startswith("udp://")
                    else ["-fflags", "nobuffer"]
                )
                return (
                    transport
                    + ["-flags", "low_delay", "-probesize", "32768", "-analyzeduration", "0"]
                    + (["-use_wallclock_as_timestamps", "1"] if stamp else [])
                    + threads
                    + pick
                    + ["-i", u]
                )
            return (["-re", "-stream_loop", "-1"] if paced else []) + threads + pick + ["-i", u]

        cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-loglevel", "info" if self.live else "error"]
        if self.low_latency:
            cmd += ["-filter_threads", "1", "-filter_complex_threads", "1"]
        cmd += opened(self.url, True)
        chain = self.filters()
        if self.alpha and self.alpha != "channel":
            if not self.live and not is_live(self.alpha):
                # MKV rounds timestamps to milliseconds; MP4 commonly preserves exact
                # frame intervals. alphamerge otherwise selects a neighbouring mask
                # on some frames. Paired files describe the same sequence of frames.
                timing = "settb=AVTB,setpts=N/FRAME_RATE/TB"
                merge = "[0:v]%s[c];[1:v]%s,format=gray[m];[c][m]alphamerge" % (timing, timing)
            else:
                merge = "[1:v]format=gray[m];[0:v][m]alphamerge"
            cmd += opened(self.alpha) + ["-filter_complex", ",".join([merge] + chain), "-pix_fmt", "rgba"]
        else:
            cmd += (["-vf", ",".join(chain)] if chain else []) + ["-pix_fmt", "rgba" if self.channels == 4 else "rgb24"]
        if self.low_latency:
            cmd += ["-threads:v", "1"]
        return cmd + (["-copyts", "-vsync", "0"] if self.live else []) + ["-f", "rawvideo", "-flush_packets", "1", "-"]

    def own_size_factors(self, fps=None):
        """One pass over an object clip that is a file: per frame the factor that takes
        the object's own size change out of the clip (clip.py), so that an object that
        comes nearer in its own video does not grow by itself in the composite.
        Returns (factors or None, what was found). A live object cannot be read ahead."""
        if self.live or self.channels != 4:
            return None, dict(rescale=False, why="a live source cannot be read ahead" if self.live else "no alpha")
        if fps is None:
            num, _, den = str(probe(self.url, "r_frame_rate").get("r_frame_rate", "30/1")).partition("/")
            fps = float(num) / float(den or 1)
        proc = subprocess.Popen(
            self.command(paced=False), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        n = self.w * self.h * 4

        def masks():
            while True:
                buf = proc.stdout.read(n)
                if len(buf) != n:
                    return
                yield np.frombuffer(buf, np.uint8).reshape(self.h, self.w, 4)[..., 3] > 127

        try:
            heights, clear = CL.measure(masks())
        finally:
            proc.kill()
            proc.wait()
            for pipe in (proc.stdout, proc.stderr):
                pipe.close()
        if len(heights) < 2 or not np.isfinite(heights).any():
            return None, dict(rescale=False, why="the object was not found in its clip")
        a = CL.analyse(heights, clear, fps)
        if not np.isfinite(a["smooth"]).any():
            return None, dict(
                rescale=False, why="the object is never clear of the border of its clip", frames=int(len(heights))
            )
        k = a["smooth"][0] / a["smooth"]
        return k, dict(
            rescale=True,
            frames=int(len(k)),
            clip_size_change=float(k.max() / k.min()),
            mode=a["mode"],
            first_height=float(heights[np.isfinite(heights)][0]),
        )

    def _listen(self, stderr):
        """What a live source's ffmpeg says: the time stamp of every frame it puts out
        (in seconds of the clock), and anything else in case it fails."""
        base, previous, offset = None, -1, 0
        for line in stderr:
            m = re.search(rb"config in time_base: (\d+)/(\d+)", line)
            if m:
                base = int(m.group(1)) / float(m.group(2))
            m = re.search(rb"showinfo.*\bn:\s*(\d+)\s+pts:\s*(-?\d+)", line)
            if m and base is not None:
                index = int(m.group(1))
                if index <= previous:  # FFmpeg reinitializes its filters if the input format changes.
                    offset += previous + 1
                previous = index
                self.stamps.put((offset + index, int(m.group(2)) * base))
            elif b"showinfo" not in line:
                self.said = (self.said + [line.decode(errors="replace").strip()])[-6:]

    def _stamp(self, index):
        """Match a timestamp by decoded frame index, even when a previous stamp was late."""
        cutoff = time.perf_counter() + self.stamp_timeout
        while True:
            if self.next_stamp is None:
                try:
                    self.next_stamp = self.stamps.get(timeout=max(0.0, cutoff - time.perf_counter()))
                except queue.Empty:
                    return None
            frame, stamp = self.next_stamp
            if frame > index:
                return None
            self.next_stamp = None
            if frame == index:
                return stamp

    def run(self):
        n = self.w * self.h * self.channels
        clock = time.time() - time.perf_counter()  # ffmpeg stamps with the wall clock, the loop times with this one
        try:
            self.proc = subprocess.Popen(
                self.command(), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )
            if self.live:
                threading.Thread(target=self._listen, args=(self.proc.stderr,), daemon=True).start()
            while not self.halt.is_set():
                buf = self.proc.stdout.read(n)
                now = time.perf_counter()
                if len(buf) != n:
                    if not self.halt.is_set():
                        err = (
                            " | ".join(self.said)
                            if self.live
                            else self.proc.stderr.read().decode(errors="replace").strip()
                        )
                        self.error = RuntimeError(
                            "%s ended after %d frames%s" % (self.url, self.count, ": " + err[-300:] if err else "")
                        )
                    break
                frame = np.frombuffer(buf, np.uint8).reshape(self.h, self.w, self.channels)
                came = now
                if self.live:
                    stamp = self._stamp(self.count)
                    if stamp is None:
                        self.unstamped += 1
                    else:
                        came = min(now, stamp - clock)
                if len(self.first) < self.keep:
                    self.first.append(frame)
                if not self.latest.put((self.count, now, frame, came)):
                    break
                self.count += 1
        except Exception as e:
            self.error = e
        finally:
            self.latest.close()
            if self.proc is not None:
                if self.proc.poll() is None:
                    self.proc.kill()
                self.proc.wait()
                for pipe in (self.proc.stdout, self.proc.stderr):
                    pipe.close()

    def stop(self):
        """End the source: its ffmpeg is killed, the reader thread cleans up after it."""
        self.halt.set()
        self.latest.close()
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
        if self.is_alive():
            self.join(timeout=5.0)


# ---------------------------------------------------------------- the heads on a stream


def first_seconds(frames, path, fps=30.0):
    """The stream's first frames as a lossless video file, for the heads (they read
    files). frames: list of uint8 [h, w, 3 or more]."""
    h, w = frames[0].shape[:2]
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "%dx%d" % (w, h),
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264rgb",
        "-preset",
        "ultrafast",
        "-qp",
        "0",
        path,
    ]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for f in frames:
            p.stdin.write(np.ascontiguousarray(f[..., :3]).tobytes())
        p.stdin.close()
    finally:
        err = p.stderr.read().decode(errors="replace").strip()
        p.stderr.close()
        if p.wait() != 0:
            raise RuntimeError("could not write %s: %s" % (path, err))
    return path


def head_numbers(path):
    """The four numbers of step 1 from a video file, by the trained head."""
    from . import numbers as numbers_module

    return numbers_module.head_numbers(path, cache=False)


def camera_from_tokens(tokens, width, height, device, head=None):
    """Step 1 on the same spatial features step 3 uses, without another encoder."""
    from . import camhead as CH
    from . import numbers as N

    if head is None:
        head, _ = CH.load(N.HEAD, device)
    with torch.inference_mode():
        features = torch.as_tensor(np.asarray(tokens, dtype=np.float32), device=device)[None]
        pooled = CH.pool_tokens(features, 24, 42)
        y = head(pooled)[0].cpu().numpy()
    return CH.camera(y, width, height)


def head_occluder(tokens, device):
    """Step 3 by the trained head, from the encoder's features of a window of the
    background (sliding.py). Its update(tokens) takes the features of every later one."""
    from . import occlusion as occlusion_module

    return occlusion_module.Occluder(tokens=tokens, device=device)


# ---------------------------------------------------------------- the loop


def stat(values):
    a = np.asarray(values, dtype=np.float64)
    return (
        dict(
            n=int(a.size),
            median=float(np.median(a)),
            mean=float(a.mean()),
            p95=float(np.percentile(a, 95)),
            max=float(a.max()),
        )
        if a.size
        else dict(n=0)
    )


class Loop:
    """input -> decode -> control and inference -> overlay -> play, for two live sources.

    bg, obj     Source objects; obj delivers RGBA (colour and alpha)
    window      as in live.py (open_window)
    numbers     the head of step 1: a function of a video file that returns the four
                numbers as a GroundCamera for the background's own picture size. It is
                run once, in the background, on the stream's first frames. By default
                the trained head shares the first sliding encoder result instead of
                encoding a file. (Tests pass a stand-in.)
    occlusion   the head of step 3: a function of (encoder features of a window of the
                background, device) that returns an Occluder; its update(features) is
                called with the features of every later window. Default: the trained
                head. "off" leaves step 3 out (tests that are about something else)
    sliding     what keeps the encoder running on the stream: a function of (w, h,
                on_result) that returns something with start(), feed(n, frame), stop()
                and error. Default: sliding.Sliding, the trained encoder on the newest
                frames, again and again. (Tests pass the stub encoder.)
    clip        (frames, step): what the encoder is given each time, so many frames,
                one every `step` frames of the stream, ending at the newest. Default
                CLIP, the two newest frames; (16, 8) is the four seconds the heads were
                trained on
    first       minimum background frames before placement; also the file-based head's
                input length when no shared encoder is available
    start       (u, v) start pixel of the foot in output pixels (default: the middle of
                the picture, three fifths of the way from the vanishing line to the bottom)
    size        output pixels per object pixel at the start. None: as the object video
                has it, but no taller than START_TALL of the picture (an object video
                may be of any size; + and - change it while running)
    factors     per frame of the object clip, the factor that takes its own size change
                out (Source.own_size_factors); None plays the clip as it is
    keys        optional key script instead of a person; seconds ends the run that long
                after the object has appeared
    camera_track  poses and intrinsics aligned to the background file. Placement and
                  WASD then use the ground plane inferred at the reference frame.
    """

    START_TALL = 0.45

    def __init__(
        self,
        bg,
        obj,
        window,
        numbers=None,
        occlusion=None,
        first=FIRST_FRAMES,
        start=None,
        size=1.0,
        speed=1.5,
        device=None,
        keys=None,
        seconds=None,
        soft=True,
        clean=1,
        min_scale=0.05,
        max_scale=4.0,
        log=print,
        factors=None,
        sliding=None,
        clip=CLIP,
        camera_track=None,
        refiner=None,
        pipeline=None,
        fov=None,
        on_output=None,
        relight=False,
        cast_shadow=True,
        foreground_gbuffer=None,
        shadow_mode="fast",
    ):
        if relight and pipeline is None:
            raise ValueError("Relighting requires the shared 720p heads")
        if foreground_gbuffer is not None and not relight:
            raise ValueError("Foreground G-buffers require relighting")
        self.bg, self.obj, self.window, self.log = bg, obj, window, log
        bg.keep = first
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.H, self.W, self.k = O.output_size(bg.h, bg.w)
        self.start, self.size, self.speed, self.soft, self.clean = (
            start,
            (None if size is None else float(size)),
            float(speed),
            soft,
            clean,
        )
        self.factors = None if factors is None else np.asarray(factors, dtype=np.float64)
        self.min_scale, self.max_scale = min_scale, max_scale
        self.script, script_s = script_events(keys) if keys else ([], 0.0)
        self.seconds = seconds if seconds is not None else (script_s + 0.2 if keys else None)
        self.numbers = numbers or head_numbers
        self.occlusion = (
            head_occluder
            if occlusion is None
            else (None if isinstance(occlusion, str) and occlusion == "off" else occlusion)
        )
        self.clip = (int(clip[0]), int(clip[1]))
        make = sliding or (
            lambda w, h, on_result: SL.Sliding(w, h, on_result, clip_frames=self.clip[0], step=self.clip[1])
        )
        self.sliding = None if self.occlusion is None or pipeline is not None else make(bg.w, bg.h, self._scene)
        self.shared_camera = self.numbers is head_numbers and self.sliding is not None
        self.feature_camera = None
        self.camera_head = None
        self.camera_track, self.reference_frame = camera_track, 0
        self.refiner = refiner
        self.shader = None
        self.foreground_gbuffer = foreground_gbuffer
        self.cast_shadow = relight and cast_shadow
        if shadow_mode not in ("fast", "hdr"):
            raise ValueError("Shadow mode must be fast or hdr")
        self.shadow_mode = shadow_mode
        self.ordered = refiner is not None or relight
        self.pipeline, self.fov, self.on_output = pipeline, fov, on_output
        if pipeline is not None:
            if (bg.h, bg.w) != NATIVE_HW:
                raise ValueError("The shared heads require a 1280×720 background")
            self.history_frames = pipeline.history_frames
            self.bg.latest = LatestHistory(self.history_frames)
            self.bg.keep = 0
        if refiner is not None:
            if self.occlusion is None or (pipeline is not None and not pipeline.heads.has_placement_head):
                raise ValueError("Live diffusion requires learned occlusion")
        if relight:
            from .relighting import COMPOSITE_HEADS, Shader

            self.shader = Shader(self.device)
            self.composite_heads = COMPOSITE_HEADS
        if self.ordered:
            self.bg.latest = FrameFIFO()
        self.passed_before = 0  # frames not handed over while the encoder's process was starting
        self.fed, self.updates, self.t_run = {}, [], None  # when each frame handed to the encoder came; what came back
        self.camera, self.occluder, self.path_b, self.y_range = None, None, None, None
        self.out = FrameFIFO() if self.ordered else Latest()
        self.halt, self.error = threading.Event(), None
        self.commands, self.lock = [], threading.Lock()
        self.keys = Keys(time.perf_counter())
        self.notes = {}
        if pipeline is not None:
            self.notes.update(history=pipeline.history_mode, enabled=list(pipeline.heads.names), inference_frames=0)

    # ---- initial placement gate; camera inferred once in _scene
    def _heads(self):
        try:
            t0 = time.perf_counter()
            while len(self.bg.first) < self.bg.keep and not self.halt.is_set():
                time.sleep(0.02)
            if self.halt.is_set():
                return
            self.notes["waited_s"] = time.perf_counter() - t0
            if self.shared_camera:
                while self.feature_camera is None:
                    if self.halt.is_set() or self.error is not None or self.sliding.error is not None:
                        return
                    time.sleep(0.01)
                cam = self.feature_camera
            else:
                with tempfile.TemporaryDirectory(prefix="compositor_stream_") as d:
                    path = first_seconds(self.bg.first, os.path.join(d, "first.mkv"))
                    t1 = time.perf_counter()
                    cam = self.numbers(path)
                    self.notes["numbers_s"] = time.perf_counter() - t1
            self.notes["read"] = [float(cam.v0), float(cam.f), float(cam.h), float(np.degrees(cam.tilt))]
            while (
                self.sliding is not None and self.occluder is None
            ):  # the object is not shown before step 3 has a scene map
                if self.halt.is_set() or self.error is not None or self.sliding.error is not None:
                    return
                time.sleep(0.01)
            self.camera = cam.scaled(self.k)  # from here on the object is placed
            self.notes["ready_s"] = time.perf_counter() - t0
        except Exception as e:
            self.error = e

    # ---- step 3's scene map, anew with every result of the encoder's sliding window
    def _scene(self, result):
        try:
            with torch.inference_mode():
                if self.shared_camera and self.feature_camera is None:
                    t1 = time.perf_counter()
                    if self.feature_camera is None and self.t_run is not None:
                        self.notes["features_s"] = t1 - self.t_run
                    if self.camera_head is None:
                        from . import camhead as CH
                        from . import numbers as N

                        self.camera_head, _ = CH.load(N.HEAD, self.device)
                    cam = camera_from_tokens(result["tokens"], self.bg.w, self.bg.h, self.device, head=self.camera_head)
                    if self.feature_camera is None:
                        self.notes["numbers_s"] = time.perf_counter() - t1
                    self.notes["shared_encoder"] = True
                    self.notes["camera_updates"] = self.notes.get("camera_updates", 0) + 1
                    if self.camera_track is not None:
                        self.reference_frame = result["frame"] % len(self.camera_track)
                    self.feature_camera = cam
                if self.occluder is None:
                    occluder = self.occlusion(result["tokens"], self.device)
                    occluder.keep_shares = False  # nothing reads them here
                    occluder(
                        torch.zeros(self.H, self.W, 3, dtype=torch.uint8, device=self.device),
                        torch.ones(96, 48, device=self.device),
                        (200, 296, 200, 248),
                        (200, 200, 248, 296),
                        (224.0, 296.0),
                    )
                    self.occluder = occluder
                    self.passed_before = int(getattr(self.sliding, "passed_over", 0))
                    if self.t_run is not None:
                        self.notes["scene_s"] = time.perf_counter() - self.t_run
                else:
                    self.occluder.update(result["tokens"])
            now, came = time.perf_counter(), self.fed.get(result["frame"])
            self.updates.append(
                (
                    now,
                    result["pass_ms"],
                    (now - came) * 1000.0 if came is not None else float("nan"),
                    self.camera is not None,
                )
            )
        except Exception as e:
            self.error = e

    # ---- control
    def _place(self, alpha=None):
        """Path B for the current camera, start and size. alpha: the object's alpha in
        its first frame shown, for a start size that was left open."""
        cam = self.camera
        if self.start is None:
            top = max(cam.v0, 0.0)  # a steep camera has its vanishing line above the picture
            v = min(self.H - 2.0, max(top + 20.0, top + 0.6 * (self.H - top)))
            self.start = (0.5 * self.W, v)
        if self.size is None:
            rows = np.flatnonzero(np.asarray(alpha).any(axis=1)) if alpha is not None else []
            tall = float(rows[-1] - rows[0] + 1) if len(rows) else 0.0
            self.size = min(1.0, self.START_TALL * self.H / tall) if tall > 0 else 1.0
        self._placement_path()
        if self.camera_track is not None:
            self.notes.update(
                camera_motion="supplied per-frame poses and intrinsics", reference_frame=self.reference_frame
            )
        return G.GroundState(*self.path_b.start)

    def _placement_path(self):
        self.path_b = (
            G.PathB(self.camera, *self.start, self.size)
            if self.camera_track is None
            else G.WorldPathB(self.camera, self.camera_track, self.reference_frame, self.start, self.size)
        )
        self.y_range = self.path_b.y_range(min_scale=self.min_scale * self.size, max_scale=self.max_scale * self.size)

    def _command(self, state, command, frame=0):
        if command[0] == "place":
            u, v = command[1:3]
            click_frame = command[3] if len(command) == 4 else frame
            X, Y = (
                self.camera.to_ground(u, v)
                if self.camera_track is None
                else self.path_b.to_ground(u, v, frame=click_frame)
            )
            if np.isfinite(X) and np.isfinite(Y):
                state.X, state.Y = float(X), float(Y)
        elif command[0] == "r":
            state.X, state.Y = self.path_b.start
        elif command[0] in ("plus", "minus"):
            self.size *= 1.05 if command[0] == "plus" else 1.0 / 1.05
            self._placement_path()
        state.advance(0.0, 0.0, self.speed, y_range=self.y_range)

    # ---- worker thread: one composite per background frame that arrives
    def _placed_mask(self, info, device):
        mask = torch.zeros((self.H, self.W), dtype=torch.bool, device=device)
        if info is not None and info["region"] is not None:
            y0, y1, x0, x1 = info["region"]
            mask[y0:y1, x0:x1] = info["mask"]
        return mask

    def _predict_heads(self, anchor, images, foreground, selection=None):
        fov = self.fov
        ref = anchor % len(self.camera_track) if self.camera_track is not None else 0
        if fov is None and self.camera_track is not None:
            fov = np.degrees(2 * np.arctan(self.W / (2 * self.camera_track.k[ref, 0, 0])))
        if fov is None and self.shader is not None and self.camera is not None:
            fov = np.degrees(2 * np.arctan(self.W / (2 * self.camera.f)))
        predict = self.pipeline.predict_window
        outputs = (
            predict(anchor, images, fov, foreground=foreground)
            if selection is None
            else predict(anchor, images, fov, foreground=foreground, selection=selection)
        )
        if outputs is None:
            return {}
        if outputs:
            self.notes["inference_frames"] += 1
        if self.camera is None:
            y = outputs.get("camera_parameters")
            if y is not None:
                from .camhead import camera

                self.camera = camera(y[0].detach().cpu().numpy(), self.W, self.H)
            else:
                focal = self.W / (2 * np.tan(np.radians(90.0 if fov is None else fov) / 2))
                self.camera = G.GroundCamera(self.H / 2, 0.0, focal, 1.7, self.W / 2, self.H / 2)
            self.reference_frame = ref
            self.notes.update(
                ready_s=time.perf_counter() - self.t_run, placement_camera="head" if y is not None else "level fallback"
            )
        return outputs

    def _placement_intrinsics(self, frame_index):
        if self.camera_track is not None:
            return self.camera_track.k[frame_index]
        cam = self.camera
        return np.array([[cam.f, 0.0, cam.cx], [0.0, cam.f, cam.cy], [0.0, 0.0, 1.0]])

    def _shading_intrinsics(self, k):
        fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
        fov = self.fov
        if fov is None:
            fov = np.degrees(2 * np.arctan(self.W / (2 * fx)))
        else:
            fx = fy = self.W / (2 * np.tan(np.radians(fov) / 2))
        return (fx, fy, cx, cy), fov

    def _ground_plane(self, frame_index):
        if self.camera_track is None:
            return self.camera.basis()[0], self.camera.h
        transform = self.camera_track.w2c[frame_index, :3]
        down = transform[:, :3] @ self.path_b.normal
        origin = transform[:, :3] @ self.path_b.origin + transform[:, 3]
        return down, float(down @ origin)

    def _work(self):
        try:
            with torch.inference_mode():
                state, seen, obj_seen, obj_item = None, 0, 0, None
                ordered_history = (
                    deque(maxlen=self.history_frames) if self.pipeline is not None and self.ordered else None
                )
                rough_frames = rough_history = None
                if self.shader is not None:
                    rough_frames = deque(maxlen=self.history_frames)
                    rough_history = self.pipeline.new_history()
                if self.cast_shadow:
                    from .shadows import cast

                    if self.shadow_mode == "fast":
                        from .fast_shadows import GroundShadow

                        fast_shadow = GroundShadow()
                while not self.halt.is_set():
                    if self.pipeline is not None and ordered_history is None:
                        seen, item, images = self.bg.latest.get_window(seen, timeout=0.2)
                    else:
                        seen, item = self.bg.latest.get(seen, timeout=0.2)
                    if item is None:
                        if self.bg.error is not None:
                            raise self.bg.error
                        if self.bg.latest.closed:
                            break
                        continue
                    n_bg, t_arrive, bg_np, t_input = item
                    if self.sliding is not None:  # hands the frame over and returns at once
                        self.fed[n_bg] = t_input
                        self.fed.pop(n_bg - 900, None)
                        self.sliding.feed(n_bg, bg_np)
                    t_start = time.perf_counter()
                    obj_seen, newer = self.obj.latest.get(obj_seen, timeout=0.0)
                    obj_item = newer if newer is not None else obj_item
                    if self.obj.error is not None:
                        raise self.obj.error
                    head_outputs = {}
                    clean_heads = None
                    if rough_frames is not None:
                        rough_frames.append(bg_np)
                        selected = self.pipeline.heads.snapshot()
                        clean_heads = tuple((k, v) for k, v in selected if k not in self.composite_heads)
                        composite_heads = tuple((k, v) for k, v in selected if k in self.composite_heads)
                    if self.pipeline is not None:
                        if ordered_history is not None:
                            ordered_history.append(bg_np)
                            images = ordered_history
                        head_outputs = self._predict_heads(
                            n_bg, images, obj_item[2] if obj_item is not None else None, clean_heads
                        )
                    t_sample = time.perf_counter()
                    held, changes = self.keys.sample(t_sample)
                    placed, place, world, refined, relit, shadowed = False, None, None, False, False, False
                    if self.camera is not None and obj_item is not None:
                        back = O.resize_background(torch.from_numpy(bg_np.copy()).to(self.device), (self.H, self.W))
                        if state is None:
                            state = self._place(obj_item[2][..., 3] > 127)
                        with self.lock:
                            commands, self.commands = self.commands, []
                        frame_index = 0 if self.camera_track is None else n_bg % len(self.camera_track)
                        for c in commands:
                            self._command(state, c, frame_index)
                        state.advance(held["d"] - held["a"], held["w"] - held["s"], self.speed, y_range=self.y_range)
                        grow = 1.0 if self.factors is None else float(self.factors[obj_item[0] % len(self.factors)])
                        edge_clean = self.clean if self.soft else 0
                        if self.pipeline is not None and torch.device(self.device).type == "cuda":
                            canvas = O.stream_canvas(
                                obj_item[2], self.device, soft=self.soft, clean=edge_clean, size_factor=grow
                            )
                        else:
                            rgba = torch.from_numpy(obj_item[2].copy()).to(self.device)
                            canvas = O.make_canvas(
                                rgba[..., :3], rgba[..., 3] > 127, soft=self.soft, clean=edge_clean, size_factor=grow
                            )
                        if self.camera_track is None:
                            C = self.path_b.matrix(state.X, state.Y)
                        else:
                            C = self.path_b.matrix(state.X, state.Y, frame_index, canvas)
                            world = self.path_b.world_point(state.X, state.Y).tolist()
                        frame, info = back, None
                        if C is not None:
                            occ = None
                            placement = getattr(head_outputs, "placement", None)
                            if canvas is not None and placement is not None:
                                box, foot = Scene.placed(canvas, C)
                                occ = lambda alpha, region: placement(head_outputs, back, alpha, region, box, foot)
                            elif self.occluder is not None and canvas is not None:
                                box, foot = Scene.placed(canvas, C)
                                occ = lambda alpha, region, b=box, f=foot, bg=back: self.occluder(
                                    bg, alpha, region, b, f
                                )
                            frame, info = O.composite(
                                back,
                                canvas,
                                C,
                                occlusion=occ,
                                return_mask=self.refiner is not None,
                                return_layer=self.shader is not None,
                            )
                            placed, place = bool(info["visible"]), G.projected_placement(C)
                        if rough_history is not None and (
                            placed or (self.cast_shadow and C is not None and canvas is not None)
                        ):
                            rough = frame.cpu().numpy() if placed else bg_np
                            rough_frames[-1] = rough
                            bundle = rough_history.encode_window(n_bg, rough_frames)
                            k = self._placement_intrinsics(frame_index)
                            intrinsics, fov = self._shading_intrinsics(k)
                            estimates = self.pipeline.heads.predict(bundle, rough, fov, selection=composite_heads)
                            estimates["hdr"] = head_outputs["hdr"]
                            shadow = None
                            if self.cast_shadow:
                                down, height = self._ground_plane(frame_index)
                                if self.shadow_mode == "fast":
                                    rotation = (
                                        None
                                        if self.camera_track is None
                                        else self.camera_track.c2w[frame_index, :3, :3]
                                    )
                                    shadow = fast_shadow.cast(canvas, C, k, down, height, estimates, bg_np, rotation)
                                else:
                                    shadow = cast(canvas, C, k, down, height, estimates)
                            shading = {"shadow": shadow}
                            if self.foreground_gbuffer is not None and placed:
                                shading["foreground_gbuffer"] = self.foreground_gbuffer(obj_item[0], canvas, C, info)
                            frame, gain = self.shader.render(back, frame, info, estimates, intrinsics, **shading)
                            relit, shadowed = placed, shadow is not None
                            if self.on_output is not None:
                                head_outputs.update(estimates, rough_composite=rough)
                                if placed:
                                    head_outputs.update(
                                        relight_region=info["region"],
                                        relight_alpha=info["alpha"],
                                        relight_exposure=gain,
                                    )
                                if shadowed:
                                    head_outputs.update(shadow_region=shadow.region, shadow_gain=shadow.gain)
                        if self.refiner is not None:
                            frame = self.refiner.render_tensor(frame, self._placed_mask(info, frame.device))
                            refined = True
                        frame_np = frame.cpu().numpy()
                    elif bg_np.shape[:2] == (self.H, self.W):
                        frame_np = bg_np
                    else:
                        frame_np = (
                            O.resize_background(torch.from_numpy(bg_np.copy()).to(self.device), (self.H, self.W))
                            .cpu()
                            .numpy()
                        )
                    self.out.put(
                        dict(
                            frame=frame_np,
                            n_bg=n_bg,
                            t_arrive=t_arrive,
                            t_input=t_input,
                            t_start=t_start,
                            t_sample=t_sample,
                            t_done=time.perf_counter(),
                            changes=changes,
                            placed=placed,
                            place=place,
                            state=(state.X, state.Y) if state is not None else None,
                            world=world,
                            refined=refined,
                            relit=relit,
                            shadowed=shadowed,
                            n_fg=obj_item[0] if obj_item is not None else None,
                            heads=dict(head_outputs),
                        )
                    )
        except Exception as e:
            if not self.halt.is_set():
                self.error = e
        finally:
            self.out.close()

    def _warm(self):
        """One composite of made-up frames before the sources start, so that the first
        real frame does not pay for the device's start-up (half a second on a GPU)."""
        with torch.inference_mode():
            back = torch.zeros(self.H, self.W, 3, dtype=torch.uint8, device=self.device)
            rgb = torch.zeros(64, 64, 3, dtype=torch.uint8, device=self.device)
            mask = torch.zeros(64, 64, dtype=torch.bool, device=self.device)
            mask[8:56, 16:48] = True
            canvas = O.make_canvas(rgb, mask, soft=self.soft, clean=self.clean if self.soft else 0)
            O.composite(back, canvas, G.path_b_matrix(1.0, 0.5 * self.W, 0.5 * self.H))[0].cpu()

    # ---- main thread: the window
    def run(self):
        window = self.window
        try:
            if self.pipeline is not None:
                if self.shader is not None:
                    from .relighting import REQUIRED_HEADS

                    shared_dense = "geometry_materials" in self.pipeline.heads.names
                    for name in REQUIRED_HEADS:
                        if shared_dense and name in ("geometry", "materials"):
                            continue
                        self.pipeline.heads.enable(name)
                    self.notes["enabled"] = list(self.pipeline.heads.names)
                self.pipeline.prepare()
            self._warm()
        except BaseException:
            window.close()
            raise
        self.t_run = time.perf_counter()
        if self.sliding is not None:
            self.sliding.start()  # the encoder loads while the first frames come
        for s in (self.bg, self.obj):
            s.start()
        worker = threading.Thread(target=self._work, daemon=True, name="compositing")
        worker.start()
        if self.pipeline is None:
            threading.Thread(target=self._heads, daemon=True, name="heads").start()
        script, quit_asked, t0, last_title, seen = list(self.script), False, None, 0.0, 0
        lag, inside, whole, work, show, delays, presents, track, placed_at = [], [], [], [], [], [], [], [], None
        world_track = []
        frame_ready, refined_ready, relit_frames, shadowed_frames = [], [], 0, 0
        shown_frame = None
        draining = False
        try:
            while True:
                if self.error is None and self.sliding is not None:
                    self.error = self.sliding.error
                if self.error is not None:
                    raise self.error
                for ev in window.poll():
                    if ev[0] == "quit":
                        quit_asked = True
                    elif ev[0] == "down":
                        self.keys.down(ev[1], ev[2])
                    elif ev[0] == "up":
                        self.keys.up(ev[1], ev[2])
                    elif ev[0] in ("click", "command"):
                        command = ("place", ev[1], ev[2]) if ev[0] == "click" else (ev[1],)
                        if ev[0] == "click" and shown_frame is not None and self.camera_track is not None:
                            command += (shown_frame % len(self.camera_track),)
                        with self.lock:
                            self.commands.append(command)
                if quit_asked and not draining:
                    if not self.ordered:
                        break
                    self.bg.stop()
                    draining = True
                now = time.perf_counter()
                while t0 is not None and script and t0 + script[0][0] <= now:
                    at, what, key = script.pop(0)
                    (self.keys.down if what == "down" else self.keys.up)(key, t0 + at)
                seen, out = self.out.get(seen, timeout=0.002)
                if out is None:
                    if self.out.closed and self.error is None:
                        break
                    continue
                t_show = time.perf_counter()
                window.show(out["frame"])
                shown_frame = out["n_bg"]
                t_shown = time.perf_counter()
                if self.on_output is not None:
                    self.on_output(out)
                if t0 is None and (out["placed"] or (self.pipeline is not None and out["state"] is not None)):
                    t0 = t_shown  # the key script and the clock start with the first picture of the object
                    placed_at = len(presents)
                presents.append(t_shown)
                relit_frames += out["relit"]
                shadowed_frames += out["shadowed"]
                if self.refiner is not None:
                    ready = (out["t_done"] - out["t_input"]) * 1000.0
                    frame_ready.append(ready)
                    if out["refined"]:
                        refined_ready.append(ready)
                if out["placed"]:  # the timings are of frames with the object in them
                    lag.append((t_shown - out["t_arrive"]) * 1000.0)
                    inside.append((out["t_arrive"] - out["t_input"]) * 1000.0)
                    whole.append((t_shown - out["t_input"]) * 1000.0)
                    work.append((out["t_done"] - out["t_start"]) * 1000.0)
                    show.append((t_shown - t_show) * 1000.0)
                delays += [(t_shown - c) * 1000.0 for c in out["changes"]]
                if out["place"] is not None:
                    track.append(out["place"] + out["state"])
                if out["world"] is not None:
                    world_track.append((out["n_bg"], *out["world"]))
                if t_shown - last_title > 0.5 and len(presents) > 5:
                    last_title = t_shown
                    span = presents[-1] - presents[max(0, len(presents) - 31)]
                    recent = [u[0] for u in self.updates[-60:] if u[0] > t_shown - 2.0]
                    window.set_title(
                        "compositor stream | %.1f frames per second | %.0f ms from input to screen%s%s | W A S D move, Q quit"
                        % (
                            min(30, len(presents) - 1) / span if span > 0 else 0.0,
                            float(np.mean(whole[-30:])) if whole else 0.0,
                            " | scene read %.0f times a second" % (len(recent) / 2.0) if recent else "",
                            "" if out["placed"] else " | waiting for the heads",
                        )
                    )
                if self.seconds is not None and t0 is not None and t_shown - t0 >= self.seconds:
                    quit_asked = True
        except KeyboardInterrupt:
            pass
        finally:
            self.halt.set()
            self.out.close()
            for s in (self.bg, self.obj):
                s.stop()
            worker.join(timeout=5.0)
            if self.sliding is not None:
                self.sliding.stop()
            window.close()
        if self.error is not None:
            raise self.error
        seconds = presents[-1] - presents[0] if len(presents) > 1 else 0.0
        with_object = [u for u in self.updates if u[3]]  # the scene maps that came while the object was shown
        took = with_object[-1][0] - with_object[0][0] if len(with_object) > 1 else 0.0
        scene = (
            dict(
                updates=len(self.updates),
                with_object=len(with_object),
                per_second=float((len(with_object) - 1) / took) if took > 0 else 0.0,
                pass_ms=stat([u[1] for u in with_object]),
                age_ms=stat([u[2] for u in with_object if np.isfinite(u[2])]),
                frames_passed_over=int(getattr(self.sliding, "passed_over", 0)) - self.passed_before,
                clip=list(getattr(self.sliding, "clip", self.clip)),
            )
            if self.sliding is not None
            else None
        )
        summary = dict(
            window=window.name,
            frames=len(presents),
            seconds=float(seconds),
            size=(self.W, self.H),
            fps=float((len(presents) - 1) / seconds) if seconds > 0 else 0.0,
            arrived=int(self.bg.count),
            not_composited=int(self.bg.latest.dropped),
            not_shown=int(self.out.dropped),
            object_frames=int(self.obj.count),
            frames_before_the_object=placed_at,
            live_input=bool(self.bg.live),
            unstamped=int(self.bg.unstamped),
            input_to_screen_ms=stat(whole),
            input_to_decoded_ms=stat(inside),
            decoded_to_screen_ms=stat(lag),
            compose_ms=stat(work),
            show_ms=stat(show),
            key_to_picture_ms=stat(delays),
            gap_ms=stat(np.diff(presents) * 1000.0 if len(presents) > 1 else []),
            track=track,
            heads=dict(self.notes),
            start=self.start,
            start_scale=self.size,
            scene=scene,
        )
        if self.camera_track is not None:
            summary["world_track"] = world_track
        if self.refiner is not None:
            summary["diffusion"] = dict(
                refined_frames=len(refined_ready),
                frame_ready_ms=stat(frame_ready),
                refined_ready_ms=stat(refined_ready),
                over_100ms=sum(ms > 100 for ms in frame_ready),
            )
        if self.shader is not None:
            summary["relighting"] = dict(
                relit_frames=relit_frames,
                shadowed_frames=shadowed_frames,
                cast_shadow=self.cast_shadow,
                shadow_mode=self.shadow_mode,
            )
        return summary


def report(s):
    """The summary of a run as text lines."""
    lines = [
        "%d frames shown in %.1f s on a %s window: %.1f frames per second"
        % (s["frames"], s["seconds"], s["window"], s["fps"]),
        "background frames arrived %d, not composited (a newer one came first) %d, composited but not shown %d"
        % (s["arrived"], s["not_composited"], s["not_shown"]),
    ]
    a, i, c, w = s["input_to_screen_ms"], s["input_to_decoded_ms"], s["compose_ms"], s["show_ms"]
    if a["n"]:
        lines.append(
            "from a frame's arrival at the input to the screen, over the %d frames with the object: %.1f ms at the median, "
            "%.1f ms at the 95th percentile, %.1f ms at worst" % (a["n"], a["median"], a["p95"], a["max"])
        )
        if s["live_input"]:
            lines.append(
                "  of that at the median: %.1f ms in ffmpeg (receiving, buffering, decoding), %.1f ms compositing, %.1f ms showing"
                % (i["median"], c["median"], w["median"])
            )
        else:
            lines.append(
                "  of that at the median: %.1f ms compositing, %.1f ms showing. The input is a file read at its own rate: a frame "
                "counts as arrived when the reader hands it over, as from a camera; a network stream adds its receiving and decoding"
                % (c["median"], w["median"])
            )
    d = s["key_to_picture_ms"]
    if d["n"]:
        lines.append(
            "from a key going down or up to the picture that shows it: %.0f ms on average, %.0f ms at the 95th percentile, "
            "%.0f ms at worst (%d key events)" % (d["mean"], d["p95"], d["max"], d["n"])
        )
    h = s["heads"]
    if "history" in h:
        lines.append(
            "%s shared JEPA: %s, %d frames inferred"
            % (h["history"], ", ".join(h["enabled"]) or "heads disabled", h["inference_frames"])
        )
        if "ready_s" in h:
            lines.append("placement ready after %.2f s, camera from %s" % (h["ready_s"], h["placement_camera"]))
    elif h:
        if h.get("shared_encoder"):
            lines.append(
                "shared encoder: first features %.1f s after the start; camera inferred from %d feature result(s), then held fixed"
                % (h.get("features_s", 0.0), h.get("camera_updates", 0))
            )
        lines.append(
            "step 1's head: %.1f s for the stream's first frames, then %.1f s for the numbers%s; the object was on screen %.1f s "
            "after the start"
            % (
                h.get("waited_s", 0.0),
                h.get("numbers_s", 0.0),
                "; step 3 had its first scene map %.1f s after the start" % h["scene_s"] if "scene_s" in h else "",
                h.get("ready_s", 0.0),
            )
        )
    c = s.get("scene")
    if c and c["with_object"] > 1:
        lines.append(
            "step 3 read the background anew %d times while the object was shown, %.1f times a second (one pass of the encoder "
            "over %s: %.0f ms at the median, its waits for the gaps between frames included); a new scene map "
            "was in use %.0f ms after the newest frame in it had arrived (95th percentile %.0f ms)%s"
            % (
                c["with_object"],
                c["per_second"],
                "the %d newest frames" % c["clip"][0]
                if c["clip"][1] == 1
                else "%d frames, one every %d, up to the newest" % tuple(c["clip"]),
                c["pass_ms"]["median"],
                c["age_ms"].get("median", float("nan")),
                c["age_ms"].get("p95", float("nan")),
                "; %d frames were not handed to the encoder in time" % c["frames_passed_over"]
                if c["frames_passed_over"]
                else "",
            )
        )
    if h.get("read"):
        lines.append(
            "the head read off the background: vanishing line row %.0f, focal length %.0f px, camera %.2f m from the ground, "
            "tilted down %.1f degrees; the object started at pixel (%.0f, %.0f), %.2f output pixels per object pixel"
            % (h["read"][0], h["read"][1], h["read"][2], h["read"][3], s["start"][0], s["start"][1], s["start_scale"])
        )
    if h.get("camera_motion"):
        lines.append(
            "World placement uses the learned ground plane from frame %d and the supplied camera track."
            % h["reference_frame"]
        )
    if (relighting := s.get("relighting")) is not None:
        lines.append(f"Second pass shaded the foreground in {relighting['relit_frames']} frames")
        if relighting["cast_shadow"]:
            lines.append(
                f"{relighting['shadow_mode']} ground shadow rendered in {relighting['shadowed_frames']} frames"
            )
    if (refinement := s.get("diffusion")) is not None:
        ready = refinement["frame_ready_ms"]
        lines.append(
            f"Live diffusion completed on {refinement['refined_frames']} frames, "
            f"{refinement['over_100ms']} of {ready['n']} frames over 100 ms to ready"
        )
        if ready["n"]:
            lines.append(
                f"Input to frame ready: {ready['median']:.1f} ms median, {ready['p95']:.1f} ms p95, {ready['max']:.1f} ms max"
            )
    return lines


# ---------------------------------------------------------------- command line


def take_source(name, role):
    """ "take:<id>[/cam]" -> (url, alpha url or None): the video files of a stored take.
    Only file names are taken from the take; no label is read."""
    from .takes import Take

    spec = name[5:]
    tid, slash, cam = spec.rpartition("/")
    if not slash or os.path.isdir(spec):
        tid, cam = spec, "cam1"
    t, cam = Take(tid), cam or "cam1"
    if role == "bg":
        return t.path("bg", cam, "rgb"), None
    return t.path("fg", cam, "object_on_green"), t.path("fg", cam, "mask_full")


def open_sources(bg, obj, obj_alpha=None, obj_key=None, log=print, *, background_size=None):
    """The two sources of a run, from what the user names.

    bg   "camera" (this machine's first camera; "camera:1" its second), a device, a
         network address, a video file, or "take:<id>[/cam]" (the background clip of a
         stored take). A picture that is not 16:9 is cut to that shape about its middle.
    obj  an object video: "take:<id>[/cam]" (the object clip of a stored take, with its
         stored mask), or any video in which the object can be told from the rest
         without guessing: one with an alpha channel, one with a second video as alpha
         (obj_alpha), or one of the object on a plain backdrop (found from the border of
         its first frame, or given as obj_key = (r, g, b)).
    Returns (background Source, object Source, clean): clean is how many pixels of the
    object's edge take their colour from further inside (more where a backdrop was cut
    away, whose colour bleeds into the edge)."""
    bg_url = camera_device(bg) or (take_source(bg, "bg")[0] if bg.startswith("take:") else bg)
    if obj.startswith("take:"):
        obj_url, form = take_source(obj, "obj")[0], dict(alpha=take_source(obj, "obj")[1])
    else:
        obj_url = camera_device(obj) or obj
        form = object_form(obj_url, obj_alpha, obj_key)
    if form.get("key"):
        log("the object is cut off its backdrop of colour %02X%02X%02X" % tuple(form["key"]))
    back = Source(bg_url, name="background", size=background_size, fit=ASPECT)
    thing = Source(obj_url, name="object", **form)
    return back, thing, (2 if form.get("key") or not obj.startswith("take:") else 1)


def run(
    bg,
    obj,
    obj_alpha=None,
    obj_key=None,
    start=None,
    size=None,
    speed=1.5,
    window="auto",
    keys=None,
    seconds=None,
    device=None,
    rescale=True,
    log=print,
    clip=None,
    *,
    background_size=CAMERA[:2],
    camera_track=None,
    diffusion_checkpoint=None,
    heads=None,
    pipeline=None,
    fov=None,
    on_output=None,
    head_output=None,
    relight=False,
    cast_shadow=None,
    single_frame=False,
    dino_size=None,
    dino_generation=2,
    relight_geometry_checkpoint=None,
    shadow_mode="fast",
):
    """Run a stream and optionally send each presented RGB frame and head outputs to a sink.

    ``on_output`` receives the composite (``frame``), source indices (``n_bg`` and
    ``n_fg``), and the same-frame ``heads`` dictionary. A supplied Pipeline may
    contain custom heads. An explicit ``clip`` selects legacy streaming.
    ``relight`` estimates HDR on the clean background and dense buffers on the rough composite.
    ``single_frame`` selects the retrained 1x1 relighting heads for both passes.
    ``dino_size`` and ``dino_generation`` select DINO for the rough-composite geometry pass.
    ``cast_shadow=False`` disables shadows. ``shadow_mode='hdr'`` integrates the full environment.
    """
    if device is None:
        device = str(pipeline.device) if pipeline is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    if clip is not None and (heads is not None or pipeline is not None):
        raise ValueError("Select modular heads or a legacy --clip")
    if heads is not None and pipeline is not None:
        raise ValueError("Set heads on the supplied pipeline")
    if fov is not None and (clip is not None or not 0 < fov < 180):
        raise ValueError("--fov needs the shared pipeline and a horizontal angle between 0 and 180 degrees")
    if head_output is not None and clip is not None:
        raise ValueError("--head-output needs the shared pipeline")
    if relight and clip is not None:
        raise ValueError("--relight needs the shared 720p pipeline")
    if cast_shadow is True and not relight:
        raise ValueError("--cast-shadow requires --relight")
    if single_frame and (not relight or heads is not None or pipeline is not None):
        raise ValueError("--single-frame requires --relight and selects its own heads")
    if dino_size is not None and not single_frame:
        raise ValueError("--dino-size requires --single-frame and --relight")
    if dino_generation != 2 and dino_size is None:
        raise ValueError("--dino-generation requires --dino-size")
    if relight_geometry_checkpoint is not None and not single_frame:
        raise ValueError("--relight-geometry-checkpoint requires --single-frame and --relight")
    back, thing, clean = open_sources(bg, obj, obj_alpha, obj_key, log, background_size=background_size)
    factors = None
    if rescale:
        factors, found = thing.own_size_factors()
        if factors is not None:
            log(
                "the object changes its own size %.2f times within its clip of %d frames; that is taken out"
                % (found["clip_size_change"], found["frames"])
            )
        elif not thing.live:
            log("the object clip is played as it is: %s" % found.get("why"))
    H, W, _ = O.output_size(back.h, back.w)
    if clip is None:
        if (back.h, back.w) != NATIVE_HW:
            raise ValueError("The shared heads require a 1280×720 background")
        if single_frame:
            from .shared_heads import Pipeline

            pipeline = Pipeline.single_frame_relight(
                HEAD_ROOT,
                device=device,
                dino_size=dino_size,
                dino_generation=dino_generation,
                geometry_checkpoint=relight_geometry_checkpoint,
            )
        elif pipeline is None:
            from .shared_heads import HEAD_NAMES, Pipeline

            selected = DEFAULT_HEADS if heads is None else heads
            if isinstance(selected, str):
                if selected == "all":
                    selected = HEAD_NAMES
                elif selected == "none":
                    selected = ()
                else:
                    selected = tuple(name.strip() for name in selected.split(","))
            pipeline = Pipeline(HEAD_ROOT, device=device, enabled=selected)
        elif torch.device(pipeline.device) != torch.device(device):
            raise ValueError("The supplied pipeline and compositor must use the same device")
    if camera_track is not None:
        if back.live:
            raise ValueError("The frame-indexed camera track requires a matching background file")
        track = G.CameraTrack.load(camera_track)
        source = probe(back.url, "width,height,nb_frames")
        if (track.width, track.height) != (source["width"], source["height"]):
            raise ValueError("Camera track calibration raster does not match the background file")
        frames = source.get("nb_frames", "")
        if str(frames).isdigit() and len(track) != int(frames):
            raise ValueError("The camera track must cover every frame of the background file")
        crop = fitted(track.width, track.height, back.crop) if back.crop else None
        camera_track = track.resized(W, H, crop)
    with ExitStack() as resources:
        refiner = None
        if diffusion_checkpoint is not None:
            if (H, W) != NATIVE_HW:
                raise ValueError("Live diffusion requires 1280×720 input")
            from diffuse.live import LiveDiffusion

            threads = torch.get_num_threads()
            if threads > 4:
                torch.set_num_threads(4)
                resources.callback(torch.set_num_threads, threads)
            refiner = LiveDiffusion(diffusion_checkpoint, device)
            if refiner.variant not in ("rgb", "rgb_jepa"):
                raise ValueError("The camera compositor needs an RGB or RGB+JEPA checkpoint.")
            back.low_latency = thing.low_latency = True
            back.stamp_timeout = 0.002
        sink = on_output
        if head_output is not None:
            folder = Path(head_output)
            folder.mkdir(parents=True, exist_ok=True)
            if any(folder.glob("frame_*.npz")):
                raise ValueError("--head-output requires a directory without previous frame outputs")

            def sink(item):
                values = {
                    k: v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v)
                    for k, v in item["heads"].items()
                    if k != "occlusion_context"
                }
                path = folder / f"frame_{item['n_bg']:08d}.npz"
                with path.with_suffix(".tmp").open("wb") as file:
                    np.savez(
                        file,
                        frame=item["frame"],
                        n_bg=item["n_bg"],
                        n_fg=-1 if item["n_fg"] is None else item["n_fg"],
                        **values,
                    )
                path.with_suffix(".tmp").replace(path)
                if on_output is not None:
                    on_output(item)

        win = open_window(window, W, H, "compositor")
        loop = Loop(
            back,
            thing,
            win,
            start=start,
            size=size,
            speed=speed,
            device=device,
            keys=keys,
            seconds=seconds,
            clean=clean,
            factors=factors,
            log=log,
            clip=clip or CLIP,
            camera_track=camera_track,
            refiner=refiner,
            pipeline=pipeline,
            fov=fov,
            on_output=sink,
            relight=relight,
            cast_shadow=cast_shadow is not False,
            shadow_mode=shadow_mode,
        )
        summary = loop.run()
    for line in report(summary):
        log(line)
    return summary


def colour(text):
    """ "00FF00" or "0,255,0" -> (r, g, b)."""
    text = text.strip().lstrip("#")
    if "," in text:
        return tuple(int(x) for x in text.split(","))
    return tuple(int(text[i : i + 2], 16) for i in (0, 2, 4))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Live streaming: input, decode, control and inference, overlay, play.")
    ap.add_argument(
        "--bg",
        required=True,
        help="background: camera (this machine's first camera; camera:1 the second), a device, a network "
        "address, a video file, or take:<id>[/cam]",
    )
    ap.add_argument(
        "--obj",
        "--fg",
        required=True,
        help="object video: take:<id>[/cam], or a video with an alpha channel, with --obj-alpha, "
        "or of the object on a plain backdrop",
    )
    ap.add_argument("--obj-alpha", "--fg-alpha", default=None, help="a video whose grey value is the object's alpha")
    ap.add_argument(
        "--obj-key",
        default=None,
        help="colour of the plain backdrop the object stands on, RRGGBB (default: found from the border "
        "of the object video's first frame)",
    )
    ap.add_argument(
        "--start", default=None, help="u,v: start pixel of the foot (default: the middle, below the vanishing line)"
    )
    ap.add_argument(
        "--size",
        type=float,
        default=None,
        help="output pixels per object pixel at the start (default: as the object video has "
        "it, at most 45 %% of the picture's height); + and - change it while running",
    )
    ap.add_argument("--speed", type=float, default=1.5, help="metres per second")
    ap.add_argument(
        "--rescale",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="take the object's own size change out of its clip (an object video that is a file; default: on)",
    )
    ap.add_argument("--window", default="auto", choices=("auto", "glfw", "tk", "none"))
    ap.add_argument("--keys", default=None, help='key script instead of a person, for example "d:1,w:2"')
    ap.add_argument("--seconds", type=float, default=None, help="end the run this long after the object appears")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument(
        "--camera-track", help="frame-aligned OpenCV poses and intrinsics for world placement on a background file"
    )
    ap.add_argument("--diffusion-checkpoint", help="One-pass RGB or RGB+JEPA checkpoint for live 720p refinement")
    ap.add_argument(
        "--relight",
        action="store_true",
        help="Shade the foreground using clean-background HDR and rough-composite G-buffers",
    )
    ap.add_argument(
        "--single-frame",
        action="store_true",
        help="Use the retrained 1x1 JEPA and shared geometry/material head with --relight",
    )
    ap.add_argument(
        "--dino-size",
        choices=("s", "b", "l"),
        help="Use DINO for rough-composite geometry with --single-frame --relight",
    )
    ap.add_argument(
        "--dino-generation",
        type=int,
        choices=(2, 3),
        default=2,
        help="DINO generation for the rough-composite pass (default: 2)",
    )
    ap.add_argument("--relight-geometry-checkpoint", help="Override the single-frame relighting geometry checkpoint")
    ap.add_argument(
        "--cast-shadow",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Cast a ground shadow (enabled with --relight)",
    )
    ap.add_argument(
        "--shadow-mode",
        choices=("fast", "hdr"),
        default="fast",
        help="Use a stable soft key and contact shadow, or integrate all HDR directions (hdr)",
    )
    ap.add_argument(
        "--heads",
        help="Comma-separated camera,occlusion,geometry,segmentation,materials,sun,hdr, or all or none. Default: camera,occlusion",
    )
    ap.add_argument(
        "--head-output", help="Save the composite and enabled head outputs by background frame in this directory (.npz)"
    )
    ap.add_argument(
        "--fov", type=float, help="Background horizontal FOV in degrees for HDR lighting and fallback placement"
    )
    ap.add_argument("--source-resolution", action="store_true", help="Use the source raster and legacy encoder")
    ap.add_argument("--clip", help="Use the legacy FRAMESxSTEP encoder, for example 2x1 or 16x8")
    a = ap.parse_args(argv)
    try:
        run(
            a.bg,
            a.obj,
            obj_alpha=a.obj_alpha,
            obj_key=colour(a.obj_key) if a.obj_key else None,
            start=tuple(float(x) for x in a.start.split(",")) if a.start else None,
            size=a.size,
            speed=a.speed,
            window=a.window,
            keys=a.keys,
            seconds=a.seconds,
            device=a.device,
            rescale=a.rescale,
            clip=clip_of(a.clip) if a.clip else CLIP if a.source_resolution else None,
            background_size=None if a.source_resolution else CAMERA[:2],
            camera_track=a.camera_track,
            diffusion_checkpoint=a.diffusion_checkpoint,
            heads=a.heads,
            fov=a.fov,
            head_output=a.head_output,
            relight=a.relight,
            cast_shadow=a.cast_shadow,
            shadow_mode=a.shadow_mode,
            single_frame=a.single_frame,
            dino_size=a.dino_size,
            dino_generation=a.dino_generation,
            relight_geometry_checkpoint=a.relight_geometry_checkpoint,
        )
    except ValueError as e:
        ap.error(str(e))


if __name__ == "__main__":
    with terminal_kept():
        main()
