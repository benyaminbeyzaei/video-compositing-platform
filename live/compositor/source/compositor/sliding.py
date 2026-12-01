"""The encoder kept running on a live background: a sliding window over the stream.

A head that reads a stream once describes its first seconds for ever. Here the encoder
stays loaded in its own process (vjepa/vj_stream.py) and reads the newest four seconds
again and again, as fast as it can; every result is handed over the moment it is there.
The loop that shows the pictures never waits for it:

    feed(n, frame)      takes a frame and returns at once
    on_result(result)   is called, from a thread of its own, with every result:
                        result["tokens"]   float16 [cells, 768], the encoder's features of
                                           the window, averaged over time, one per 16 px block
                        result["frame"]    the number of the newest frame in the window
                        result["frames"]   the numbers of all its frames
                        result["pass_ms"]  what the encoder took

Its input is the background stream and nothing else.
"""

import fcntl
import json
import os
import struct
import subprocess
import sys
import threading
import time
from collections import deque

import numpy as np

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vjepa", "vj_stream.py")
CLIP_FRAMES, STEP = 16, 8  # the clip the heads were trained on: 16 frames at every 8th frame


# ---------------------------------------------------------------- what the encoder's process works by


def window_frames(held, end, clip_frames=CLIP_FRAMES, step=STEP):
    """The frames of the clip that ends at frame `end`: `clip_frames` frame numbers, one
    every `step` frames back from `end`, taken from the numbers held (ascending). Where
    a frame never came, the nearest one held stands in. None while the window is not
    full (the oldest frame wanted is older than anything held) or `end` is not held."""
    want = [end - step * k for k in range(clip_frames - 1, -1, -1)]
    if not len(held) or held[0] > want[0] or held[-1] < end:
        return None
    if len(held) == 1:
        return [int(held[0])] * clip_frames
    held = np.asarray(held)
    at = np.clip(np.searchsorted(held, want), 1, len(held) - 1)
    nearer_below = np.abs(held[at - 1] - want) <= np.abs(held[at] - want)
    return [int(x) for x in np.where(nearer_below, held[at - 1], held[at])]


def area_taps(n_out, n_in):
    """Averaging a row of n_in pixels onto n_out, each new pixel the mean of the stretch
    of the row it covers (what ffmpeg's scale does with flags=area, by which the
    training clips were brought to size): (index int64 [n_out, K], weight float64
    [n_out, K]) of the old pixels that make each new one; the weights of a new pixel
    add up to 1."""
    r = n_in / float(n_out)
    rows = []
    for i in range(n_out):
        a, b = i * r, (i + 1) * r
        js = range(int(np.floor(a + 1e-9)), min(int(np.ceil(b - 1e-9)), n_in))
        rows.append([(j, min(b, j + 1.0) - max(a, float(j))) for j in js])
    K = max(len(x) for x in rows)
    index, weight = np.zeros((n_out, K), dtype=np.int64), np.zeros((n_out, K))
    for i, x in enumerate(rows):
        for k, (j, w) in enumerate(x):
            index[i, k], weight[i, k] = j, w
        index[i, len(x) :] = x[-1][0]  # unused taps: any pixel, weight 0
    return index, weight / weight.sum(axis=1, keepdims=True)


def resize_by_area(frame, rows, cols):
    """A picture tensor [h, w, c] brought to the size of the taps (area_taps for its
    rows and its columns, as tensors on the picture's device): float [rows, cols, c]."""
    (ri, rw), (ci, cw) = rows, cols
    x = (frame.float()[ri] * rw[:, :, None, None]).sum(dim=1)
    return (x[:, ci] * cw[None, :, :, None]).sum(dim=2)


HOLD_MS = 10.0  # so long after a frame has come the GPU is left to the loop that composites it


def wait_for_gap(now, came, interval, hold, need):
    """The encoder shares the GPU with the loop that composites every frame the moment
    it comes. Run flat out, the two get in each other's way and both are slowed. So the
    encoder works in the gaps between frames, a piece at a time. How long (seconds) a
    piece that takes `need` has to wait at time `now`:

        came      when the last frame came (None: none yet)
        interval  the usual time from one frame to the next (None: not known yet)
        hold      so long after a frame the GPU is left to the loop

    It waits until `hold` after a frame, and until after the next frame if it would
    still be running when that one is due. 0 means go. Nothing is waited for when no
    gap is long enough for a piece, or when the next frame is overdue by half an
    interval (the stream has stalled or comes unevenly)."""
    if came is None or hold <= 0.0:
        return 0.0
    if interval is not None and need > interval - hold:
        return 0.0
    since = now - came
    if since < hold:
        return hold - since
    if interval is not None and since < 1.5 * interval and came + interval - now < need:
        return max(came + interval - now, 0.0) + 0.0005
    return 0.0


# ---------------------------------------------------------------- the process, from the side that feeds it


class Sliding:
    """w, h         size of the frames that will be fed
    on_result    called with every result (see the module's text); it runs in the
                 thread that reads the results, so a slow one slows the passes, never
                 the feeding
    clip_frames, step   the window: so many frames, one every `step` frames
    encoder      "real", or "stub" for a fixed random projection (tests of the plumbing)
    each         N: one result for every frame whose number is a multiple of N (True:
                 for every frame), in order, and feed(wait=True) waits for room: for
                 measuring and tests. Otherwise every pass takes the newest frame
    hold_ms      so long after a frame has gone to the process the GPU is left to the
                 loop that composites that frame; the encoder works in the gaps
                 (wait_for_gap). 0: the encoder runs flat out. Not used with `each`
    waiting      how many frames may wait to be sent before the oldest is passed over.
                 Default: a window's worth and a few, so that the frames that come while
                 the process starts are kept (the first window is then full after four
                 seconds of stream, not four seconds after the encoder is loaded).
                 Frames wait only while the process cannot take them
    """

    def __init__(
        self,
        w,
        h,
        on_result,
        clip_frames=CLIP_FRAMES,
        step=STEP,
        encoder="real",
        each=False,
        device=None,
        waiting=None,
        hold_ms=HOLD_MS,
    ):
        self.w, self.h, self.on_result = int(w), int(h), on_result
        self.clip_frames, self.step, self.encoder, self.each, self.device = (
            clip_frames,
            step,
            encoder,
            int(each),
            device,
        )
        self.span, self.hold_ms, self.clip = (clip_frames - 1) * step + 1, float(hold_ms), (clip_frames, step)
        self.room = waiting if waiting is not None else (8 if each else self.span + step)
        self.queue, self.cond = deque(), threading.Condition()
        self.halt, self.ready, self.no_more = threading.Event(), threading.Event(), False
        self.proc, self.error, self.info, self.said = None, None, {}, []
        self.sent, self.passed_over, self.results = 0, 0, 0
        self.threads = []

    def command(self):
        from . import numbers as N  # where the encoder's code and weights are

        cmd = [
            sys.executable,
            "-I",
            SCRIPT,
            N.REPO,
            N.CKPT,
            "--size",
            "%dx%d" % (self.w, self.h),
            "--clip-frames",
            str(self.clip_frames),
            "--step",
            str(self.step),
            "--encoder",
            self.encoder,
        ]
        return (
            cmd
            + (["--each", str(self.each)] if self.each else ["--hold-ms", "%g" % self.hold_ms])
            + (["--device", str(self.device)] if self.device else [])
        )

    def start(self):
        self.proc = subprocess.Popen(
            self.command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        for pipe in (
            self.proc.stdin,
            self.proc.stdout,
        ):  # megabytes go through at a time: fewer hand-overs with a larger pipe
            try:
                fcntl.fcntl(pipe.fileno(), fcntl.F_SETPIPE_SZ, 1 << 20)
            except OSError:
                pass
        for target in (self._write, self._read, self._listen):
            t = threading.Thread(target=target, daemon=True, name="sliding " + target.__name__)
            t.start()
            self.threads.append(t)
        return self

    def feed(self, n, frame, wait=False):
        """Hand over frame number n, uint8 [h, w, 3 or more]. Returns at once: when
        frames come faster than the process takes them, the oldest one waiting is
        passed over (the window then uses its neighbour). wait=True waits for room
        instead. False when the process has ended."""
        with self.cond:
            if wait:
                while len(self.queue) >= self.room and not self.halt.is_set() and self.error is None:
                    self.cond.wait(0.1)
            elif len(self.queue) >= self.room:
                self.queue.popleft()
                self.passed_over += 1
            if self.halt.is_set() or self.error is not None:
                return False
            self.queue.append((int(n), frame))
            self.cond.notify_all()
        return True

    def forget(self):
        """Another clip follows: the process finishes the windows that wait (each) and
        forgets the frames it holds, so that none of them ends up in a later window."""
        with self.cond:
            self.queue.append((-1, None))
            self.cond.notify_all()

    def _fail(self, what):
        if not self.halt.is_set() and not self.no_more and self.error is None:
            time.sleep(0.2)  # what the process said last may still be on its way
            self.error = RuntimeError(
                "the encoder process ended%s%s"
                % (": " + what if what else "", " | " + " | ".join(self.said[-6:]) if self.said else "")
            )
        with self.cond:
            self.cond.notify_all()

    def _write(self):
        try:
            while not self.halt.is_set():
                with self.cond:
                    while not self.queue and not self.halt.is_set() and not self.no_more:
                        self.cond.wait(0.1)
                    if self.halt.is_set() or not self.queue:
                        return
                    n, frame = self.queue.popleft()
                    self.cond.notify_all()
                self.proc.stdin.write(struct.pack("<q", n))
                if frame is not None:
                    self.proc.stdin.write(memoryview(np.ascontiguousarray(frame[..., :3])).cast("B"))
                    self.sent += 1
                self.proc.stdin.flush()
        except (OSError, ValueError) as e:  # the pipe is closed: the process has gone
            self._fail(str(e))

    def _read(self):
        out, why = self.proc.stdout, ""
        try:
            while True:
                line = out.readline()
                if not line:
                    break
                head = json.loads(line)
                if head.get("ready"):
                    self.info = head
                    self.ready.set()
                    continue
                buf = out.read(head["bytes"])
                if len(buf) != head["bytes"]:
                    break
                head["tokens"] = np.frombuffer(buf, np.float16).reshape(head["cells"], head["dim"])
                head["t"] = time.perf_counter()
                self.results += 1
                self.on_result(head)
        except Exception as e:
            why = "%s: %s" % (type(e).__name__, e)
        self._fail(why)

    def _listen(self):
        for line in self.proc.stderr:
            self.said = (self.said + [line.decode(errors="replace").strip()])[-12:]

    def wait_ready(self, timeout=120.0):
        """Wait until the encoder is loaded. Raises if the process ended instead."""
        t0 = time.perf_counter()
        while not self.ready.wait(0.05):
            if self.error is not None:
                raise self.error
            if time.perf_counter() - t0 > timeout:
                raise TimeoutError("the encoder was not loaded within %.0f s" % timeout)
        return self.info

    def close_input(self):
        """No more frames: what was fed is sent, the process works it off and ends, and
        every result of it has been handed over when this returns."""
        with self.cond:
            self.no_more = True
            self.cond.notify_all()
        self.threads[0].join()
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        self.threads[1].join()
        if self.proc.wait() != 0 and self.error is None:
            self.error = RuntimeError("the encoder process failed: %s" % " | ".join(self.said[-4:]))

    def stop(self):
        """End the process and its threads."""
        self.halt.set()
        with self.cond:
            self.cond.notify_all()
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.kill()
            self.proc.wait()
            for t in self.threads:
                t.join(timeout=5.0)
            for pipe in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
                try:
                    pipe.close()
                except OSError:
                    pass


def tokens_of_windows(frames, ends, encoder="real", clip_frames=CLIP_FRAMES, step=STEP, device=None):
    """The encoder's features of the windows that end at the given frames of a clip, as
    the stream gets them: {end: float16 [cells, 768]}. frames: uint8 [n, h, w, 3] or an
    iterable of such frames, numbered from 0. An end before the first full window has
    no result. For measuring; the loop itself takes every result as it comes."""
    want, got = set(int(e) for e in ends), {}

    def keep(r):
        if r["frame"] in want:
            got[r["frame"]] = r["tokens"]

    s = None
    try:
        for n, frame in enumerate(frames):
            if n > max(want):
                break
            if s is None:
                s = Sliding(
                    frame.shape[1],
                    frame.shape[0],
                    keep,
                    clip_frames=clip_frames,
                    step=step,
                    encoder=encoder,
                    each=True,
                    device=device,
                ).start()
                s.wait_ready()
            if not s.feed(n, frame, wait=True):
                raise s.error or RuntimeError("the encoder process ended")
        if s is not None:
            s.close_input()
            if s.error is not None:
                raise s.error
    finally:
        if s is not None:
            s.stop()
    return got
