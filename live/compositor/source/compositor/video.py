"""Frame readers and writers over ffmpeg pipes.

ffmpeg reads the keyboard when its standard input is a terminal: it switches the terminal
to raw mode (no echo, no line input) and switches it back only when it ends by itself.
The readers here are stopped with a kill, so they must never get the terminal: every
ffmpeg that is not fed through a pipe is started with -nostdin and with no input at all.
"""

import contextlib
import os
import subprocess
import sys

import numpy as np


@contextlib.contextmanager
def terminal_kept():
    """Leave the terminal as it was found. The command-line programs run inside this, so
    that whatever a child process does to the terminal is undone when they end."""
    saved = fd = None
    try:
        import termios

        fd = sys.stdin.fileno()
        if os.isatty(fd):
            saved = termios.tcgetattr(fd)
    except Exception:
        saved = None
    try:
        yield
    finally:
        if saved is not None:
            try:
                termios.tcsetattr(fd, termios.TCSADRAIN, saved)
            except Exception:
                pass


class Reader:
    """Sequential frame reader over an ffmpeg pipe; frame(k) may only move forward, and
    wraps to the start when asked for an earlier frame (looping)."""

    def __init__(self, path, w, h, pix_fmt="rgb24"):
        self.path, self.w, self.h, self.pix_fmt = path, w, h, pix_fmt
        self.size = w * h * (1 if pix_fmt == "gray" else 3)
        self.proc, self.pos, self.last = None, -1, None

    def _open(self):
        self.close()
        self.proc = subprocess.Popen(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-i",
                self.path,
                "-f",
                "rawvideo",
                "-pix_fmt",
                self.pix_fmt,
                "-",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
        )
        self.pos = -1

    def prime(self):
        """Start decoding now, so that the first frame is ready when it is asked for."""
        self._open()
        return self

    def frame(self, k):
        if self.proc is None or k < self.pos:
            self._open()
        while self.pos < k:
            buf = self.proc.stdout.read(self.size)
            if len(buf) != self.size:
                raise EOFError("%s ends before frame %d" % (self.path, k))
            self.pos += 1
            self.last = buf
        a = np.frombuffer(self.last, np.uint8)
        return a.reshape(self.h, self.w) if self.pix_fmt == "gray" else a.reshape(self.h, self.w, 3)

    def close(self):
        if self.proc is not None:
            self.proc.stdout.close()
            self.proc.kill()
            self.proc.wait()
            self.proc = None


class Writer:
    """H.264 writer for inspection copies (yuv420p, BT.709, limited range, as signalled)."""

    def __init__(self, path, w, h, fps, crf=14):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.proc = subprocess.Popen(
            [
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
                "-vf",
                "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                str(crf),
                "-color_range",
                "tv",
                "-colorspace",
                "bt709",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
                "-movflags",
                "+faststart",
                path,
            ],
            stdin=subprocess.PIPE,
        )

    def write(self, frame_u8):
        self.proc.stdin.write(np.ascontiguousarray(frame_u8).tobytes())

    def close(self):
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise RuntimeError("the encoder failed")


def write_png(path, frame_u8):
    """One uint8 [H, W, 3] frame (R, G, B) as a PNG file."""
    frame_u8 = np.ascontiguousarray(frame_u8)
    h, w = frame_u8.shape[:2]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    subprocess.run(
        [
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
            "-i",
            "-",
            "-frames:v",
            "1",
            path,
        ],
        input=frame_u8.tobytes(),
        check=True,
    )
