"""Encoder features of a live background over a sliding window, for as long as it runs.

Frames come in on standard input as they arrive. The newest clip of them (16 frames at
every 8th frame: the last four seconds at 30 a second) goes through the frozen
V-JEPA 2.1 ViT-B encoder as video, again and again: every pass starts from the newest
frame there is, and its result goes out on standard output at once. A result is what
vj_tokens.py makes of a file: the features averaged over time, one per 16 px block,
24 x 42 of them, float16. The encoder is loaded once and stays loaded. Runs in its own
interpreter with -I because it imports the downloaded encoder code:

    python -I vj_stream.py REPO CKPT --size 1280x720 [--clip-frames 16] [--step 8] [--hold-ms 10] [--each N]

in     per frame: its number (8 bytes, little endian), then W * H * 3 bytes R, G, B.
       A negative number, with no picture after it, makes the process forget the frames
       it holds once the windows that wait are done (another clip follows)
out    one line of JSON when the encoder is loaded ("ready"), then per result one line
       of JSON ("frame": the newest frame of the window, "frames": all of them, "bytes")
       followed by that many bytes, float16 [cells, 768]

A frame is brought to the stored picture size of the training clips (480 x 840) as it
arrives, by averaging over the area of each new pixel as ffmpeg's scale does there
(flags=area). That is done on the CPU, so that taking frames in never waits for the
GPU, which the passes keep busy; a pass only has to pick its 16 frames.

The GPU is shared with the loop that composites every frame the moment it comes. The
encoder therefore works in the gaps between frames: before the pass and before each of
its blocks it waits while a frame has just come (--hold-ms) or the next one is due
before the block would be done (sliding.wait_for_gap). --hold-ms 0 runs it flat out.

--each N gives one result for every frame whose number is a multiple of N, from the
first full window on, in order, and makes the sender wait: for measuring and for tests.
--encoder stub replaces the encoder by a fixed random projection (no checkpoint, runs
on the CPU): for testing the plumbing.
"""

import argparse
import json
import os
import struct
import sys
import threading
import time
from collections import deque

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.append(ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import vj_views as V  # noqa: E402
from compositor import camhead as CH  # noqa: E402
from compositor import sliding as SL  # noqa: E402


def read_into(stream, buf):
    """Fill buf from the stream; False at its end."""
    view, got = memoryview(buf), 0
    while got < len(buf):
        k = stream.readinto(view[got:])
        if not k:
            return False
        got += k
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("repo")
    ap.add_argument("ckpt")
    ap.add_argument("--size", required=True, help="WxH of the frames on standard input")
    ap.add_argument("--clip-frames", type=int, default=16)
    ap.add_argument("--step", type=int, default=V.STEP)
    ap.add_argument(
        "--each",
        type=int,
        default=0,
        help="one result per frame whose number is a multiple of this, in order; the sender waits",
    )
    ap.add_argument(
        "--hold-ms",
        type=float,
        default=SL.HOLD_MS,
        help="so long after a frame has come the GPU is left to the loop that "
        "composites it (0: the encoder runs flat out)",
    )
    ap.add_argument("--encoder", default="real", choices=("real", "stub"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    w, h = (int(x) for x in a.size.lower().split("x"))
    if abs(w / float(h) - 16.0 / 9.0) > 0.02:
        raise SystemExit("the heads were trained on 16:9 pictures; these frames are %d x %d" % (w, h))
    out, t0 = sys.stdout.buffer, time.time()
    sys.stdout = sys.stderr  # nothing but results may go out on standard output
    grid = CH.sampling_grid(np.eye(3), (V.BASE[1], V.BASE[0]), (float(w), float(h)), V.INPUT)[None]
    small = (h, w) != V.BASE
    by_rows, by_cols = (
        [torch.from_numpy(t[0]), torch.from_numpy(t[1]).float()]
        for t in (SL.area_taps(V.BASE[0], h), SL.area_taps(V.BASE[1], w))
    )
    span = (a.clip_frames - 1) * a.step + 1
    ring = deque(maxlen=span + 4 * a.step)  # (frame number, uint8 [BASE rows, BASE cols, 3])
    ahead = ring.maxlen - span  # --each: so far the frames may run ahead of a window that waits
    todo, state, cond = deque(), dict(closed=False), threading.Condition()
    hold = 0.0 if a.each else a.hold_ms / 1000.0
    gaps = dict(came=None, interval=None, between=deque(maxlen=15), need=0.005, since=None, waited=0.0)
    on_gpu = a.device.startswith("cuda")

    def pause(*_):
        """Before a piece of the encoder's work: wait for a gap between frames."""
        if hold <= 0.0:
            return
        if on_gpu:
            torch.cuda.synchronize()  # the piece before this one is done
        now = time.perf_counter()
        if gaps["since"] is not None:
            gaps["need"] = 0.7 * gaps["need"] + 0.3 * (now - gaps["since"])  # what a piece takes
        while True:
            wait = SL.wait_for_gap(time.perf_counter(), gaps["came"], gaps["interval"], hold, gaps["need"])
            if wait <= 0.0:
                break
            time.sleep(min(wait, 0.002))
        gaps["since"] = time.perf_counter()
        gaps["waited"] += gaps["since"] - now

    def say(head, payload=b""):
        out.write((json.dumps(head) + "\n").encode())
        out.write(payload)
        out.flush()

    def reader():
        try:
            stdin, number = sys.stdin.buffer, bytearray(8)
            while read_into(stdin, number):
                now = time.perf_counter()  # the loop has this frame too, and composites it now
                if gaps["came"] is not None:
                    gaps["between"].append(now - gaps["came"])
                    if len(gaps["between"]) >= 5:
                        gaps["interval"] = float(np.median(gaps["between"]))
                gaps["came"] = now
                if (
                    struct.unpack("<q", bytes(number))[0] < 0
                ):  # another clip follows: nothing of this one may end up in its windows
                    with cond:
                        while todo:
                            cond.wait()
                        ring.clear()
                    continue
                buf = bytearray(w * h * 3)
                if not read_into(stdin, buf):
                    break
                frame = torch.frombuffer(buf, dtype=torch.uint8).reshape(h, w, 3)
                if small:
                    with torch.no_grad():
                        frame = SL.resize_by_area(frame, by_rows, by_cols).round_().clamp_(0.0, 255.0).to(torch.uint8)
                else:
                    frame = frame.clone()
                n = struct.unpack("<q", bytes(number))[0]
                with cond:
                    while (
                        todo and n - todo[0] > ahead
                    ):  # taking this frame in would push out one that a waiting window needs
                        cond.wait()
                    ring.append((n, frame))
                    if a.each and n % a.each == 0:
                        todo.append(n)
                    cond.notify_all()
        except Exception as e:  # a reader that died silently would leave the passes waiting for ever
            sys.stderr.write("vj_stream: %s: %s\n" % (type(e).__name__, e))
            sys.stderr.flush()
            os._exit(1)
        with cond:
            state["closed"] = True
            cond.notify_all()

    threading.Thread(
        target=reader, daemon=True
    ).start()  # frames are taken in while the encoder loads: the stream does not wait
    enc = V.load_encoder(a.encoder, a.repo, a.ckpt, a.device)
    with torch.no_grad():  # the first pass is slow: made here, not on the stream
        V.encode(
            enc, torch.zeros(1, a.clip_frames, V.BASE[0], V.BASE[1], 3, dtype=torch.uint8), grid, a.device, pool=False
        )
    for m in ([enc.patch_embed] if hasattr(enc, "patch_embed") else []) + list(getattr(enc, "blocks", [])):
        m.register_forward_pre_hook(pause)  # the pass can wait before each of its blocks
    say(
        dict(
            ready=True,
            span=span,
            clip_frames=a.clip_frames,
            step=a.step,
            cells=(V.INPUT[0] // 16) * (V.INPUT[1] // 16),
            dim=768,
            encoder=a.encoder,
            device=a.device,
            load_s=round(time.time() - t0, 2),
        )
    )
    done = None
    try:
        while True:
            with cond:
                pick = None
                while pick is None:
                    held = [n for n, _ in ring]
                    if a.each:
                        while todo and pick is None:  # ends before the first full window are passed over
                            pick = SL.window_frames(held, todo.popleft(), a.clip_frames, a.step)
                            cond.notify_all()
                    elif held and held[-1] != done:
                        pick = SL.window_frames(held, held[-1], a.clip_frames, a.step)
                    if pick is None:
                        if state["closed"]:
                            return
                        cond.wait()
                by_number = dict(ring)
                frames = [by_number[n] for n in pick]
            gaps["since"], gaps["waited"] = None, 0.0
            pause()
            if not a.each and hold > 0.0:  # the wait for a gap is over: the pass takes the newest frame there is now
                with cond:
                    held = [n for n, _ in ring]
                    pick = SL.window_frames(held, held[-1], a.clip_frames, a.step) or pick
                    by_number = dict(ring)
                    frames = [by_number[n] for n in pick]
            t1 = time.perf_counter()
            tokens = (
                V.encode(enc, torch.stack(frames)[None], grid, a.device, pool=False)[0].cpu().numpy().astype(np.float16)
            )
            done = pick[-1]
            say(
                dict(
                    frame=done,
                    frames=pick,
                    pass_ms=round((time.perf_counter() - t1) * 1000.0, 2),
                    waited_ms=round(gaps["waited"] * 1000.0, 2),
                    cells=int(tokens.shape[0]),
                    dim=int(tokens.shape[1]),
                    bytes=int(tokens.nbytes),
                ),
                tokens.tobytes(),
            )
    except BrokenPipeError:  # the reader of the results has gone
        return


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:  # said in full, and the process ends at once: the thread that reads
        import traceback  # the frames would otherwise hold up the interpreter's own ending

        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    sys.stderr.flush()
    os._exit(0)
