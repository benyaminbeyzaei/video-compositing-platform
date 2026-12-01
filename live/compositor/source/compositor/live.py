"""Live control: the composite in a window, W A S D move the object on the ground.

    python -m compositor.live --bg t004 --obj t030                 # two stored takes
    python -m compositor.live --bg camera --obj t030               # this machine's camera, an object of the dataset
    python -m compositor.live --bg camera --obj walker_on_green.mp4

The background may be a stored take, or live: "camera", a device, a network address or
a video file. The object may be a stored take or any object video that shows where the
object is without guessing (an alpha channel, a second video as alpha, or a plain
backdrop). With anything but two stored takes the run is handed to the loop for live
input (stream.py). There step 1 reads the ground once, off the stream's first four
seconds, and takes the camera to stand still; step 3 keeps reading the newest frames
(the two newest, or what --clip says), so that its occlusion mask follows what the
stream shows.

    W / S         away from the camera / toward it, along the ground
    A / D         left / right (the arrow keys do the same)
    mouse click   put the object's foot on the clicked spot
    + / -         larger / smaller
    R             back to the start
    Q or Esc      quit

The keys change a position on the ground in metres (X to the camera's right, Y away from
it), at --speed metres per second. Where the object appears and how large follows from
step 1 (path B). The distance moved depends on how long a key was held, not on when
frames happen to be drawn.

Three threads besides the window's own: one decodes ahead, one composites a frame per
tick, the main one handles the window and shows frames as they arrive. At the end the run
prints the frame rate and the delay from a key event to the picture that first shows it.

Unattended runs, for tests and timing: --keys "d:1,w:2" plays a key script, --seconds
ends the run, --window none needs no screen, --record writes what was shown to a video.

The four numbers of step 1 and the occlusion mask of step 3 come from the trained heads,
which read them off the background video (scene.py); there is no other source to choose.
"""

import argparse
import queue
import threading
import time
import warnings

import numpy as np
import torch

from . import ground as G
from . import overlay as O
from .render import parse_keys
from .scene import Scene
from .video import Writer, terminal_kept

MOVE = ("w", "a", "s", "d")


# ---------------------------------------------------------------- keys


class Keys:
    """Which movement keys are down, and for how long they were down since the last look.

    Events come from the window thread with their own times; the compositing thread
    samples. Over a run the hold times handed out add up to exactly the time each key
    was down, whatever the order in which events and samples arrive: a tap shorter than
    a frame still counts for its own length, and an event that is reported after a
    sample that should have seen it is corrected in the next one.
    """

    def __init__(self, now):
        self.lock = threading.Lock()
        self.down_at = {}
        self.banked = dict.fromkeys(MOVE, 0.0)
        self.changes = []
        self.last = now

    def down(self, key, t):
        if key not in MOVE:
            return
        with self.lock:
            if key not in self.down_at:
                self.down_at[key] = t
                self.banked[key] += max(0.0, self.last - t)  # down before the last sample, which missed it
                self.changes.append(t)

    def up(self, key, t):
        with self.lock:
            t0 = self.down_at.pop(key, None)
            if t0 is not None:
                # up before the last sample: that sample counted too much, and this is negative
                self.banked[key] += max(t, t0) - max(t0, self.last)
                self.changes.append(t)

    def release_all(self, t):
        for key in MOVE:
            self.up(key, t)

    def sample(self, now):
        """({key: seconds held since the last sample}, [times of presses and releases in
        that span])."""
        with self.lock:
            held = {}
            for key in MOVE:
                h = self.banked[key]
                self.banked[key] = 0.0
                if key in self.down_at:
                    h += max(0.0, now - max(self.down_at[key], self.last))
                held[key] = h
            changes, self.changes = self.changes, []
            self.last = now
            return held, changes


def script_events(script):
    """Key script -> [(seconds from the start, "down" or "up", key)], in order."""
    events, t, prev = [], 0.0, set()
    for keys, seconds in parse_keys(script):
        now = set(keys)
        events += [(t, "up", k) for k in sorted(prev - now)] + [(t, "down", k) for k in sorted(now - prev)]
        prev, t = now, t + seconds
    return events + [(t, "up", k) for k in sorted(prev)], t


# ---------------------------------------------------------------- decoding ahead


class Prefetch(threading.Thread):
    """Decodes frames 0, 1, 2, ... of the two looping clips into a small queue.

    For each stream a second decoder is kept running at the clip's first frame. When a
    clip starts over, that one takes over at once and a new spare is started, so the
    loop point costs no time (starting a decoder takes a tenth of a second or two).
    """

    def __init__(self, scene, depth=6):
        super().__init__(daemon=True)
        self.scene, self.items, self.halt, self.error = scene, queue.Queue(depth), threading.Event(), None

    def run(self):
        readers = list(self.scene.readers())
        spare = [r.prime() for r in self.scene.readers()]
        last = [-1, -1, -1]
        try:
            n = 0
            while not self.halt.is_set():
                nb, j = self.scene.frame_indices(n)
                for i, index in enumerate((nb, j, j)):
                    if index < last[i]:  # this clip starts over
                        readers[i].close()
                        readers[i], spare[i] = spare[i], self.scene.readers()[i].prime()
                    last[i] = index
                item = (n, j, readers[0].frame(nb), readers[1].frame(j), readers[2].frame(j))
                while not self.halt.is_set():
                    try:
                        self.items.put(item, timeout=0.1)
                        break
                    except queue.Full:
                        continue
                n += 1
        except Exception as e:  # reported by the main loop
            self.error = e
        finally:
            for r in readers + spare:
                r.close()

    def get(self):
        while True:
            if self.error is not None:
                raise self.error
            try:
                return self.items.get(timeout=0.1)
            except queue.Empty:
                if self.halt.is_set():
                    raise RuntimeError("decoding was stopped")


# ---------------------------------------------------------------- windows
# A window gives events and shows frames:
#   poll() -> [("down", key, t), ("up", key, t), ("click", u, v, t), ("command", name, t), ("quit",)]
#   show(frame) with frame uint8 [H, W, 3] in R, G, B order


class NullWindow:
    """No screen: frames are dropped. For unattended runs."""

    name = "none"

    def __init__(self, width, height, title=""):
        self.size = (width, height)

    def poll(self):
        return []

    def show(self, frame):
        pass

    def set_title(self, text):
        pass

    def close(self):
        pass


class TkWindow:
    """Tk canvas with a Pillow image. Needs nothing beyond the standard library and Pillow."""

    name = "tk"
    NAMES = {
        "w": "w",
        "a": "a",
        "s": "s",
        "d": "d",
        "up": "w",
        "left": "a",
        "down": "s",
        "right": "d",
        "r": "r",
        "q": "q",
        "escape": "q",
        "plus": "plus",
        "equal": "plus",
        "kp_add": "plus",
        "minus": "minus",
        "kp_subtract": "minus",
    }
    RELEASE_WAIT = 0.004  # a release is real once no press has followed it for this long

    def __init__(self, width, height, title=""):
        import tkinter as tk
        from PIL import Image, ImageTk

        self._image = Image
        self.size = (width, height)
        self.root = tk.Tk()
        self.root.title(title)
        self.root.resizable(False, False)
        self.canvas = tk.Canvas(self.root, width=width, height=height, highlightthickness=0, bg="black")
        self.canvas.pack()
        self.photo = ImageTk.PhotoImage("RGB", (width, height))
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo)
        self.events, self.is_down, self.pending_up, self.closed = [], set(), {}, False
        self.root.bind("<KeyPress>", self._press)
        self.root.bind("<KeyRelease>", self._release)
        self.root.bind("<FocusOut>", self._blur)
        self.canvas.bind(
            "<Button-1>",
            lambda e: self.events.append(("click", float(e.x) + 0.5, float(e.y) + 0.5, time.perf_counter())),
        )
        self.root.protocol("WM_DELETE_WINDOW", self._quit)
        self.root.update()
        self.root.focus_force()

    def _quit(self):
        self.closed = True

    def _press(self, e):
        name = self.NAMES.get(e.keysym.lower())
        if name is None:
            return
        if name in self.pending_up:  # the keyboard's auto-repeat: the key never went up
            del self.pending_up[name]
            return
        if name in self.is_down:
            return
        self.is_down.add(name)
        t = time.perf_counter()
        if name in MOVE:
            self.events.append(("down", name, t))
        elif name == "q":
            self.closed = True
        else:
            self.events.append(("command", name, t))

    def _release(self, e):
        name = self.NAMES.get(e.keysym.lower())
        if name in self.is_down:
            self.pending_up[name] = time.perf_counter()

    def _blur(self, e):
        t = time.perf_counter()
        for name in list(self.is_down):
            self.pending_up.setdefault(name, t - self.RELEASE_WAIT)

    def poll(self):
        if not self.closed:
            self.root.update()
        now = time.perf_counter()
        for name, t in list(self.pending_up.items()):
            if now - t >= self.RELEASE_WAIT:
                del self.pending_up[name]
                self.is_down.discard(name)
                if name in MOVE:
                    self.events.append(("up", name, t))
        events, self.events = self.events, []
        if self.closed:
            events.append(("quit",))
        return events

    def show(self, frame):
        w, h = self.size
        self.photo.paste(self._image.frombuffer("RGB", (w, h), np.ascontiguousarray(frame), "raw", "RGB", 0, 1))
        self.root.update_idletasks()

    def set_title(self, text):
        self.root.title(text)

    def close(self):
        try:
            self.root.destroy()
        except Exception:
            pass


class GlfwWindow:
    """OpenGL window through GLFW: the frame is a texture on one quad. The window can be
    resized; the picture keeps its shape."""

    name = "glfw"

    def __init__(self, width, height, title=""):
        import glfw
        from OpenGL import GL

        self.glfw, self.GL, self.size = glfw, GL, (width, height)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if not glfw.init():
                raise RuntimeError("GLFW did not start")
            self.win = glfw.create_window(width, height, title, None, None)
        if not self.win:
            glfw.terminate()
            raise RuntimeError("no OpenGL window on this display")
        glfw.make_context_current(self.win)
        glfw.swap_interval(0)
        self.names = {
            glfw.KEY_W: "w",
            glfw.KEY_A: "a",
            glfw.KEY_S: "s",
            glfw.KEY_D: "d",
            glfw.KEY_UP: "w",
            glfw.KEY_LEFT: "a",
            glfw.KEY_DOWN: "s",
            glfw.KEY_RIGHT: "d",
            glfw.KEY_R: "r",
            glfw.KEY_Q: "q",
            glfw.KEY_ESCAPE: "q",
            glfw.KEY_EQUAL: "plus",
            glfw.KEY_KP_ADD: "plus",
            glfw.KEY_MINUS: "minus",
            glfw.KEY_KP_SUBTRACT: "minus",
        }
        self.events, self.closed = [], False
        glfw.set_key_callback(self.win, self._key)
        glfw.set_mouse_button_callback(self.win, self._mouse)
        glfw.set_window_focus_callback(self.win, self._focus)
        self.texture = GL.glGenTextures(1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.texture)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGB8, width, height, 0, GL.GL_RGB, GL.GL_UNSIGNED_BYTE, None)
        GL.glEnable(GL.GL_TEXTURE_2D)
        GL.glClearColor(0.0, 0.0, 0.0, 1.0)

    def _view(self):
        """(x, y, width, height) of the picture inside the framebuffer, shape kept."""
        fw, fh = self.glfw.get_framebuffer_size(self.win)
        w, h = self.size
        k = min(fw / float(w), fh / float(h)) if fw and fh else 1.0
        vw, vh = int(round(w * k)), int(round(h * k))
        return (fw - vw) // 2, (fh - vh) // 2, vw, vh, fw, fh

    def _key(self, win, key, scancode, action, mods):
        name = self.names.get(key)
        if name is None or action == self.glfw.REPEAT:
            return
        t = time.perf_counter()
        if name in MOVE:
            self.events.append(("down" if action == self.glfw.PRESS else "up", name, t))
        elif action == self.glfw.PRESS:
            if name == "q":
                self.closed = True
            else:
                self.events.append(("command", name, t))

    def _mouse(self, win, button, action, mods):
        if button != self.glfw.MOUSE_BUTTON_LEFT or action != self.glfw.PRESS:
            return
        x, y = self.glfw.get_cursor_pos(win)
        ww, wh = self.glfw.get_window_size(win)
        vx, vy, vw, vh, fw, fh = self._view()
        if not (ww and wh and vw and vh):
            return
        px, py = x * fw / float(ww), y * fh / float(wh)  # cursor in framebuffer pixels, from the top left
        u = (px - vx) * self.size[0] / float(vw)
        v = (py - (fh - vy - vh)) * self.size[1] / float(vh)
        if 0 <= u < self.size[0] and 0 <= v < self.size[1]:
            self.events.append(("click", float(u), float(v), time.perf_counter()))

    def _focus(self, win, focused):
        if not focused:
            t = time.perf_counter()
            self.events += [("up", k, t) for k in MOVE]

    def poll(self):
        self.glfw.poll_events()
        if self.glfw.window_should_close(self.win):
            self.closed = True
        events, self.events = self.events, []
        if self.closed:
            events.append(("quit",))
        return events

    def show(self, frame):
        self._draw(frame)
        self.glfw.swap_buffers(self.win)

    def _draw(self, frame):
        """The frame into the back buffer, not yet on screen."""
        GL = self.GL
        w, h = self.size
        GL.glTexSubImage2D(GL.GL_TEXTURE_2D, 0, 0, 0, w, h, GL.GL_RGB, GL.GL_UNSIGNED_BYTE, np.ascontiguousarray(frame))
        vx, vy, vw, vh, fw, fh = self._view()
        GL.glViewport(0, 0, fw, fh)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT)
        GL.glViewport(vx, vy, vw, vh)
        GL.glBegin(GL.GL_QUADS)
        for (tx, ty), (x, y) in (
            ((0.0, 1.0), (-1.0, -1.0)),
            ((1.0, 1.0), (1.0, -1.0)),
            ((1.0, 0.0), (1.0, 1.0)),
            ((0.0, 0.0), (-1.0, 1.0)),
        ):
            GL.glTexCoord2f(tx, ty)
            GL.glVertex2f(x, y)
        GL.glEnd()

    def set_title(self, text):
        self.glfw.set_window_title(self.win, text)

    def close(self):
        try:
            self.glfw.destroy_window(self.win)
            self.glfw.terminate()
        except Exception:
            pass


def open_window(kind, width, height, title, log=print):
    """kind: "glfw", "tk", "none", or "auto" (OpenGL if it opens, otherwise Tk)."""
    if kind == "none":
        return NullWindow(width, height, title)
    if kind == "tk":
        return TkWindow(width, height, title)
    if kind == "glfw":
        return GlfwWindow(width, height, title)
    if kind != "auto":
        raise ValueError("window must be auto, glfw, tk or none")
    try:
        return GlfwWindow(width, height, title)
    except Exception as e:
        log("no OpenGL window (%s); using Tk" % e)
        return TkWindow(width, height, title)


# ---------------------------------------------------------------- the run


class Live:
    """One live run of a scene in a window.

    fps      output frames per second (default: the background's). Above the background's
             rate the object still moves at every output frame; the clips advance at
             their own rate.
    keys     optional key script instead of a person (render.parse_keys)
    seconds  end the run after this long (default: when the key script ends, or never)
    record   optional video file of what was shown
    """

    def __init__(self, scene, window, fps=None, speed=1.5, keys=None, seconds=None, record=None, log=print):
        self.scene, self.window, self.speed, self.log = scene, window, float(speed), log
        self.fps = float(fps or scene.bg.fps)
        self.script, script_s = script_events(keys) if keys else ([], 0.0)
        self.seconds = seconds if seconds is not None else (script_s + 0.2 if keys else None)
        self.record = record
        self.halt = threading.Event()
        self.frames = queue.Queue(2)
        self.commands = queue.Queue()
        self.started = threading.Event()
        self.error = None
        self.t0 = None
        self.keys = Keys(time.perf_counter())

    # ---- compositing thread
    def _command(self, state, command):
        scene = self.scene
        if command[0] == "place":
            X, Y = scene.camera.to_ground(command[1], command[2])
            if np.isfinite(X) and np.isfinite(Y):
                state.X, state.Y = scene.clamp(float(X), float(Y))
        elif command[0] == "r":
            state.X, state.Y = scene.path_b.start
        elif command[0] in ("plus", "minus"):
            scene.set_start(scene.start, scene.size * (1.05 if command[0] == "plus" else 1.0 / 1.05))
            state.X, state.Y = scene.clamp(state.X, state.Y)

    def _work(self):
        scene = self.scene
        try:
            with torch.inference_mode():
                prefetch = self.prefetch
                state = G.GroundState(*scene.path_b.start)
                item = prefetch.get()
                back, rgb_t, mask_t = scene.to_device(*item[2:])
                canvas = scene.canvas(rgb_t, mask_t, item[1])
                if scene.occluder is not None:
                    scene.occluder.keep_shares = False  # nothing reads them in the live loop
                O.composite(back, canvas, scene.matrix(state.X, state.Y), occlusion=scene.hidden_by(back))[
                    0
                ].cpu()  # warm up before the clock starts
                self.t0 = time.perf_counter() + 0.05
                self.keys.sample(self.t0)
                self.started.set()
                k, shown = 0, 0
                while not self.halt.is_set():
                    deadline = self.t0 + k / self.fps
                    wait = deadline - time.perf_counter()
                    if wait > 0:
                        time.sleep(wait)
                    t_start = time.perf_counter()
                    n = int(k * scene.bg.fps / self.fps + 1e-9)
                    fresh = False
                    while shown < n:
                        item = prefetch.get()
                        shown, fresh = item[0], True
                    if fresh:
                        back, rgb_t, mask_t = scene.to_device(*item[2:])
                        canvas = scene.canvas(rgb_t, mask_t, item[1])
                    while True:
                        try:
                            self._command(state, self.commands.get_nowait())
                        except queue.Empty:
                            break
                    t_sample = time.perf_counter()
                    held, changes = self.keys.sample(t_sample)
                    state.advance(held["d"] - held["a"], held["w"] - held["s"], self.speed, y_range=scene.y_range)
                    C = scene.matrix(state.X, state.Y)
                    frame, info = O.composite(back, canvas, C, occlusion=scene.hidden_by(back, canvas, C))
                    frame_np = frame.cpu().numpy()
                    out = dict(
                        k=k,
                        frame=frame_np,
                        changes=changes,
                        deadline=deadline,
                        t_start=t_start,
                        t_sample=t_sample,
                        t_done=time.perf_counter(),
                        state=(state.X, state.Y),
                        place=(float(C[0, 2]), float(C[1, 2]), float(C[0, 0])),
                        magnified=bool(info["magnified"]),
                    )
                    while not self.halt.is_set():
                        try:
                            self.frames.put(out, timeout=0.1)
                            break
                        except queue.Full:
                            continue
                    k += 1
        except Exception as e:
            if not self.halt.is_set():  # stopping the decoder ends the loop this way; not an error
                self.error = e
            self.started.set()

    # ---- recording thread
    def _write(self, writer, items):
        try:
            while True:
                frame = items.get()
                if frame is None:
                    break
                writer.write(frame)
        finally:
            writer.close()

    # ---- window thread (the caller's)
    def run(self):
        scene, window = self.scene, self.window
        self.prefetch = Prefetch(scene)
        self.prefetch.start()
        worker = threading.Thread(target=self._work, daemon=True)
        worker.start()
        rec_items, rec_thread, rec_dropped = None, None, 0
        if self.record:
            rec_items = queue.Queue(120)
            rec_thread = threading.Thread(
                target=self._write, args=(Writer(self.record, scene.W, scene.H, self.fps), rec_items), daemon=True
            )
            rec_thread.start()
        delays, lateness, work_ms, show_ms, track, presents = [], [], [], [], [], []
        script, quit_asked, last_title, magnified = list(self.script), False, 0.0, 0
        try:
            while not self.started.wait(0.01):
                if any(ev[0] == "quit" for ev in window.poll()):
                    quit_asked = True
                    break
            while not quit_asked:
                if self.error is not None:
                    raise self.error
                if self.prefetch.error is not None:
                    raise self.prefetch.error
                now = time.perf_counter()
                busy = False
                for ev in window.poll():
                    if ev[0] == "quit":
                        quit_asked = True
                    elif ev[0] == "down":
                        self.keys.down(ev[1], ev[2])
                    elif ev[0] == "up":
                        self.keys.up(ev[1], ev[2])
                    elif ev[0] == "click":
                        self.commands.put(("place", ev[1], ev[2]))
                    elif ev[0] == "command":
                        self.commands.put((ev[1],))
                while script and self.t0 + script[0][0] <= now:  # a scripted key event falls due
                    at, what, key = script.pop(0)
                    (self.keys.down if what == "down" else self.keys.up)(key, self.t0 + at)
                try:
                    out = self.frames.get_nowait()
                except queue.Empty:
                    out = None
                if out is not None:
                    busy = True
                    t_show = time.perf_counter()
                    window.show(out["frame"])
                    t_shown = time.perf_counter()
                    delays += [(t_shown - c) * 1000.0 for c in out["changes"]]
                    lateness.append((t_shown - out["deadline"]) * 1000.0)
                    work_ms.append((out["t_done"] - out["t_start"]) * 1000.0)
                    show_ms.append((t_shown - t_show) * 1000.0)
                    presents.append(t_shown)
                    track.append(out["place"] + out["state"])
                    magnified += out["magnified"]
                    if rec_items is not None:
                        try:
                            rec_items.put_nowait(out["frame"])
                        except queue.Full:
                            rec_dropped += 1
                    if t_shown - last_title > 0.5 and len(presents) > 5:
                        last_title = t_shown
                        span = presents[-1] - presents[max(0, len(presents) - 31)]
                        rate = min(30, len(presents) - 1) / span if span > 0 else 0.0
                        delay = (" | key to picture %.0f ms" % float(np.mean(delays[-20:]))) if delays else ""
                        window.set_title(
                            "compositor live | %.1f frames per second%s | %+.2f m right, %.2f m away | W A S D move, R reset, Q quit"
                            % (rate, delay, out["state"][0], out["state"][1])
                        )
                    if self.seconds is not None and (out["k"] + 1) / self.fps >= self.seconds:
                        break
                if not busy:
                    time.sleep(0.001)
        except KeyboardInterrupt:
            pass
        finally:
            self.halt.set()
            self.prefetch.halt.set()
            worker.join(timeout=5.0)
            self.prefetch.join(timeout=5.0)
            if rec_items is not None:
                rec_items.put(None)
                rec_thread.join(timeout=30.0)
            window.close()
        if self.error is not None:
            raise self.error
        gaps = np.diff(presents) * 1000.0 if len(presents) > 1 else np.zeros(0)
        seconds = (presents[-1] - presents[0]) if len(presents) > 1 else 0.0

        def stat(values):
            a = np.asarray(values, dtype=np.float64)
            return (
                dict(n=int(a.size), mean=float(a.mean()), p95=float(np.percentile(a, 95)), max=float(a.max()))
                if a.size
                else dict(n=0)
            )

        return dict(
            window=window.name,
            frames=len(presents),
            seconds=float(seconds),
            target_fps=self.fps,
            fps=float((len(presents) - 1) / seconds) if seconds > 0 else 0.0,
            late_frames=int(sum(1 for x in lateness if x > 1000.0 / self.fps)),
            key_to_picture_ms=stat(delays),
            after_tick_ms=stat(lateness),
            compose_ms=stat(work_ms),
            show_ms=stat(show_ms),
            gap_ms=stat(gaps),
            track=track,
            magnified_frames=int(magnified),
            record_dropped=int(rec_dropped),
            start=scene.start,
            start_scale=scene.size,
            **scene.clip_info,
        )


def report(s):
    """The summary of a run as text lines."""
    lines = [
        "%d frames in %.1f s on a %s window: %.1f frames per second (asked for %.0f); %d shown more than a frame late"
        % (s["frames"], s["seconds"], s["window"], s["fps"], s["target_fps"], s["late_frames"])
    ]
    if s["compose_ms"]["n"]:
        lines.append(
            "per frame: compositing %.1f ms on average (%.1f at the 95th percentile), showing %.1f ms (%.1f); "
            "picture on screen %.1f ms after its tick (%.1f)"
            % (
                s["compose_ms"]["mean"],
                s["compose_ms"]["p95"],
                s["show_ms"]["mean"],
                s["show_ms"]["p95"],
                s["after_tick_ms"]["mean"],
                s["after_tick_ms"]["p95"],
            )
        )
    d = s["key_to_picture_ms"]
    if d["n"]:
        lines.append(
            "from a key going down or up to the picture that shows it: %.0f ms on average, %.0f ms at the 95th percentile, "
            "%.0f ms at worst (%d key events)" % (d["mean"], d["p95"], d["max"], d["n"])
        )
    else:
        lines.append("no key events in this run")
    if s["magnified_frames"]:
        lines.append(
            "the object was shown above its native size in %d frames; detail cannot be added" % s["magnified_frames"]
        )
    return lines


def stored_take(name):
    """Is this the name of a stored take, rather than a camera, an address or a video file?"""
    import os
    from .takes import find_take

    if name.startswith("take:") or os.path.isfile(name):
        return False
    try:
        return os.path.isfile(os.path.join(find_take(name), "meta.json"))
    except FileNotFoundError:
        return False


def main(argv=None):
    ap = argparse.ArgumentParser(description="Live control: W A S D move the object on the ground.")
    ap.add_argument(
        "--bg",
        required=True,
        help="the background: a stored take, or live input: camera (this machine's first camera; "
        "camera:1 the second), a device, a network address or a video file",
    )
    ap.add_argument(
        "--obj",
        required=True,
        help="the object: a stored take, or an object video with an alpha channel, with --obj-alpha, "
        "or of the object on a plain backdrop",
    )
    ap.add_argument("--obj-alpha", default=None, help="live input: a video whose grey value is the object's alpha")
    ap.add_argument("--clip", default=None, help="live input: use a legacy FRAMESxSTEP encoder instead of shared 8+8+1")
    ap.add_argument(
        "--obj-key",
        default=None,
        help="live input: colour of the plain backdrop the object stands on, RRGGBB (default: found "
        "from the border of the object video's first frame)",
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
    ap.add_argument("--speed", type=float, default=1.5, help="metres per second on the ground")
    ap.add_argument("--fps", type=float, default=None, help="output frames per second (default: the background's)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--hard", action="store_true", help="binary alpha, no edge cleaning")
    ap.add_argument(
        "--rescale",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="take the object's own size change out of its clip (default: on)",
    )
    ap.add_argument(
        "--window",
        default="auto",
        choices=("auto", "glfw", "tk", "none"),
        help="auto: an OpenGL window if one opens, otherwise Tk; none: no screen",
    )
    ap.add_argument("--keys", default=None, help='key script for an unattended run, for example "d:1,w:2,idle:1"')
    ap.add_argument("--seconds", type=float, default=None, help="end the run after this long")
    ap.add_argument("--camera-track", help="frame-aligned poses and intrinsics for a moving background file")
    ap.add_argument("--record", default=None, help="write what was shown to this video file")
    a = ap.parse_args(argv)
    if a.window == "none" and a.keys is None and a.seconds is None:
        ap.error("--window none needs --keys or --seconds, or the run would never end")
    start = tuple(float(x) for x in a.start.split(",")) if a.start else None
    if a.camera_track or not (stored_take(a.bg) and stored_take(a.obj)):
        # live input, or an object video that is not a stored take: the loop for streams
        from . import stream

        if a.record:
            ap.error("--record is for two stored takes; a run on live input is not recorded")
        named = lambda x, cam: "take:%s/%s" % (x, cam) if stored_take(x) else x  # noqa: E731
        try:
            stream.run(
                named(a.bg, a.cam),
                named(a.obj, a.obj_cam or a.cam),
                obj_alpha=a.obj_alpha,
                obj_key=stream.colour(a.obj_key) if a.obj_key else None,
                start=start,
                size=a.size,
                speed=a.speed,
                window=a.window,
                keys=a.keys,
                seconds=a.seconds,
                device=a.device,
                rescale=a.rescale,
                clip=stream.clip_of(a.clip) if a.clip else None,
                camera_track=a.camera_track,
            )
        except ValueError as e:
            ap.error(str(e))
        return
    scene = Scene(
        a.bg,
        a.obj,
        cam=a.cam,
        obj_cam=a.obj_cam,
        start=start,
        size=a.size,
        rescale=a.rescale,
        soft=not a.hard,
        device=a.device,
    )
    print(
        "the head read the four numbers of step 1 off the background: vanishing line row %.0f, focal length %.0f px, camera %.2f m "
        "from the ground; step 3 hides what the background covers" % (scene.camera.v0, scene.camera.f, scene.camera.h)
    )
    window = open_window(a.window, scene.W, scene.H, "compositor live")
    print(
        "W / S: away from the camera / toward it | A / D: left / right | click: put the foot there | + / -: size | R: start | Q: quit"
    )
    summary = Live(scene, window, fps=a.fps, speed=a.speed, keys=a.keys, seconds=a.seconds, record=a.record).run()
    for line in report(summary):
        print(line)


if __name__ == "__main__":
    with terminal_kept():
        main()
