"""One background clip, one object clip, and everything that is fixed for a run with them.

Shared by the scripted renderer (render.py) and the live control (live.py). The four
numbers of step 1 come from the trained head on V-JEPA features of the background video
(numbers.py), and the occlusion mask of step 3 from the trained occlusion head
(occlusion.py). Both heads take the background video. With recorded camera poses,
step 1 uses the learned ground plane as a fixed reference and reprojects placement
through the frame's camera. Comparisons and tests can also pass a ground camera or
switch occlusion off.
"""

import time

import numpy as np
import torch

from . import clip as CL
from . import ground as G
from . import overlay as O
from .takes import Take
from .video import Reader


def true_size(cam_bg, start, cam_obj, foot_obj):
    """Start size s_ref that shows the object at its real size: pixels per metre at the
    start spot of the background over pixels per metre at the object's own foot in its
    own video. Uses the labels of both takes; at the challenge the user sets the size."""
    per_m_bg = float(cam_bg.line_distance(*start)) * np.cos(cam_bg.tilt) / cam_bg.h
    per_m_obj = float(cam_obj.line_distance(*foot_obj)) * np.cos(cam_obj.tilt) / cam_obj.h
    return per_m_bg / per_m_obj


def clip_size_factors(take, cam, rescale=True):
    """Per frame of the take's object clip: the factor that takes the object's own size
    change out (one pass over its mask video). With rescale=False: all ones.
    Returns (factors, info); info says how much the clip's own size changes and which
    smoother the clip got (clip.analyse)."""
    if not rescale:
        return np.ones(take.n), dict(rescale=False, clip_size_change=1.0, mode=None, stray_px=None)
    r = Reader(take.path("fg", cam, "mask_full"), take.W, take.H, "gray")
    try:
        heights, clear = CL.measure(r.frame(n) > 127 for n in range(take.n))
    finally:
        r.close()
    a = CL.analyse(heights, clear, take.fps)
    if not np.isfinite(a["smooth"]).any():
        return np.ones(take.n), dict(rescale=True, clip_size_change=1.0, mode=a["mode"], stray_px=a["stray_px"])
    k = a["smooth"][0] / a["smooth"]
    return k, dict(rescale=True, clip_size_change=float(k.max() / k.min()), mode=a["mode"], stray_px=a["stray_px"])


class Scene:
    """The set-up of a run.

    bg, obj      takes: the background clip of one, the object clip of the other
    start        (u, v) start pixel of the foot; default: where the background take's own
                 object stood in its first frame
    size         start size in output pixels per object pixel; default: the object's real
                 size at the start spot, from the labels of both takes
    min_scale, max_scale  bound the size relative to the start size: the object cannot be
                 moved beyond the ground range where it would leave those bounds
    rescale      take the object's own size change out of its clip (clip.py)
    soft         soft alpha and edge cleaning; False keeps the stored pixels and mask
    numbers      where the four numbers of step 1 come from: "head" (the default: the
                 trained head, from the background video alone), or a GroundCamera for
                 the background's own picture size, handed in by a comparison tool or a
                 test (a take's label camera, the numbers of a held-out head)
    occlusion    step 3: "head" (the default) uses the trained head (occlusion.py), which
                 reads off the background video which of the object's pixels the
                 background hides; a path names a head file; an occlusion.Occluder is
                 used as it is; "off" leaves step 3 out (the object is always in
                 front), for comparisons and tests

    The default start spot and the default start size still come from the labels of the
    two takes; give start and size to run on the two videos alone.
    """

    def __init__(
        self,
        bg,
        obj,
        cam="cam1",
        obj_cam=None,
        start=None,
        size=None,
        min_scale=0.05,
        max_scale=4.0,
        rescale=True,
        soft=True,
        device="cpu",
        numbers="head",
        occlusion="head",
        recorded_poses=False,
    ):
        self.bg, self.obj = Take(bg), Take(obj)
        self.cam, self.obj_cam = cam, obj_cam or cam
        self.device, self.soft = device, soft
        self.H, self.W, k = O.output_size(self.bg.H, self.bg.W)
        if isinstance(numbers, G.GroundCamera):
            base, self.numbers = numbers, "given"
        elif isinstance(numbers, str) and numbers == "head":
            from . import numbers as numbers_module

            base, self.numbers = numbers_module.head_numbers(self.bg.path("bg", cam, "rgb")), "head"
        else:
            raise ValueError(
                "numbers must be 'head' (the default) or a GroundCamera handed in by a comparison or a test"
            )
        self.camera = base.scaled(k)
        self.camera_track = None
        if recorded_poses:
            poses = self.bg.runs["bg"]["record"]["cameras"][cam]
            if len(poses) != self.bg.n:
                raise ValueError("The background must have one recorded camera pose per frame")
            self.camera_track = G.CameraTrack.from_carla(poses, self.bg.intrinsics(cam)).resized(self.W, self.H)
        self.occluder = None
        if occlusion is None:
            raise ValueError("occlusion must be 'head' (the default), 'off', a head file or an Occluder")
        if not (isinstance(occlusion, str) and occlusion == "off"):
            from . import occlusion as occlusion_module

            if isinstance(occlusion, occlusion_module.Occluder):
                self.occluder = occlusion
            else:
                self.occluder = occlusion_module.Occluder(
                    self.bg.path("bg", cam, "rgb"), head=None if occlusion == "head" else occlusion, device=device
                )
        first = O.foot_anchor(torch.from_numpy(self.obj.mask("fg", self.obj_cam, "mask_full", [0])[0].copy()))
        if first is None:
            raise ValueError("the object is not visible in the first frame of %s %s" % (self.obj.id, self.obj_cam))
        if start is None:
            own = O.foot_anchor(torch.from_numpy(self.bg.mask("fg", cam, "mask_full", [0])[0].copy()))
            if own is None:
                raise ValueError("no default start in %s %s; pass start=(u, v)" % (self.bg.id, cam))
            start = (own[0] * k, own[1] * k)
        self.start = (float(start[0]), float(start[1]))
        self.obj_camera = self.obj.camera(self.obj_cam, "level")
        self.obj_foot = first[:2]
        self.min_scale, self.max_scale = min_scale, max_scale
        self.set_start(self.start, size)
        t0 = time.perf_counter()
        self.factors, self.clip_info = clip_size_factors(self.obj, self.obj_cam, rescale)
        self.clip_pass_s = time.perf_counter() - t0
        self.clean = (1 if self.obj.lossless else 2) if soft else 0

    def set_start(self, start, size=None):
        """(Re)place the start: path B for a start pixel and a start size (None = the
        object's real size there). Returns the start ground position."""
        if size is None:
            size = true_size(self.camera, start, self.obj_camera, self.obj_foot)
        self.start, self.size = (float(start[0]), float(start[1])), float(size)
        self.path_b = (
            G.PathB(self.camera, *self.start, self.size)
            if self.camera_track is None
            else G.WorldPathB(self.camera, self.camera_track, 0, self.start, self.size)
        )
        self.y_range = self.path_b.y_range(min_scale=self.min_scale * self.size, max_scale=self.max_scale * self.size)
        return self.path_b.start

    def hidden_by(self, back, canvas=None, C=None):
        """Step 3 for the background frame `back` (uint8 [H, W, 3] at the output size):
        what overlay.composite takes as its occlusion input, or None when step 3 is off.
        With the canvas and the matrix of step 1 the placed object's box and foot are
        worked out here, so the head need not read them off the alpha."""
        if self.occluder is None:
            return None
        box, foot = self.placed(canvas, C)
        return lambda alpha, region: self.occluder(back, alpha, region, box, foot)

    @staticmethod
    def placed(canvas, C):
        """Projected object box and foot in output pixels for the occlusion head."""
        if canvas is None or C is None:
            return None, None
        ax, ay = canvas.anchor_in_frame
        x0, y0, x1, y1 = canvas.bbox
        if max(abs(C[0, 1]), abs(C[1, 0]), abs(C[2, 0]), abs(C[2, 1])) <= 1e-12:
            sx, sy = np.diag(C)[:2] / C[2, 2] * canvas.size_factor
            u, v = C[:2, 2] / C[2, 2]
            left, right = sorted((u + sx * (x0 - ax), u + sx * (x1 - ax)))
            top, bottom = sorted((v + sy * (y0 - ay), v + sy * (y1 - ay)))
            return (left, top, right, bottom), (u, v)
        corners = (
            np.array([[x0 - ax, y0 - ay], [x1 - ax, y0 - ay], [x0 - ax, y1 - ay], [x1 - ax, y1 - ay]])
            * canvas.size_factor
        )
        projected = C @ np.vstack([corners.T, np.ones(4)])
        if np.any(projected[2] <= 0) or C[2, 2] <= 0:
            return None, None
        xy = projected[:2] / projected[2]
        return tuple(np.r_[xy.min(axis=1), xy.max(axis=1)]), tuple(C[:2, 2] / C[2, 2])

    # ------------------------------------------------------------ frames
    def readers(self):
        """New sequential readers: background colour, object colour, object mask."""
        return (
            Reader(self.bg.path("bg", self.cam, "rgb"), self.bg.W, self.bg.H),
            Reader(self.obj.path("fg", self.obj_cam, "object_on_green"), self.obj.W, self.obj.H),
            Reader(self.obj.path("fg", self.obj_cam, "mask_full"), self.obj.W, self.obj.H, "gray"),
        )

    def frame_indices(self, n):
        """(background frame, object frame) for output frame n at the background's frame
        rate: the same playback time, each clip looping when it ends."""
        return n % self.bg.n, O.object_frame_index(n, self.bg.fps, self.obj.fps, self.obj.n)

    def to_device(self, bg_np, rgb_np, mask_np):
        back = O.resize_background(torch.from_numpy(bg_np.copy()).to(self.device), (self.H, self.W))
        return back, torch.from_numpy(rgb_np.copy()).to(self.device), torch.from_numpy(mask_np.copy()).to(self.device)

    def canvas(self, rgb_t, mask_t, j):
        """Object canvas for object frame j (None when the object is absent from it)."""
        return O.make_canvas(rgb_t, mask_t > 127, soft=self.soft, clean=self.clean, size_factor=float(self.factors[j]))

    def matrix(self, X, Y, frame=0, canvas=None):
        """C of step 1 for a ground position and the current background frame."""
        if self.camera_track is None:
            return self.path_b.matrix(X, Y)
        return self.path_b.matrix(X, Y, frame, canvas)

    def clamp(self, X, Y):
        return X, min(max(Y, self.y_range[0]), self.y_range[1])
