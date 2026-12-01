"""Read-only access to the stored takes: frames, masks, depth and the step 1 labels.

Everything here is a training label or a reference for checks. None of it is a run-time
input of the compositor (docs/compositor_plan.md, section 1). The layout of a take is
described in docs/dataset.md.
"""

import glob
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_COLLECT = os.path.join(ROOT, "collect")
if _COLLECT not in sys.path:
    sys.path.insert(0, _COLLECT)
import common as CC  # noqa: E402  (pose_matrix, world_to_camera, stream_path, depth decoding)

from . import ground as G  # noqa: E402

DATA = os.path.join(ROOT, "data")
BATCH01 = os.path.join(DATA, "batch01", "takes")
WALKER_ROOT_M = 0.95  # height of the pedestrian's recorded origin above the ground (measured on batch01)
GROUND_TAGS = CC.GROUND_TAGS


TAKE_ROOTS = (
    os.path.join(DATA, "icf_review", "*", "batches", "*", "takes"),  # the first fetch of 20-second takes
    os.path.join(DATA, "icf_completed_*", "batches", "*", "takes"),
)  # the later, complete fetches (they repeat the first)


def find_take(name):
    """A take directory from a path, a batch01 id ("t036") or a 20-second take id. A
    take that was fetched twice is read where it was fetched first."""
    if os.path.isdir(name):
        return os.path.abspath(name)
    p = os.path.join(BATCH01, name)
    if os.path.isdir(p):
        return p
    for root in TAKE_ROOTS:
        hits = sorted(glob.glob(os.path.join(root, name)))
        if hits:
            return hits[0]
    raise FileNotFoundError("take not found: %s" % name)


def take_dirs():
    """Every stored take once: batch01, then the 20-second takes."""
    out, seen = [], set()
    for d in sorted(glob.glob(os.path.join(BATCH01, "t*"))) + [
        d for root in TAKE_ROOTS for d in sorted(glob.glob(os.path.join(root, "*")))
    ]:
        if os.path.basename(d) not in seen and os.path.isfile(os.path.join(d, "meta.json")):
            seen.add(os.path.basename(d))
            out.append(d)
    return out


def read_frames(path, indices, w, h, pix_fmt="rgb24"):
    """Frames at the given indices as uint8 [n, h, w, channels], in the order asked."""
    want = sorted(set(int(i) for i in indices))
    sel = "+".join("eq(n\\,%d)" % k for k in want)
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-i",
        path,
        "-vf",
        "select=" + sel,
        "-vsync",
        "0",
        "-frames:v",
        str(len(want)),
        "-f",
        "rawvideo",
        "-pix_fmt",
        pix_fmt,
        "-",
    ]
    res = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True)
    ch = {"rgb24": 3, "bgr24": 3, "gray": 1}[pix_fmt]
    if res.returncode != 0 or len(res.stdout) != len(want) * w * h * ch:
        raise RuntimeError(
            "could not read %d frames from %s: %s" % (len(want), path, res.stderr.decode(errors="replace").strip())
        )
    arr = np.frombuffer(res.stdout, np.uint8).reshape(len(want), h, w, ch)
    pos = {k: i for i, k in enumerate(want)}
    return arr[[pos[int(i)] for i in indices]]


class Take:
    """One stored take. run is "bg" (background run), "comp" (composite run) or "fg"
    (foreground run)."""

    def __init__(self, name):
        self.dir = find_take(name)
        self.id = os.path.basename(self.dir)
        self.meta = CC.load_json(os.path.join(self.dir, "meta.json"))
        self.spec = self.meta["spec"]
        self.n = int(self.meta["frames"])
        self.fps = float(self.meta["fps"])
        self.W, self.H = int(self.meta["width"]), int(self.meta["height"])
        self.dirs = {
            "comp": os.path.join(self.dir, self.meta.get("comp_dir", "comp")),
            "bg": os.path.normpath(os.path.join(self.dir, self.meta["bg_dir"])),
            "fg": os.path.join(self.dir, self.meta.get("fg_dir", "fg")),
        }
        self.runs = {}
        for k, d in self.dirs.items():
            p = os.path.join(d, "run.json")
            self.runs[k] = CC.load_json(p) if os.path.isfile(p) else {}
        self.record = self.runs["comp"]["record"]
        self.kind = self.spec["object"].get("kind")
        self.lossless = not CC.lossy_rgb_run(self.dirs["comp"], self.runs["comp"])

    # ------------------------------------------------------------ streams
    def path(self, run, cam, stream):
        return CC.stream_path(self.dirs[run], cam, stream, self.runs[run])

    def normal_stream(self, run, cam):
        """Return the stored normal source, preserving the source-specific axis convention."""
        for stream in ("normals", "gbuffer_a"):
            if os.path.isfile(self.path(run, cam, stream)):
                return stream
        raise FileNotFoundError(f"{self.id}/{run}/{cam} has neither normals nor GBuffer A")

    def rgb(self, run, cam, stream, indices):
        """Colour frames, uint8 [n, H, W, 3] in R, G, B order."""
        return read_frames(self.path(run, cam, stream), indices, self.W, self.H, "rgb24")

    def mask(self, run, cam, stream, indices):
        """Binary mask frames, bool [n, H, W]."""
        return read_frames(self.path(run, cam, stream), indices, self.W, self.H, "gray")[..., 0] > 127

    def depth(self, run, cam, indices):
        """Planar depth in metres, float32 [n, H, W]."""
        bgr = read_frames(self.path(run, cam, "depth"), indices, self.W, self.H, "bgr24")
        return CC.depth_to_metres(bgr, CC.depth_encoding(self.runs[run]))

    def ground_pixels(self, cam, index):
        """Background pixels tagged as ground (road, pavement, terrain), bool [H, W].
        Only meaningful on lossless takes, where the tag bytes are exact."""
        bgr = read_frames(self.path("bg", cam, "instance"), [index], self.W, self.H, "bgr24")[0]
        return np.isin(bgr[..., 2], GROUND_TAGS)

    # ------------------------------------------------------------ labels
    def cams(self):
        """Pinhole cameras of the take."""
        return [c for c, k in sorted(self.meta["intrinsics"].items()) if k.get("model", "pinhole") == "pinhole"]

    def intrinsics(self, cam):
        return self.meta["intrinsics"][cam]

    def is_static(self, cam, tol_m=0.01, tol_deg=0.05):
        p = np.asarray(self.record["cameras"][cam], dtype=np.float64)
        return bool(np.abs(p[:, :3] - p[0, :3]).max() <= tol_m and np.abs(p[:, 3:] - p[0, 3:]).max() <= tol_deg)

    def cam_pose(self, cam, index=None):
        """Camera pose [x, y, z, pitch, yaw, roll]; the median over the clip if no index."""
        p = np.asarray(self.record["cameras"][cam], dtype=np.float64)
        return np.median(p, axis=0) if index is None else p[index]

    def object_ground_point(self, index):
        """World position of the ground point under the object's origin."""
        x, y, z = self.record["object"][index][:3]
        return np.array([x, y, z - (WALKER_ROOT_M if self.kind == "walker" else 0.0)])

    def object_in_camera(self, cam, indices):
        """Ground point under the object in camera coordinates (right, down, forward), [n, 3]."""
        return np.stack([CC.world_to_camera([self.object_ground_point(i)], self.cam_pose(cam, i))[0] for i in indices])

    def camera(self, cam, ground="level", index=None):
        """The four numbers for a camera, from labels.

        ground="level": level ground at the (median) height of the object's ground point
                        (stored intrinsics, recorded pose).
        ground="depth": the plane fitted to the stored background depth over the ground
                        pixels around the object's path; follows slopes.
        """
        k = self.intrinsics(cam)
        if ground == "level":
            frames = range(self.n) if index is None else [index]
            # the median, not the mean: in some takes the recorded height jumps by metres for single frames
            gz = float(np.median([self.object_ground_point(i)[2] for i in frames]))
            return G.GroundCamera.from_pose(k, self.cam_pose(cam, index), gz)
        if ground != "depth":
            raise ValueError("ground must be 'level' or 'depth'")
        i0 = self.n // 2 if index is None else index
        depth = self.depth("bg", cam, [i0])[0]
        region = self.path_region(cam) & self.ground_pixels(cam, i0) & (depth < 100.0)
        (a, b, c), info = G.fit_inverse_depth_plane(depth, region)
        cam_g = G.GroundCamera.from_inverse_depth_plane(a, b, c, k["fx"], k["cx"], k["cy"])
        self.last_fit = info
        return cam_g

    def path_region(self, cam, pad_x=200, pad_up=60, pad_down=120):
        """Image region around the object's recorded ground path in this camera, bool [H, W]."""
        k = self.intrinsics(cam)
        p = self.object_in_camera(cam, range(0, self.n, 5))
        p = p[p[:, 2] > 0.2]
        u = k["fx"] * p[:, 0] / p[:, 2] + k["cx"]
        v = k["fy"] * p[:, 1] / p[:, 2] + k["cy"]
        reg = np.zeros((self.H, self.W), dtype=bool)
        x0, x1 = int(max(0, u.min() - pad_x)), int(min(self.W, u.max() + pad_x))
        y0, y1 = int(max(0, v.min() - pad_up)), int(min(self.H, v.max() + pad_down))
        reg[y0:y1, x0:x1] = True
        return reg
