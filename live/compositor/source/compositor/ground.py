"""Step 1, path B: how the object changes and moves on the ground.

The camera's relation to the ground is four numbers per frame (docs/compositor_plan.md,
section 3.3):

    v0  row where the ground's vanishing line crosses the centre column
    r   tilt of that line in radians (0 unless the camera rolls)
    f   focal length in pixels
    h   distance from the camera to the ground in metres

From them follow the two things step 1 has to supply:

    movement     where the foot lands on screen for a ground position (X, Y)
    perspective  how large the object is at that spot

Both are packed into one matrix per frame, C = S * T (scale first, then move; row-vector
order as in Unreal), applied to object pixel coordinates measured from the foot anchor.

Conventions
    Pixels   continuous coordinates, x to the right and y down. Pixel (row i, column j)
             covers [j, j + 1] x [i, i + 1], so its centre is (j + 0.5, i + 0.5).
    Camera   (right, down, forward), the frame of world_to_camera in collect/common.py.
    Ground   X to the camera's right, Y forward along the ground, origin at the point of
             the ground nearest to the camera (straight below it on level ground).

Only numpy is needed here. At run time the four numbers come from a head on the V-JEPA
features (milestone 2); the label constructors below give the same numbers from the
stored camera poses or the stored depth, for training and for checks.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

KEYS = {"w": (0.0, 1.0), "s": (0.0, -1.0), "a": (-1.0, 0.0), "d": (1.0, 0.0)}


@dataclass(frozen=True)
class GroundCamera:
    """The four numbers, plus the image centre they are measured against."""

    v0: float
    r: float
    f: float
    h: float
    cx: float
    cy: float

    # ------------------------------------------------------------ derived quantities
    @property
    def tilt(self):
        """t: downward tilt of the camera relative to the ground (radians)."""
        return math.atan((self.cy - self.v0) * math.cos(self.r) / self.f)

    def basis(self):
        """(n, ex, ey) in camera coordinates: unit normal pointing from the camera to the
        ground, and the ground's X and Y directions."""
        t = self.tilt
        ct, st = math.cos(t), math.sin(t)
        cr, sr = math.cos(self.r), math.sin(self.r)
        n = np.array([-sr * ct, cr * ct, st])
        ey = (np.array([0.0, 0.0, 1.0]) - st * n) / ct
        ex = np.cross(n, ey)
        return n, ex, ey

    def scaled(self, k):
        """The same camera for an image resized by the factor k."""
        return GroundCamera(self.v0 * k, self.r, self.f * k, self.h, self.cx * k, self.cy * k)

    # ------------------------------------------------------------ movement
    def to_pixel(self, X, Y):
        """Ground position (metres) -> (u, v, z): the pixel where the foot lands and the
        depth of that ground point. nan where the point is not in front of the camera."""
        n, ex, ey = self.basis()
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64)
        p = self.h * n + X[..., None] * ex + Y[..., None] * ey
        z = np.where(p[..., 2] > 1e-9, p[..., 2], np.nan)
        u = self.cx + self.f * p[..., 0] / z
        v = self.cy + self.f * p[..., 1] / z
        return u, v, z

    def to_ground(self, u, v):
        """Pixel -> ground position (X, Y) in metres. nan at or above the vanishing line."""
        n, ex, ey = self.basis()
        u = np.asarray(u, dtype=np.float64)
        v = np.asarray(v, dtype=np.float64)
        d = np.stack([(u - self.cx) / self.f, (v - self.cy) / self.f, np.ones_like(u)], axis=-1)
        nd = d @ n
        lam = self.h / np.where(nd > 1e-12, nd, np.nan)
        q = lam[..., None] * d - self.h * n
        return q @ ex, q @ ey

    def ground_coords(self, p_cam):
        """Camera-frame points (..., 3) -> (X, Y, off): ground coordinates of the point's
        foot on the ground plane, and its signed distance below the plane (0 on it)."""
        n, ex, ey = self.basis()
        p = np.asarray(p_cam, dtype=np.float64)
        q = p - self.h * n
        return q @ ex, q @ ey, p @ n - self.h

    def rates(self, X, Y):
        """Local screen motion per metre at a ground position: the 2x2 matrix
        [[du/dX, du/dY], [dv/dX, dv/dY]] in pixels per metre."""
        n, ex, ey = self.basis()
        p = self.h * n + X * ex + Y * ey
        z = p[2]
        return self.f * np.array(
            [
                [(ex[0] * z - p[0] * ex[2]) / z**2, (ey[0] * z - p[0] * ey[2]) / z**2],
                [(ex[1] * z - p[1] * ex[2]) / z**2, (ey[1] * z - p[1] * ey[2]) / z**2],
            ]
        )

    # ------------------------------------------------------------ perspective
    def line_distance(self, u, v):
        """Signed pixel distance of (u, v) below the ground's vanishing line. For an
        unrolled camera this is v - v0. The object's size is proportional to it."""
        u = np.asarray(u, dtype=np.float64)
        v = np.asarray(v, dtype=np.float64)
        return -math.sin(self.r) * (u - self.cx) + math.cos(self.r) * (v - self.v0)

    def y_at_distance(self, d):
        """Ground Y at which the foot is d pixels below the vanishing line (any X)."""
        t = self.tilt
        return (self.f * self.h / (d * math.cos(t)) - self.h * math.sin(t)) / math.cos(t)

    # ------------------------------------------------------------ labels
    @classmethod
    def from_normal(cls, n, h, f, cx, cy):
        """From the ground plane n . p = h in camera coordinates (n points from the camera
        to the ground, h > 0)."""
        n = np.asarray(n, dtype=np.float64)
        n = n / np.linalg.norm(n)
        t = math.atan2(n[2], math.hypot(n[0], n[1]))
        r = math.atan2(-n[0], n[1])
        if abs(r) > math.radians(80.0):
            raise ValueError("camera roll of %.0f degrees is outside what (v0, r) can describe" % math.degrees(r))
        return cls(v0=cy - f * math.tan(t) / math.cos(r), r=r, f=float(f), h=float(h), cx=float(cx), cy=float(cy))

    @classmethod
    def from_pose(cls, intrinsics, cam_pose, ground_z):
        """Flat-ground label: level ground at world height ground_z, seen by a camera with
        pose [x, y, z, pitch, yaw, roll] (degrees, CARLA convention) and intrinsics
        {fx, cx, cy}."""
        pitch, roll = math.radians(cam_pose[3]), math.radians(cam_pose[5])
        # world "down" in camera coordinates (right, down, forward)
        n = np.array([math.cos(pitch) * math.sin(roll), math.cos(pitch) * math.cos(roll), -math.sin(pitch)])
        return cls.from_normal(n, cam_pose[2] - ground_z, intrinsics["fx"], intrinsics["cx"], intrinsics["cy"])

    @classmethod
    def from_inverse_depth_plane(cls, a, b, c, f, cx, cy):
        """Any-ground label: from the fit 1 / depth = a u + b v + c over ground pixels.
        The line a u + b v + c = 0 is the vanishing line; for an unrolled camera
        h = cos(t) / (f b)."""
        m = np.array([a * f, b * f, c + a * cx + b * cy])
        norm = np.linalg.norm(m)
        if not norm > 0:
            raise ValueError("degenerate inverse-depth plane")
        return cls.from_normal(m / norm, 1.0 / norm, f, cx, cy)


def fit_inverse_depth_plane(depth, mask=None, rel_tol=0.02, trials=300, max_points=100000, seed=0):
    """Robust fit of 1 / depth = a u + b v + c over the pixels of mask.

    depth is planar depth in metres (distance along the optical axis), as stored. Pixel
    centres are used as coordinates. A consensus start (three-point samples, inliers
    within rel_tol of the depth) is followed by least squares on the inliers.
    Returns ((a, b, c), info) with the inlier share and the median relative residual.
    """
    depth = np.asarray(depth, dtype=np.float64)
    ok = np.isfinite(depth) & (depth > 1e-3)
    if mask is not None:
        ok &= np.asarray(mask, dtype=bool)
    vv, uu = np.nonzero(ok)
    if len(vv) < 50:
        raise ValueError("too few ground pixels for a plane fit: %d" % len(vv))
    rng = np.random.default_rng(seed)
    if len(vv) > max_points:
        keep = rng.choice(len(vv), max_points, replace=False)
        vv, uu = vv[keep], uu[keep]
    q = 1.0 / depth[vv, uu]
    A = np.stack([uu + 0.5, vv + 0.5, np.ones(len(uu))], axis=1)
    sub = rng.choice(len(q), min(len(q), 5000), replace=False)
    As, qs = A[sub], q[sub]
    best = None
    for _ in range(trials):
        j = rng.choice(len(qs), 3, replace=False)
        try:
            p = np.linalg.solve(As[j], qs[j])
        except np.linalg.LinAlgError:
            continue
        inl = np.abs(As @ p - qs) < rel_tol * qs
        if best is None or inl.sum() > best[0]:
            best = (int(inl.sum()), p)
    if best is None:
        raise ValueError("no plane found")
    p = best[1]
    for _ in range(3):
        inl = np.abs(A @ p - q) < rel_tol * q
        if inl.sum() < 3:
            break
        # weight by depth so that the residual is relative, like the inlier test
        w = 1.0 / q[inl]
        p = np.linalg.lstsq(A[inl] * w[:, None], q[inl] * w, rcond=None)[0]
    rel = np.abs(A @ p - q) / q
    inl = rel < rel_tol
    return (float(p[0]), float(p[1]), float(p[2])), dict(
        points=int(len(q)),
        inlier_share=float(inl.mean()),
        median_rel_residual=float(np.median(rel[inl])) if inl.any() else float("nan"),
    )


# ---------------------------------------------------------------- C = S * T


def scale_matrix(s):
    """S for row vectors (p_row * S) and for column vectors (S * p_col): the same matrix."""
    return np.array([[s, 0.0, 0.0], [0.0, s, 0.0], [0.0, 0.0, 1.0]])


def translate_matrix_rows(u, v):
    """T in row-vector order (p_row * T), as in Unreal: the shift sits in the last row."""
    return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [u, v, 1.0]])


def path_b_matrix(s, u, v):
    """C = S * T, scale first and then move, written for column vectors: p_out = C p_fg
    with p_fg = (x - ax, y - ay, 1) measured from the foot anchor."""
    return np.array([[s, 0.0, u], [0.0, s, v], [0.0, 0.0, 1.0]])


class PathB:
    """Path B of step 1 for a static camera: the matrix C for a ground position.

    The user picks the start once per clip: a pixel (u_ref, v_ref) for the foot and a size
    s_ref (output pixels per object pixel there). The start ground position follows from
    the inverse mapping; afterwards the state lives on the ground, so a key sequence and
    its reverse return the object to the same pixel.
    """

    def __init__(self, cam, u_ref, v_ref, s_ref=1.0):
        d = float(cam.line_distance(u_ref, v_ref))
        if not d > 0:
            raise ValueError("the start pixel must lie below the ground's vanishing line")
        self.cam = cam
        self.s_ref = float(s_ref)
        self.d_ref = d
        X, Y = cam.to_ground(u_ref, v_ref)
        self.start = (float(X), float(Y))

    def place(self, X, Y):
        """(u, v, s): where the foot lands and the size there."""
        u, v, _ = self.cam.to_pixel(X, Y)
        s = self.s_ref * self.cam.line_distance(u, v) / self.d_ref
        return float(u), float(v), float(s)

    def matrix(self, X, Y):
        u, v, s = self.place(X, Y)
        return path_b_matrix(s, u, v)

    def y_range(self, min_scale, max_scale):
        """(Y_near, Y_far): ground range in which the size stays within the two bounds."""
        near = self.cam.y_at_distance(self.d_ref * max_scale / self.s_ref)
        far = self.cam.y_at_distance(self.d_ref * min_scale / self.s_ref)
        return float(near), float(far)


class CameraTrack:
    """Frame-aligned pinhole intrinsics and OpenCV camera-to-world poses in metres."""

    def __init__(self, c2w, intrinsics, width, height):
        self.c2w = np.asarray(c2w, dtype=np.float64)
        if (
            self.c2w.ndim != 3
            or self.c2w.shape[1:] != (4, 4)
            or not len(self.c2w)
            or not np.isfinite(self.c2w).all()
            or not np.allclose(self.c2w[:, 3], [0, 0, 0, 1])
        ):
            raise ValueError("Expected one finite 4x4 camera pose per background frame")
        rotation = self.c2w[:, :3, :3]
        if not np.allclose(rotation.transpose(0, 2, 1) @ rotation, np.eye(3), atol=1e-5) or np.any(
            np.linalg.det(rotation) <= 0
        ):
            raise ValueError("Camera poses must be right-handed rigid transforms")
        self.k = np.broadcast_to(np.asarray(intrinsics, dtype=np.float64), (len(self.c2w), 3, 3))
        if (
            not np.isfinite(self.k).all()
            or not np.allclose(self.k[:, 2], [0, 0, 1])
            or np.any(self.k[:, 0, 0] <= 0)
            or np.any(self.k[:, 1, 1] <= 0)
            or np.any(np.linalg.det(self.k) <= 0)
        ):
            raise ValueError("Expected valid pinhole intrinsics")
        self.inv_k = np.linalg.inv(self.k)
        self.w2c = np.linalg.inv(self.c2w)
        self.width, self.height = int(width), int(height)
        if min(self.width, self.height) <= 0:
            raise ValueError("The camera track must give a positive calibration raster")

    def __len__(self):
        return len(self.c2w)

    @classmethod
    def load(cls, path):
        """Read a track with width, height and ordered frames containing index, K and c2w."""
        data = json.loads(Path(path).read_text())
        rows = data["frames"]
        if data.get("convention") != "opencv_c2w" or any(row["index"] != i for i, row in enumerate(rows)):
            raise ValueError("Expected opencv_c2w poses indexed from the first background frame")
        return cls([row["c2w"] for row in rows], [row["K"] for row in rows], data["width"], data["height"])

    @classmethod
    def from_carla(cls, poses, intrinsics):
        from collect.common import pose_matrix

        if intrinsics.get("model", "pinhole") != "pinhole":
            raise ValueError("World placement requires a pinhole camera")
        optical_to_carla = np.array(
            [[0.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
        )
        right_handed = np.diag([1.0, -1.0, 1.0, 1.0])
        c2w = [right_handed @ pose_matrix(pose) @ optical_to_carla for pose in poses]
        return cls(c2w, intrinsics["K"], intrinsics["width"], intrinsics["height"])

    def resized(self, width, height, crop=None):
        """Move the intrinsics through the background's center crop and resize."""
        w, h = crop or (self.width, self.height)
        sx, sy = width / w, height / h
        transform = np.array(
            [[sx, 0.0, -sx * ((self.width - w) // 2)], [0.0, sy, -sy * ((self.height - h) // 2)], [0.0, 0.0, 1.0]]
        )
        return CameraTrack(self.c2w, transform @ self.k, width, height)


class WorldPathB:
    """Keep the Path B state on one ground plane and project it from a moving camera.

    The learned camera supplies the plane. The supplied track supplies the camera
    transforms and intrinsics. The foreground is a plane parallel to the reference
    image and keeps its position and orientation in world space until moved.
    """

    def __init__(self, cam, track, reference, start, size):
        self.cam, self.track, self.reference = cam, track, reference
        self.start_pixel, self.s_ref = start, float(size)
        if not (np.isfinite(cam.h) and cam.h > 0 and np.isfinite(self.s_ref) and self.s_ref > 0):
            raise ValueError("World placement needs a positive camera height and foreground scale")
        pose = track.c2w[reference]
        normal, ex, ey = cam.basis()
        self.normal, self.ex, self.ey = (pose[:3, :3] @ v for v in (normal, ex, ey))
        self.origin = pose[:3, 3] + cam.h * self.normal
        self.start = self.to_ground(*start, frame=reference)
        if not np.isfinite(self.start).all():
            raise ValueError("The start pixel must lie below the ground's vanishing line")
        self.ref_depth = float((track.w2c[reference] @ np.r_[self.world_point(*self.start), 1.0])[2])
        self.pixel_axes = pose[:3, :3] @ track.inv_k[reference, :, :2] * (self.s_ref * self.ref_depth)

    def world_point(self, X, Y):
        return self.origin + X * self.ex + Y * self.ey

    def to_ground(self, u, v, frame):
        pose = self.track.c2w[frame]
        ray = pose[:3, :3] @ self.track.inv_k[frame] @ [u, v, 1.0]
        towards = self.normal @ ray
        distance = self.normal @ (self.origin - pose[:3, 3])
        if towards <= 1e-12 or distance <= 0:
            return float("nan"), float("nan")
        delta = pose[:3, 3] + (distance / towards) * ray - self.origin
        return float(delta @ self.ex), float(delta @ self.ey)

    def y_range(self, min_scale, max_scale):
        normal, _, ey = self.cam.basis()
        near, far = self.s_ref * self.ref_depth / np.array([max_scale, min_scale])
        return tuple(float((z - self.cam.h * normal[2]) / ey[2]) for z in (near, far))

    def matrix(self, X, Y, frame, canvas=None):
        transform = self.track.w2c[frame]
        point = transform[:3] @ np.r_[self.world_point(X, Y), 1.0]
        axes = transform[:3, :3] @ self.pixel_axes
        if point[2] <= 0.05 or point @ np.cross(axes[:, 0], axes[:, 1]) <= 1e-10:
            return None
        if canvas is not None:
            h, w = canvas.rgba.shape[-2:]
            x, y = canvas.anchor
            corners = np.array([[-x, -y], [w - x, -y], [-x, h - y], [w - x, h - y]]) * canvas.size_factor
            if np.any(point[2] + corners @ axes[2] <= 0.05):
                return None
        return (self.track.k[frame] @ np.column_stack([axes, point])) / point[2]


def projected_placement(C):
    """Foot and local horizontal scale of a foreground homography."""
    foot = C[:2, 2] / C[2, 2]
    scale = np.linalg.norm((C[:2, 0] - foot * C[2, 0]) / C[2, 2])
    return float(foot[0]), float(foot[1]), float(scale)


def key_direction(keys):
    """Pressed keys (any iterable of 'w', 'a', 's', 'd') -> (dX, dY) in {-1, 0, 1}."""
    dx = dy = 0.0
    for k in set(keys):
        if k not in KEYS:
            raise ValueError("unknown key: %r" % (k,))
        dx += KEYS[k][0]
        dy += KEYS[k][1]
    return dx, dy


@dataclass
class GroundState:
    """The state the keys change: a position on the ground in metres."""

    X: float
    Y: float

    def step(self, keys, dt, speed=1.5, x_range=None, y_range=None):
        """One frame: A and D change X, W and S change Y, by speed * dt."""
        dx, dy = key_direction(keys)
        self.X += dx * speed * dt
        self.Y += dy * speed * dt
        return self._clamp(x_range, y_range)

    def advance(self, right_s, forward_s, speed=1.5, x_range=None, y_range=None):
        """Move by how long the keys were held: right_s seconds of D minus A, forward_s
        seconds of W minus S. The live control uses this, so that the distance moved
        depends on the hold time alone and not on when frames happen to be drawn."""
        self.X += right_s * speed
        self.Y += forward_s * speed
        return self._clamp(x_range, y_range)

    def _clamp(self, x_range, y_range):
        if x_range is not None:
            self.X = min(max(self.X, x_range[0]), x_range[1])
        if y_range is not None:
            self.Y = min(max(self.Y, y_range[0]), y_range[1])
        return self
