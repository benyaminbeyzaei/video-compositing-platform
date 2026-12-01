"""Per-frame scale of the head's depth before fusion: SLAM's tracking step aimed at depth.

The camera poses of the clip are exact, so the motion between two frames fixes metric
geometry: features tracked between them can be triangulated with the known poses.
Those points, and the map seen from the frame's pose, give one robust scale per frame
for the head's depth. A static camera has no parallax; then only the map is used.
"""

from dataclasses import dataclass

import cv2
import numpy as np
import torch


def robust_ratio(reference, estimate, weights=None, min_count=30, spread=3.0):
    """Median of reference / estimate after a MAD cut in the log domain; None if too few."""
    reference, estimate = np.asarray(reference, np.float64), np.asarray(estimate, np.float64)
    ok = np.isfinite(reference) & np.isfinite(estimate) & (reference > 0) & (estimate > 0)
    if ok.sum() < min_count:
        return None, int(ok.sum())
    log = np.log(reference[ok] / estimate[ok])
    centre = np.median(log)
    mad = 1.4826 * np.median(np.abs(log - centre)) + 1e-9
    keep = np.abs(log - centre) <= spread * mad
    if weights is None:
        value = np.median(log[keep])
    else:
        w = np.asarray(weights, np.float64)[ok][keep]
        order = np.argsort(log[keep])
        cumulative = np.cumsum(w[order])
        value = log[keep][order][np.searchsorted(cumulative, cumulative[-1] / 2)]
    return float(np.exp(value)), int(keep.sum())


def map_scale(snapshot, depth, c2w, k, stride=8, max_depth=40.0, min_count=200):
    """Scale that brings a depth map [H, W] onto the map seen from the same pose."""
    h, w = depth.shape
    view = snapshot.raycast_view(c2w, k, (h, w), stride=stride)
    sub = torch.as_tensor(depth)[::stride, ::stride][: view["depth"].shape[0], : view["depth"].shape[1]]
    model = view["depth"].cpu().numpy()
    head = sub.float().cpu().numpy()
    ok = view["hit"].cpu().numpy() & (head > 0) & (head < max_depth)
    # Near pixels carry the least relative noise; weight by inverse depth squared.
    return robust_ratio(model[ok], head[ok], weights=1 / np.maximum(head[ok], 0.5) ** 2, min_count=min_count)


def triangulate(points_a, points_b, c2w_a, c2w_b, k):
    """Points [N, 2] seen in two posed views -> world points [N, 3], depth in view b, parallax (deg)."""
    k = np.asarray(k, np.float64)

    def projection(c2w):
        w2c = np.linalg.inv(np.asarray(c2w, np.float64))
        return k @ w2c[:3]

    # Points and K share one convention (pixel centres at +0.5), so no shift here; the
    # shift belongs where OpenCV's feature and flow coordinates come in and go out.
    a = np.asarray(points_a, np.float64).T
    b = np.asarray(points_b, np.float64).T
    homogeneous = cv2.triangulatePoints(projection(c2w_a), projection(c2w_b), a, b)
    world = (homogeneous[:3] / homogeneous[3:]).T
    centre_a, centre_b = np.asarray(c2w_a)[:3, 3], np.asarray(c2w_b)[:3, 3]
    ray_a = world - centre_a
    ray_b = world - centre_b
    cosine = (ray_a * ray_b).sum(axis=1) / (np.linalg.norm(ray_a, axis=1) * np.linalg.norm(ray_b, axis=1) + 1e-12)
    parallax = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    depth_b = (ray_b @ np.asarray(c2w_b)[:3, :3])[:, 2]
    return world, depth_b, parallax


def reprojection(world, c2w, k):
    w2c = np.linalg.inv(np.asarray(c2w, np.float64))
    camera = world @ w2c[:3, :3].T + w2c[:3, 3]
    pixels = camera @ np.asarray(k, np.float64).T
    return pixels[:, :2] / pixels[:, 2:], camera[:, 2]


@dataclass
class Keyframe:
    gray: np.ndarray
    c2w: np.ndarray
    corners: np.ndarray  # [N, 2] pixel coordinates (centres at +0.5)


class TrackAnchors:
    """Metric depths of tracked corners, triangulated against a keyframe with baseline."""

    def __init__(self, *, min_baseline=0.3, max_age=45, corners=600, min_parallax=1.5, max_error=1.0, max_depth=40.0):
        self.min_baseline, self.max_age = float(min_baseline), int(max_age)
        self.count, self.min_parallax, self.max_error = int(corners), float(min_parallax), float(max_error)
        self.max_depth = float(max_depth)
        self.keyframe, self.age = None, 0

    def _new_keyframe(self, gray, c2w):
        found = cv2.goodFeaturesToTrack(gray, self.count, 0.01, 8)
        corners = np.zeros((0, 2), np.float32) if found is None else found.reshape(-1, 2) + 0.5
        self.keyframe, self.age = Keyframe(gray, np.asarray(c2w, np.float64), corners), 0

    def update(self, rgb, c2w, k):
        """Feed one frame; returns (pixels [N, 2], depth [N]) of anchors, or None."""
        gray = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY)
        c2w = np.asarray(c2w, np.float64)
        if self.keyframe is None or not len(self.keyframe.corners):
            self._new_keyframe(gray, c2w)
            return None
        self.age += 1
        baseline = float(np.linalg.norm(c2w[:3, 3] - self.keyframe.c2w[:3, 3]))
        if baseline < self.min_baseline:
            if self.age > self.max_age:
                self._new_keyframe(gray, c2w)
            return None
        start = (self.keyframe.corners - 0.5).astype(np.float32).reshape(-1, 1, 2)
        moved, status, _ = cv2.calcOpticalFlowPyrLK(self.keyframe.gray, gray, start, None, winSize=(21, 21), maxLevel=4)
        back, status_back, _ = cv2.calcOpticalFlowPyrLK(
            gray, self.keyframe.gray, moved, None, winSize=(21, 21), maxLevel=4
        )
        good = (
            (status[:, 0] == 1)
            & (status_back[:, 0] == 1)
            & (np.linalg.norm(back.reshape(-1, 2) - start.reshape(-1, 2), axis=1) < 0.5)
        )
        a = self.keyframe.corners[good]
        b = moved.reshape(-1, 2)[good] + 0.5
        keyframe_c2w = self.keyframe.c2w
        self._new_keyframe(gray, c2w)
        if len(a) < 8:
            return None
        world, depth, parallax = triangulate(a, b, keyframe_c2w, c2w, k)
        error_a = np.linalg.norm(reprojection(world, keyframe_c2w, k)[0] - a, axis=1)
        error_b = np.linalg.norm(reprojection(world, c2w, k)[0] - b, axis=1)
        h, w = gray.shape
        keep = (
            (parallax >= self.min_parallax)
            & (error_a <= self.max_error)
            & (error_b <= self.max_error)
            & (depth > 0.3)
            & (depth < self.max_depth)
            & (b[:, 0] >= 0)
            & (b[:, 0] < w)
            & (b[:, 1] >= 0)
            & (b[:, 1] < h)
        )
        if keep.sum() < 8:
            return None
        return b[keep], depth[keep]


def anchor_scale(depth, anchors, min_count=30):
    """Scale that brings a depth map [H, W] onto triangulated anchors (pixels, depth)."""
    if anchors is None:
        return None, 0
    pixels, metric = anchors
    head = torch.as_tensor(depth).float().cpu().numpy()
    cols = np.clip(pixels[:, 0].astype(int), 0, head.shape[1] - 1)
    rows = np.clip(pixels[:, 1].astype(int), 0, head.shape[0] - 1)
    return robust_ratio(metric, head[rows, cols], min_count=min_count)
