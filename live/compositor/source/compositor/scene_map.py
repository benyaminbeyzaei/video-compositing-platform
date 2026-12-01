"""One fused map of the background per video, from noisy depth and known camera motion.

This is SLAM's mapping half with the roles swapped: the clip's camera poses are taken
as exact, the depth, normals and emission of the heads are the noisy part. The map is
one voxel volume in the world frame of the poses. Each voxel keeps

- normalised-convolution sums of the projective signed distance (weight * distance,
  weight), so trilinear reads ignore voxels nobody has seen;
- counts of consistent and inconsistent observations, as in a robust depth filter
  (PSDF fusion, the depth filter of SVO / REMODE); voxels that later views see straight
  through gain inconsistent counts and drop out (free-space carving);
- a weighted mean of the observed emission (linear radiance), gated against its
  running mean so speculars and passing objects do not stick.

Queries read a snapshot and never change the map, so lighting and shadow cannot feed
back into it. Coordinates: OpenCV camera-to-world poses in metres (x right, y down,
z forward in the camera); depth is optical z.
"""

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F


WSDF, WEIGHT, CONSISTENT, INCONSISTENT, EMISSION, EMISSION_WEIGHT = 0, 1, 2, 3, slice(4, 7), 7
CHANNELS = 8
# A snapshot keeps only what queries read: the signed-distance sums of voxels that are
# known (observed often enough and mostly consistently), the known flag itself, and the
# emission sums. Trilinear reads then mix known voxels only.
S_WSDF, S_WEIGHT, S_KNOWN, S_EMISSION, S_EMISSION_WEIGHT = 0, 1, 2, slice(3, 6), 6
SNAPSHOT_CHANNELS = 7


@dataclass(frozen=True)
class NoiseModel:
    """Depth noise of the head: sigma = relative * z + quadratic * z^2, raised at edges."""

    # Default from the CARLA mounted takes (docs/emissive_lighting_plan.md): a strong
    # distance term lets close views outvote far ones on a moving camera.
    relative: float = 0.10
    quadratic: float = 0.010
    floor: float = 0.05
    edge_gain: float = 3.0
    edge_ratio: float = 0.1

    def sigma(self, depth):
        return (self.relative * depth + self.quadratic * depth * depth).clamp_min(self.floor)

    def pixel_sigma(self, depth):
        sigma = self.sigma(depth)
        if self.edge_gain == 1:
            return sigma
        d = depth[None, None]
        spread = F.max_pool2d(d, 3, 1, 1) + F.max_pool2d(-d, 3, 1, 1)
        return torch.where(spread[0, 0] > self.edge_ratio * depth, sigma * self.edge_gain, sigma)


def lru_cache_rays(method):
    """Per-instance cache of pixel rays by (intrinsics, size)."""

    def cached(self, k, hw):
        store = self.__dict__.setdefault("_ray_cache", {})
        key = (k, hw)
        if key not in store:
            if len(store) > 4:
                store.clear()
            store[key] = method(self, k, hw)
        return store[key]

    return cached


def _matrix(m, device):
    return torch.as_tensor(np.asarray(m, dtype=np.float64), dtype=torch.float32, device=device)


def track_bounds(c2w, k, hw, max_range=40.0, near=0.1):
    """Axis-aligned world box around every camera frustum of a pose track, up to max_range."""
    c2w = np.asarray(c2w, dtype=np.float64).reshape(-1, 4, 4)
    k = np.broadcast_to(np.asarray(k, dtype=np.float64), (len(c2w), 3, 3))
    h, w = hw
    pixels = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], dtype=np.float64)
    rays = np.einsum("nij,pj->npi", np.linalg.inv(k), pixels)
    corners = np.concatenate([rays * near, rays * max_range], axis=1)
    world = np.einsum("nij,npj->npi", c2w[:, :3, :3], corners) + c2w[:, None, :3, 3]
    return world.reshape(-1, 3).min(axis=0), world.reshape(-1, 3).max(axis=0)


@dataclass(frozen=True)
class Hits:
    hit: torch.Tensor  # [N] bool
    t: torch.Tensor  # [N] metres along the unit ray, inf on a miss
    points: torch.Tensor  # [N, 3] world
    normals: torch.Tensor  # [N, 3] world, facing the ray origin
    emission: torch.Tensor  # [N, 3] linear radiance, 0 on a miss or where none was observed


@dataclass(frozen=True)
class Mesh:
    vertices: np.ndarray  # [V, 3] world metres
    faces: np.ndarray  # [F, 3] int
    normals: np.ndarray  # [V, 3]
    emission: np.ndarray  # [V, 3] linear radiance

    def to_trimesh(self):
        import trimesh

        colours = np.clip(self.emission / (1 + self.emission), 0, 1) ** (1 / 2.2)
        rgba = np.concatenate([np.round(colours * 255), np.full((len(colours), 1), 255)], axis=1).astype(np.uint8)
        return trimesh.Trimesh(
            self.vertices, self.faces, vertex_normals=self.normals, vertex_colors=rgba, process=False
        )

    def save(self, path):
        """PLY with display colours for viewing, plus an .npz beside it with linear emission."""
        from pathlib import Path

        path = Path(path)
        self.to_trimesh().export(path)
        np.savez_compressed(
            path.with_suffix(".npz"),
            vertices=self.vertices,
            faces=self.faces,
            normals=self.normals,
            emission=self.emission,
        )


@dataclass(frozen=True)
class MapSnapshot:
    """Read-only state of the map: queries are pure functions of `volume`."""

    volume: torch.Tensor  # [SNAPSHOT_CHANNELS, nz, ny, nx]
    origin: torch.Tensor  # [3] world corner of voxel (0, 0, 0)
    voxel: float
    version: int
    known_fraction: float = 0.5
    extent: torch.Tensor = field(init=False)

    def __post_init__(self):
        nz, ny, nx = self.volume.shape[1:]
        object.__setattr__(self, "extent", self.origin.new_tensor([nx, ny, nz]) * self.voxel)

    @property
    def device(self):
        return self.volume.device

    def sample(self, points, channels=slice(None)):
        """Trilinear read of [..., 3] world points -> [..., C]; zero outside the volume."""
        shape = points.shape[:-1]
        grid = (2 * (points.reshape(1, -1, 1, 1, 3) - self.origin) / self.extent - 1).to(self.volume.dtype)
        values = F.grid_sample(
            self.volume[channels][None], grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )
        return values[0, :, :, 0, 0].T.reshape(*shape, -1)

    def _surface(self, v):
        weight = v[..., S_WEIGHT]
        known = (weight > 0) & (v[..., S_KNOWN] >= self.known_fraction)
        return v[..., S_WSDF] / weight.clamp_min(1e-12), known

    def fields(self, points):
        """Signed distance, known flag and emission at world points."""
        v = self.sample(points)
        sdf, known = self._surface(v)
        emission = v[..., S_EMISSION] / v[..., S_EMISSION_WEIGHT, None].clamp_min(1e-12)
        return sdf, known, emission

    def gradient(self, points):
        """Unit gradient of the signed distance at [N, 3] points (toward free space), ok mask."""
        h = self.voxel
        offsets = torch.eye(3, device=points.device, dtype=points.dtype) * h
        probes = torch.cat([points[:, None], points[:, None] + offsets, points[:, None] - offsets], dim=1)
        v = self.sample(probes, slice(0, 2))
        sdf = v[..., 0] / v[..., 1].clamp_min(1e-12)
        seen = v[..., 1] > 0
        centre, plus, minus = sdf[:, :1], sdf[:, 1:4], sdf[:, 4:]
        has_c, has_p, has_m = seen[:, :1], seen[:, 1:4], seen[:, 4:]
        # Central differences where both neighbours were observed, one-sided ones at the
        # edge of the observed region.
        grad = (
            torch.where(
                has_p & has_m,
                (plus - minus) / 2,
                torch.where(has_p & has_c, plus - centre, torch.where(has_m & has_c, centre - minus, 0.0)),
            )
            / h
        )
        norm = grad.norm(dim=1, keepdim=True)
        ok = norm[:, 0] > 1e-9
        return grad / norm.clamp_min(1e-12), ok

    def _normals(self, points, fallback):
        grad, ok = self.gradient(points)
        normals = torch.where(ok[:, None], grad, fallback)
        # Face the ray origin.
        return torch.where(((normals * fallback).sum(dim=1, keepdim=True) < 0), -normals, normals)

    @torch.inference_mode()
    def trace(self, origins, dirs, *, t_min=0.05, t_max=40.0, step=None, max_samples=4_000_000):
        """First surface along unit rays [N, 3] from origins [N, 3] (or [3])."""
        dirs = F.normalize(dirs.to(self.volume.dtype), dim=-1)
        n = dirs.shape[0]
        origins = torch.as_tensor(origins, dtype=dirs.dtype, device=dirs.device).expand(n, 3)
        step = self.voxel if step is None else float(step)
        steps = max(2, int(np.ceil((t_max - t_min) / step)) + 1)
        ts = t_min + step * torch.arange(steps, device=dirs.device, dtype=dirs.dtype)
        t_hit = torch.full((n,), float("inf"), device=dirs.device, dtype=dirs.dtype)
        chunk = max(1, max_samples // steps)
        for a in range(0, n, chunk):
            o, d = origins[a : a + chunk], dirs[a : a + chunk]
            points = o[:, None] + d[:, None] * ts[None, :, None]
            # Only the three channels of the surface test are read while stepping.
            sdf, known = self._surface(self.sample(points, slice(0, 3)))
            # Unknown space counts as empty, so a crossing needs a known negative side.
            positive = ~known | (sdf > 0)
            cross = positive[:, :-1] & known[:, 1:] & (sdf[:, 1:] <= 0)
            any_cross = cross.any(dim=1)
            first = cross.float().argmax(dim=1)
            rows = torch.arange(len(first), device=first.device)
            s0, s1 = sdf[rows, first], sdf[rows, first + 1]
            k0 = known[rows, first]
            fraction = torch.where(k0, s0 / (s0 - s1).clamp_min(1e-12), 1.0).clamp(0, 1)
            t = ts[first] + step * fraction
            t_hit[a : a + chunk] = torch.where(any_cross, t, float("inf"))
        hit = torch.isfinite(t_hit)
        points = origins + dirs * torch.where(hit, t_hit, 0.0)[:, None]
        normals = -dirs.clone()
        emission = torch.zeros_like(dirs)
        if bool(hit.any()):
            p = points[hit]
            normals[hit] = self._normals(p, -dirs[hit])
            emission[hit] = self.fields(p)[2]
        return Hits(hit, t_hit, points, normals, emission)

    @torch.inference_mode()
    def raycast_view(self, c2w, k, hw, *, region=None, stride=1, t_max=40.0, depth_range=None):
        """The map seen from a camera (the KinectFusion model view) over a pixel region.

        Returns optical depth [h, w] (0 on a miss), normals [h, w, 3] in the camera's
        optical frame, emission [h, w, 3] and the hit mask, at the region's pixels taken
        every `stride` pixels (pixel centres). `depth_range` (near, far) in optical depth
        limits the search, e.g. to the band around a placed object; surfaces in front of
        `near` are then not seen.
        """
        h, w = hw
        y0, y1, x0, x1 = (0, h, 0, w) if region is None else region
        c2w = _matrix(c2w, self.device)
        k = _matrix(k, self.device)
        rows = torch.arange(y0, y1, stride, device=self.device, dtype=torch.float32) + 0.5
        cols = torch.arange(x0, x1, stride, device=self.device, dtype=torch.float32) + 0.5
        y, x = torch.meshgrid(rows, cols, indexing="ij")
        rays = torch.stack(((x - k[0, 2]) / k[0, 0], (y - k[1, 2]) / k[1, 1], torch.ones_like(x)), dim=-1)
        length = rays.norm(dim=-1)
        dirs_camera = rays / length[..., None]
        dirs = dirs_camera.reshape(-1, 3) @ c2w[:3, :3].T
        if depth_range is None:
            t_min, t_far = 0.05, t_max * float(length.max())
        else:
            t_min, t_far = float(depth_range[0]), float(depth_range[1]) * float(length.max())
        hits = self.trace(c2w[:3, 3], dirs, t_min=t_min, t_max=t_far)
        shape = y.shape
        depth = torch.where(hits.hit, hits.t, 0.0).reshape(shape) / length
        normals = (hits.normals @ c2w[:3, :3]).reshape(*shape, 3)
        return dict(
            depth=depth, normals=normals, emission=hits.emission.reshape(*shape, 3), hit=hits.hit.reshape(shape)
        )

    def extract_mesh(self):
        """Marching cubes over cells whose eight corners are all known."""
        from skimage import measure

        v = self.volume.detach().float().cpu().numpy()
        known = (v[S_KNOWN] > 0.5) & (v[S_WEIGHT] > 0)
        empty = Mesh(np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros((0, 3)), np.zeros((0, 3)))
        if min(known.shape) < 2 or not known.any():
            return empty
        sdf = np.where(known, v[S_WSDF] / np.maximum(v[S_WEIGHT], 1e-12), 4 * self.voxel).astype(np.float32)
        cells = np.ones_like(known)
        for dz in (0, 1):
            for dy in (0, 1):
                for dx in (0, 1):
                    cells[:-1, :-1, :-1] &= known[
                        dz : dz + known.shape[0] - 1, dy : dy + known.shape[1] - 1, dx : dx + known.shape[2] - 1
                    ]
        cells[-1], cells[:, -1], cells[:, :, -1] = False, False, False
        if not cells.any() or sdf[cells].min() > 0 or sdf[cells].max() < 0:
            return empty
        try:
            verts, faces, normals, _ = measure.marching_cubes(sdf, level=0.0, spacing=(self.voxel,) * 3, mask=cells)
        except (ValueError, RuntimeError):
            return empty
        origin = self.origin.detach().cpu().numpy().astype(np.float64)
        vertices = origin + 0.5 * self.voxel + verts[:, ::-1].astype(np.float64)
        points = torch.as_tensor(vertices, dtype=self.volume.dtype, device=self.device)
        grad, ok = self.gradient(points)
        fallback = torch.as_tensor(-normals[:, ::-1].copy(), dtype=grad.dtype, device=grad.device)
        normals = torch.where(ok[:, None], grad, fallback).cpu().numpy().astype(np.float64)
        emission = self.fields(points)[2].cpu().numpy().astype(np.float64)
        return Mesh(vertices, faces.astype(np.int64), normals, emission)


class FusedMap:
    """The map of one background video; `integrate` one clean frame at a time."""

    def __init__(
        self,
        origin,
        shape,
        voxel,
        *,
        noise=NoiseModel(),
        truncation=2.0,
        max_count=60.0,
        max_range=40.0,
        min_count=2.0,
        min_ratio=0.5,
        device="cpu",
        chunk=4_000_000,
    ):
        self.device = torch.device(device)
        self.origin = torch.as_tensor(np.asarray(origin, dtype=np.float64), dtype=torch.float32, device=self.device)
        nx, ny, nz = (int(s) for s in shape)
        if min(nx, ny, nz) < 1 or voxel <= 0:
            raise ValueError("Expected a positive grid shape and voxel size")
        self.shape = (nx, ny, nz)
        self.voxel = float(voxel)
        self.noise = noise
        self.truncation = float(truncation)
        # After max_count observations a voxel behaves like a running average, so the map
        # can still follow change at any depth.
        self.max_count = float(max_count)
        self.max_range = float(max_range)
        self.min_count, self.min_ratio = float(min_count), float(min_ratio)
        self.chunk = int(chunk)
        # Relative depth spread over 3 x 3 pixels above which the angle is not estimated;
        # the ground at the far end of a 720p picture spreads by about 1 % per pixel row.
        self.edge_jump = 0.12
        self.volume = torch.zeros(CHANNELS, nz, ny, nx, device=self.device)
        self.version = 0

    @classmethod
    def around_track(cls, c2w, k, hw, *, max_range=40.0, voxel=0.25, max_voxels=24_000_000, margin=1.0, **kwargs):
        """A volume that holds every frustum of the pose track up to max_range."""
        lo, hi = track_bounds(c2w, k, hw, max_range)
        lo, hi = lo - margin, hi + margin
        size = hi - lo
        count = np.prod(np.ceil(size / voxel))
        if count > max_voxels:
            voxel *= float((count / max_voxels) ** (1 / 3)) * 1.001
        shape = np.maximum(np.ceil(size / voxel).astype(int), 1)
        return cls(lo, shape, voxel, max_range=max_range, **kwargs)

    def snapshot(self):
        v = self.volume
        count = v[CONSISTENT] + v[INCONSISTENT]
        known = ((v[WEIGHT] > 0) & (count >= self.min_count) & (v[CONSISTENT] >= self.min_ratio * count)).float()
        derived = torch.cat(
            [(v[WSDF] * known)[None], (v[WEIGHT] * known)[None], known[None], v[EMISSION], v[EMISSION_WEIGHT][None]]
        )
        return MapSnapshot(derived, self.origin.clone(), self.voxel, self.version)

    @lru_cache_rays
    def _rays(self, k, hw):
        fx, fy, cx, cy = k
        h, w = hw
        rows = torch.arange(h, device=self.device, dtype=torch.float32) + 0.5
        cols = torch.arange(w, device=self.device, dtype=torch.float32) + 0.5
        y, x = torch.meshgrid((rows - cy) / fy, (cols - cx) / fx, indexing="ij")
        return torch.stack((x, y, torch.ones_like(x)), dim=-1)

    def _facing(self, depth, k):
        """|cos| between the surface (normal from neighbouring depths) and the view ray."""
        rays = self._rays((float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])), tuple(depth.shape))
        points = rays * depth[..., None]
        pad = F.pad(points.permute(2, 0, 1)[None], (1, 1, 1, 1), mode="replicate")[0].permute(1, 2, 0)
        dx = pad[1:-1, 2:] - pad[1:-1, :-2]
        dy = pad[2:, 1:-1] - pad[:-2, 1:-1]
        normal = F.normalize(torch.cross(dx, dy, dim=-1), dim=-1)
        cosine = (normal * F.normalize(rays, dim=-1)).sum(dim=-1).abs()
        # Across a depth edge the neighbours belong to different surfaces: no angle there.
        d = depth[None, None]
        spread = (F.max_pool2d(d, 3, 1, 1) + F.max_pool2d(-d, 3, 1, 1))[0, 0]
        continuous = spread <= self.edge_jump * depth
        return torch.where(torch.isfinite(cosine) & continuous, cosine, 1.0)

    def _frustum_box(self, c2w, k, hw):
        """Voxel index box (lo, hi) per axis that holds the camera's frustum up to max_range."""
        lo, hi = track_bounds(c2w.double().cpu().numpy()[None], k.double().cpu().numpy(), hw, self.max_range, 0.05)
        origin = self.origin.double().cpu().numpy()
        shape = np.array(self.shape)
        a = np.clip(np.floor((lo - origin) / self.voxel).astype(int), 0, shape)
        b = np.clip(np.ceil((hi - origin) / self.voxel).astype(int) + 1, 0, shape)
        return a, b

    def _voxel_centres(self, start, stop, box=None):
        nx, ny, nz = self.shape
        (x0, y0, z0), (x1, y1, z1) = box if box is not None else ((0, 0, 0), (nx, ny, nz))
        sx, sy = x1 - x0, y1 - y0
        local = torch.arange(start, stop, device=self.device)
        ix, iy, iz = x0 + local % sx, y0 + (local // sx) % sy, z0 + local // (sx * sy)
        index = (iz * ny + iy) * nx + ix
        return index, self.origin + self.voxel * (torch.stack((ix, iy, iz), dim=-1).float() + 0.5)

    @torch.inference_mode()
    def integrate(self, depth, c2w, k, *, emission=None, exclude=None, sky=None):
        """Fuse one clean frame: optical depth [H, W] (m), its pose and intrinsics.

        `emission` [H, W, 3] is the frame's linear radiance, `exclude` [H, W] marks pixels
        to ignore (moving objects), `sky` [H, W] marks rays that hit nothing within range.
        """
        depth = torch.as_tensor(depth, dtype=torch.float32, device=self.device)
        h, w = depth.shape
        c2w = _matrix(c2w, self.device)
        k = _matrix(k, self.device)
        rotation, position = c2w[:3, :3], c2w[:3, 3]
        valid = torch.isfinite(depth) & (depth > 0)
        if exclude is not None:
            valid &= ~torch.as_tensor(exclude, device=self.device, dtype=torch.bool)
        free_ray = valid & (depth > self.max_range)
        if sky is not None:
            free_ray |= torch.as_tensor(sky, device=self.device, dtype=torch.bool)
            if exclude is not None:
                free_ray &= ~torch.as_tensor(exclude, device=self.device, dtype=torch.bool)
        surface_ray = valid & ~free_ray
        clean_depth = torch.where(valid, depth, 0.0).clamp_min(1e-3)
        sigma = self.noise.pixel_sigma(clean_depth)
        # The band must hold two voxels across the surface, also where it is seen at a
        # grazing angle (the ground far away), or its zero crossing is lost between voxels.
        across = (2 * self.voxel / self._facing(clean_depth, k.double().cpu().numpy()).clamp_min(0.1)).reshape(-1)
        reference = float(self.noise.sigma(torch.tensor(1.0)))
        flat_depth, flat_sigma = depth.reshape(-1), sigma.reshape(-1)
        flat_surface, flat_free = surface_ray.reshape(-1), free_ray.reshape(-1)
        if emission is not None:
            emission = torch.as_tensor(emission, dtype=torch.float32, device=self.device).reshape(-1, 3)
            luma = emission.new_tensor((0.2126, 0.7152, 0.0722))
        volume = self.volume.view(CHANNELS, -1)
        box = self._frustum_box(c2w, k, (h, w))
        total = int(np.prod(np.maximum(box[1] - box[0], 0)))
        stats = dict(band=0, free=0, emission=0, visited=total)
        for start in range(0, total, self.chunk):
            index, centres = self._voxel_centres(start, min(total, start + self.chunk), box)
            camera = (centres - position) @ rotation
            z = camera[:, 2]
            u = k[0, 0] * camera[:, 0] / z.clamp_min(1e-6) + k[0, 2]
            v = k[1, 1] * camera[:, 1] / z.clamp_min(1e-6) + k[1, 2]
            inside = (z > 0.05) & (z <= self.max_range) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
            if not bool(inside.any()):
                continue
            pick = inside.nonzero()[:, 0]
            pixel = v[pick].long() * w + u[pick].long()
            index, z = index[pick], z[pick]
            surface, free = flat_surface[pixel], flat_free[pixel]
            sdf = flat_depth[pixel] - z
            s = flat_sigma[pixel]
            tau = torch.maximum(self.truncation * s, across[pixel])
            band = surface & (sdf.abs() <= tau)
            seen_through = (free | (surface & (sdf > tau))) & (volume[WEIGHT, index] > 0)
            if bool(seen_through.any()):
                volume[INCONSISTENT, index[seen_through]] += 1
                stats["free"] += int(seen_through.sum())
            if not bool(band.any()):
                continue
            vi, sb, tb, zb = index[band], s[band], tau[band], z[band]
            observed = torch.minimum(torch.maximum(sdf[band], -tb), tb)
            w_old = volume[WEIGHT, vi]
            mean = volume[WSDF, vi] / w_old.clamp_min(1e-12)
            # Agreement within the noise, but never tighter than two voxels across the
            # surface: depth steps of the source (8-bit video: 0.39 m) or a grazing view
            # must not mark a true surface as inconsistent.
            # The test uses the spread of the prediction, observation and current mean
            # together: a voxel seen once from far away has a wide mean, so a close view
            # agrees with it and, by its larger weight, takes it over.
            spread = torch.sqrt(sb**2 + reference**2 / w_old.clamp_min(1e-12))
            tolerance = torch.maximum(2 * spread, across[pixel[band]])
            consistent = (w_old <= 0) | ((observed - mean).abs() <= tolerance)
            weight = (reference / sb) ** 2 * torch.where(consistent, 1.0, 0.2)
            volume[WSDF, vi] += weight * observed
            volume[WEIGHT, vi] += weight
            volume[CONSISTENT, vi] += consistent.float()
            volume[INCONSISTENT, vi] += (~consistent).float()
            stats["band"] += int(band.sum())
            if emission is not None:
                # The whole band takes the pixel's radiance, weighted toward the surface;
                # queries read emission only where the signed distance crosses zero.
                ve, pe = vi, pixel[band]
                if ve.numel():
                    seen = emission[pe]
                    we_old = volume[EMISSION_WEIGHT, ve]
                    mean_e = volume[EMISSION, ve].T / we_old.clamp_min(1e-12)[:, None]
                    lum, lum_mean = seen @ luma, mean_e @ luma
                    gate = (we_old <= 0) | ((lum <= 4 * lum_mean + 1e-6) & (4 * lum + 1e-6 >= lum_mean))
                    close = torch.exp(-0.5 * (observed / (0.5 * tb)) ** 2)
                    we = (reference / sb) ** 2 * close * gate.float()
                    volume[EMISSION, ve] += (seen * we[:, None]).T
                    volume[EMISSION_WEIGHT, ve] += we
                    stats["emission"] += int(gate.sum())
            self._cap(vi)
            if bool(seen_through.any()):
                self._cap(index[seen_through])
        self.version += 1
        return stats

    def _cap(self, index):
        volume = self.volume.view(CHANNELS, -1)
        count = volume[CONSISTENT, index] + volume[INCONSISTENT, index]
        over = count > self.max_count
        if bool(over.any()):
            capped = index[over]
            volume[:, capped] *= (self.max_count / count[over])[None]
