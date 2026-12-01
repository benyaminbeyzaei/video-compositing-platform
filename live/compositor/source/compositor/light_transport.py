"""Light at the inserted object, gathered from the scene map, and its one-way shadow.

The object is the card the overlay already draws: canvas pixel (px, py) is the object
point b = (s (px - ax), s (py - ay), 1) (s the canvas size factor, (ax, ay) its foot
anchor), which lands on output pixel C b. Lifted into 3D the card is {lam K^-1 C b},
one plane through the foot, so every point of it projects exactly onto the object's
pixels; lam puts the foot at its depth.

Probes on the card cast the 32 x 64 directions of the HDR layout into the map: a hit
reads the map's emission (the observed radiance of that surface), a miss reads the
distant environment. Nothing here writes to the map: the object's light comes from
the clean background only, and its shadow changes only the displayed background.
"""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from . import lighting_head, shadows


ENV = lighting_head.ENV
LUMA = (0.2126, 0.7152, 0.0722)


def _matrix(m, device, dtype=torch.float32):
    return torch.as_tensor(np.asarray(m, dtype=np.float64), dtype=dtype, device=device)


def env_directions(device):
    """Optical unit directions [32, 64, 3] of the HDR texel centres and their solid angles."""
    h, w = ENV
    rays = torch.from_numpy(lighting_head.rays(ENV).copy()).to(device) * torch.tensor([1.0, -1.0, -1.0], device=device)
    theta = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) * torch.pi / h
    solid = (torch.sin(theta) * (torch.pi / h) * (2 * torch.pi / w))[:, None].expand(h, w)
    return rays.float(), solid.contiguous()


@dataclass(frozen=True)
class ObjectProxy:
    """The placed cut-out as the plane it is drawn on, in world coordinates."""

    origin: torch.Tensor  # [3] world point of the foot (object point (0, 0))
    axes: torch.Tensor  # [3, 2] world vectors per object unit along x and y
    normal: torch.Tensor  # [3] unit, facing the camera
    alpha: torch.Tensor  # [ah, aw] canvas alpha before occlusion
    anchor: tuple
    size_factor: float
    camera: torch.Tensor  # [3] world camera centre

    @classmethod
    def from_placement(cls, alpha, anchor, size_factor, C, k, c2w, foot_depth):
        alpha = torch.as_tensor(alpha, dtype=torch.float32)
        device = alpha.device
        basis = np.linalg.inv(np.asarray(k, dtype=np.float64)) @ np.asarray(C, dtype=np.float64)
        if basis[2, 2] <= 0 or foot_depth <= 0:
            raise ValueError("The foot must lie in front of the camera")
        basis = basis * (foot_depth / basis[2, 2])
        c2w = np.asarray(c2w, dtype=np.float64)
        rotation, position = c2w[:3, :3], c2w[:3, 3]
        origin = rotation @ basis[:, 2] + position
        axes = rotation @ basis[:, :2]
        normal = np.cross(axes[:, 0], axes[:, 1])
        normal /= np.linalg.norm(normal)
        if normal @ (position - origin) < 0:
            normal = -normal
        return cls(
            _matrix(origin, device),
            _matrix(axes, device),
            _matrix(normal, device),
            alpha,
            (float(anchor[0]), float(anchor[1])),
            float(size_factor),
            _matrix(position, device),
        )

    def point(self, px, py):
        """World points of canvas coordinates (tensors of one shape) -> [..., 3]."""
        s = self.size_factor
        bx, by = s * (px - self.anchor[0]), s * (py - self.anchor[1])
        return self.origin + bx[..., None] * self.axes[:, 0] + by[..., None] * self.axes[:, 1]

    def _canvas(self, points):
        q = points - self.origin
        frame = torch.stack((self.axes[:, 0], self.axes[:, 1], self.normal), dim=1)
        b = q @ torch.linalg.inv(frame).T
        s = self.size_factor
        return self.anchor[0] + b[..., 0] / s, self.anchor[1] + b[..., 1] / s

    def opacity(self, origins, dirs, t_max=None):
        """Alpha of the card where rays [N, 3] from origins [N, 3] cross it (0 if they do not)."""
        origins = torch.as_tensor(origins, dtype=self.normal.dtype, device=self.normal.device)
        dirs = torch.as_tensor(dirs, dtype=self.normal.dtype, device=self.normal.device)
        denom = dirs @ self.normal
        t = ((self.origin - origins) @ self.normal) / torch.where(denom.abs() > 1e-9, denom, 1e-9)
        valid = (denom.abs() > 1e-9) & (t > 1e-4)
        if t_max is not None:
            valid &= t < t_max
        px, py = self._canvas(origins + dirs * t.clamp_min(0)[:, None])
        ah, aw = self.alpha.shape
        grid = torch.stack((2 * px / aw - 1, 2 * py / ah - 1), dim=-1).reshape(1, 1, -1, 2)
        a = F.grid_sample(
            self.alpha[None, None],
            grid.to(self.alpha.dtype),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )[0, 0, 0]
        return torch.where(valid, a, 0.0)

    def box(self, threshold=0.5):
        """Canvas box (x0, y0, x1, y1) of the opaque part."""
        rows, cols = (self.alpha > threshold).nonzero(as_tuple=True)
        if not rows.numel():
            return None
        return float(cols.min()), float(rows.min()), float(cols.max()) + 1, float(rows.max()) + 1

    def probe_grid(self, rows=2, cols=2, lift=0.05):
        """Probe points on a rows x cols grid over the opaque box, lifted toward the camera.

        Returns world points [rows * cols, 3] and their canvas coordinates [rows * cols, 2],
        row-major from the top-left.
        """
        box = self.box()
        if box is None:
            return None, None
        x0, y0, x1, y1 = box
        xs = x0 + (x1 - x0) * (torch.arange(cols, device=self.alpha.device) + 0.5) / cols
        ys = y0 + (y1 - y0) * (torch.arange(rows, device=self.alpha.device) + 0.5) / rows
        py, px = torch.meshgrid(ys, xs, indexing="ij")
        canvas = torch.stack((px.reshape(-1), py.reshape(-1)), dim=-1)
        points = self.point(canvas[:, 0], canvas[:, 1]) + lift * self.normal
        return points, canvas


@torch.inference_mode()
def foot_depth(snapshot, C, k, c2w, fallback=None, t_max=40.0):
    """Optical depth where the foot pixel's ray meets the map, else `fallback`."""
    device = snapshot.device
    foot = np.asarray(C, dtype=np.float64)[:, 2]
    ray = np.linalg.inv(np.asarray(k, dtype=np.float64)) @ (foot / foot[2])
    unit = ray / np.linalg.norm(ray)
    c2w = np.asarray(c2w, dtype=np.float64)
    hits = snapshot.trace(_matrix(c2w[:3, 3], device), _matrix(c2w[:3, :3] @ unit, device)[None], t_max=t_max)
    if bool(hits.hit[0]):
        return float(hits.t[0]) * float(unit[2])
    return fallback


@dataclass(frozen=True)
class Probes:
    radiance: torch.Tensor  # [P, 32, 64, 3] in the HDR layout of the current camera
    hit: torch.Tensor  # [P, 32, 64] the ray found a surface of the map
    points: torch.Tensor  # [P, 32, 64, 3] world hit points (origin + t dir on a hit)
    origins: torch.Tensor  # [P, 3]
    dirs: torch.Tensor  # [32, 64, 3] world unit directions of the texels
    solid: torch.Tensor  # [32, 64] steradians
    canvas: torch.Tensor  # [P, 2] canvas coordinates of the probes


@torch.inference_mode()
def gather(snapshot, points, canvas, c2w, env, *, t_max=40.0):
    """Radiance arriving at probe points [P, 3] from the map, the env [32, 64, 3] elsewhere.

    `env` is in the HDR layout of the camera c2w (gain-matched, e.g. emission.Emission.env).
    """
    device = snapshot.device
    optical, solid = env_directions(device)
    rotation = _matrix(c2w, device)[:3, :3]
    dirs = optical @ rotation.T
    env = torch.as_tensor(env, dtype=torch.float32, device=device)
    p = points.shape[0]
    flat = dirs.reshape(1, -1, 3).expand(p, -1, -1).reshape(-1, 3)
    origins = points[:, None].expand(-1, ENV[0] * ENV[1], -1).reshape(-1, 3)
    hits = snapshot.trace(origins, flat, t_max=t_max)
    radiance = torch.where(hits.hit[:, None], hits.emission, env.reshape(1, -1, 3).expand(p, -1, -1).reshape(-1, 3))
    shape = (p, *ENV)
    return Probes(
        radiance.reshape(*shape, 3),
        hits.hit.reshape(shape),
        hits.points.reshape(*shape, 3),
        points,
        dirs,
        solid,
        canvas,
    )


def grid_weights(px, py, canvas, rows, cols):
    """Bilinear weights [rows * cols, ...] of canvas points over a row-major probe grid."""
    xs = canvas[:cols, 0]
    ys = canvas[::cols, 1]

    def axis(value, knots):
        n = knots.numel()
        if n == 1:
            return torch.ones((1, *value.shape), device=value.device)
        step = (knots[-1] - knots[0]) / (n - 1)
        f = ((value - knots[0]) / step).clamp(0, n - 1)
        low = f.floor().clamp(max=n - 2)
        frac = f - low
        index = torch.arange(n, device=value.device).view(-1, *([1] * value.dim()))
        return (index == low.long()) * (1 - frac) + (index == low.long() + 1) * frac

    wx, wy = axis(px, xs), axis(py, ys)
    return (wy[:, None] * wx[None]).reshape(rows * cols, *px.shape)


def shade(shader, normal, material, base, view, probes, weights):
    """Linear radiance of the object region lit by the probes (relighting.Shader math)."""
    lit = 0.0
    for radiance, weight in zip(probes.radiance, weights):
        diffuse, glossy = shader._environment(radiance)
        lit = lit + weight[..., None] * shader._shade(normal, material, base, view, diffuse, glossy)
    return lit


def energy_gain(shader, radiance, normals, materials, observed, view, *, min_count=32, bounds=(0.125, 8.0)):
    """How much more light reaches the object's surroundings than the probe accounts for.

    Background surfaces next to the object are lit by the same probe radiance [32, 64, 3]
    (with their normals [N, 3], materials [N, 6] and view vectors [N, 3]) and compared
    with their observed radiance [N, 3]: the median luminance ratio. Light the camera
    never saw (a key light out of view) shows up here as surfaces brighter than the
    probe can explain. Returns (gain, receivers used); gain 1 when too few.
    """
    if normals.shape[0] < min_count:
        return 1.0, int(normals.shape[0])
    from .overlay import srgb_to_linear

    diffuse, glossy = shader._environment(radiance)
    params, rgb = materials.split(3, dim=-1)
    predicted = shader._shade(normals[None], params[None], srgb_to_linear(rgb)[None], view[None], diffuse, glossy)[0]
    luma = predicted.new_tensor(LUMA)
    lit, seen = predicted @ luma, observed @ luma
    ok = (lit > 1e-4) & (seen > 1e-3) & torch.isfinite(seen)
    if int(ok.sum()) < min_count:
        return 1.0, int(ok.sum())
    return float((seen[ok] / lit[ok]).median().clamp(*bounds)), int(ok.sum())


@dataclass(frozen=True)
class Light:
    irradiance: torch.Tensor  # [3] at normal incidence, at the probe
    direction: torch.Tensor  # [3] world unit toward the light (from the probe)
    position: torch.Tensor | None  # [S, 3] world sample points of a near light, else None
    distance: float  # from the probe, for a near light


@dataclass(frozen=True)
class SoftLights:
    """The probe's remaining direction bins, as directional lights."""

    directions: torch.Tensor  # [B, 3] world unit
    irradiance: torch.Tensor  # [B, 3]

    def __len__(self):
        return self.directions.shape[0]


def lights(probes, keys=2, bin=4, near_share=0.5, samples=4, key_share=0.1, up=None):
    """Direction bins of the foot probe; the strongest `keys` become key lights.

    A key light must carry at least `key_share` of the probe's energy and, when `up` is
    given, come from above the horizon (light from below, the ground's bounce, only
    adds to the soft term). A key bin whose rays mostly hit the map is a near light with
    sample points at the brightest hits; one that misses stays directional (the sun).
    """
    # The bottom row of probes stands for the light near the ground.
    foot = probes.canvas[:, 1] >= probes.canvas[:, 1].max() - 1e-6
    radiance = probes.radiance[foot].mean(dim=0)
    hit = probes.hit[foot].float().mean(dim=0) > 0.5
    points = probes.points[foot.nonzero()[0, 0]]
    origin = probes.origins[foot].mean(dim=0)
    h, w = ENV
    luma = radiance.new_tensor(LUMA)
    energy = radiance * probes.solid[..., None]
    lum = energy @ luma
    shape = (h // bin, bin, w // bin, bin)
    bins_energy = energy.reshape(*shape, 3).sum(dim=(1, 3)).reshape(-1, 3)
    bins_lum = lum.reshape(shape).sum(dim=(1, 3)).reshape(-1)
    vectors = (probes.dirs * lum[..., None]).reshape(*shape, 3).sum(dim=(1, 3)).reshape(-1, 3)
    directions = F.normalize(vectors, dim=-1)
    share = (hit.float() * lum).reshape(shape).sum(dim=(1, 3)).reshape(-1) / bins_lum.clamp_min(1e-12)
    eligible = bins_lum >= key_share * bins_lum.sum().clamp_min(1e-12)
    if up is not None:
        eligible &= directions @ up > 0
    ranked = torch.argsort(torch.where(eligible, bins_lum, -1.0), descending=True)[:keys]
    chosen = ranked[eligible[ranked]].tolist()
    key = []
    for b in chosen:
        if float(share[b]) > near_share:
            i, j = divmod(b, w // bin)
            cell = (slice(i * bin, (i + 1) * bin), slice(j * bin, (j + 1) * bin))
            cell_lum, cell_hit, cell_points = lum[cell].reshape(-1), hit[cell].reshape(-1), points[cell].reshape(-1, 3)
            best = torch.argsort(torch.where(cell_hit, cell_lum, -1.0), descending=True)[:samples]
            position = cell_points[best[cell_hit[best]]]
            key.append(Light(bins_energy[b], directions[b], position, float((position - origin).norm(dim=1).mean())))
        else:
            key.append(Light(bins_energy[b], directions[b], None, 0.0))
    rest = torch.ones_like(bins_lum, dtype=torch.bool)
    rest[chosen] = False
    rest &= bins_lum > 0
    return key, SoftLights(directions[rest], bins_energy[rest])


def _incident(light, points, normals):
    """Irradiance [N, 3] a light gives at receivers, and its sample directions [S, N, 3]."""
    if light.position is None:
        cosine = (normals @ light.direction).clamp_min(0)
        return cosine[:, None] * light.irradiance, light.direction.expand(1, *points.shape), None
    offsets = light.position[:, None] - points[None]
    distance = offsets.norm(dim=-1).clamp_min(1e-3)
    dirs = offsets / distance[..., None]
    cosine = (dirs * normals[None]).sum(dim=-1).clamp_min(0)
    # Intensity of the near light toward the probe, spread over its samples.
    scale = (light.distance**2) * cosine / distance**2
    return scale.mean(dim=0)[:, None] * light.irradiance, dirs, distance


def _blocked(proxy, light, points, dirs, distance):
    if distance is None:
        return proxy.opacity(points, dirs[0].expand_as(points))
    s = dirs.shape[0]
    a = proxy.opacity(points.repeat(s, 1), dirs.reshape(-1, 3), t_max=distance.reshape(-1))
    return a.reshape(s, -1).mean(dim=0)


def _visible(snapshot, light, points, normals, dirs, distance, t_max):
    origin = points + normals * (2 * snapshot.voxel)
    if distance is None:
        return (~snapshot.trace(origin, dirs[0].expand_as(points), t_max=t_max).hit).float()
    s = dirs.shape[0]
    hits = snapshot.trace(origin.repeat(s, 1), dirs.reshape(-1, 3), t_max=float(distance.max()))
    free = (~hits.hit) | (hits.t >= distance.reshape(-1) - 2 * snapshot.voxel)
    return free.float().reshape(s, -1).mean(dim=0)


def _resize(x, size):
    return F.interpolate(x.permute(2, 0, 1)[None], size=size, mode="bilinear", align_corners=False)[0].permute(1, 2, 0)


def _receivers(snapshot, c2w, k, hw, region, stride, depth_range):
    view = snapshot.raycast_view(c2w, k, hw, region=region, stride=stride, depth_range=depth_range)
    y0, y1, x0, x1 = region
    device = snapshot.device
    k = _matrix(k, device)
    c2w = _matrix(c2w, device)
    rows = torch.arange(y0, y1, stride, device=device, dtype=torch.float32) + 0.5
    cols = torch.arange(x0, x1, stride, device=device, dtype=torch.float32) + 0.5
    y, x = torch.meshgrid(rows, cols, indexing="ij")
    rays = torch.stack(((x - k[0, 2]) / k[0, 0], (y - k[1, 2]) / k[1, 1], torch.ones_like(x)), dim=-1)
    camera = rays * view["depth"][..., None]
    points = camera.reshape(-1, 3) @ c2w[:3, :3].T + c2w[:3, 3]
    normals = view["normals"].reshape(-1, 3) @ c2w[:3, :3].T
    return points, normals, view["hit"].reshape(-1), view["depth"].shape


def shadow_region(proxy, key, snapshot, c2w, k, hw, *, margin=0.35, t_max=40.0):
    """Screen box (y0, y1, x0, x1) that holds the card's shadow for the key lights."""
    device = snapshot.device
    box = proxy.box()
    if box is None:
        return None
    x0, y0, x1, y1 = box
    corners = proxy.point(torch.tensor([x0, x1, x1, x0], device=device), torch.tensor([y0, y0, y1, y1], device=device))
    height = float((corners[3] - corners[0]).norm())
    points = [corners]
    for light in key:
        if light.position is None:
            away = -light.direction.expand(4, 3)
        else:
            away = F.normalize(corners - light.position.mean(dim=0), dim=1)
        hits = snapshot.trace(corners, away, t_max=t_max)
        points.append(torch.where(hits.hit[:, None], hits.points, corners + away * 2 * height))
    points = torch.cat(points)
    # Ground around the foot for the soft term, along the card and across it.
    across = F.normalize(proxy.axes[:, 0], dim=0)
    ring = torch.stack([proxy.origin + margin * height * v for v in (across, -across, proxy.normal, -proxy.normal)])
    points = torch.cat([points, ring])
    c2w = _matrix(c2w, device)
    camera = (points - c2w[:3, 3]) @ c2w[:3, :3]
    front = camera[:, 2] > 0.05
    if not bool(front.any()):
        return None
    k = _matrix(k, device)
    uv = camera[front, :2] / camera[front, 2:] * torch.stack((k[0, 0], k[1, 1])) + torch.stack((k[0, 2], k[1, 2]))
    h, w = hw
    lo = uv.min(dim=0).values - 4
    hi = uv.max(dim=0).values + 4
    xa, ya = int(lo[0].clamp(0, w)), int(lo[1].clamp(0, h))
    xb, yb = int(hi[0].clamp(0, w)), int(hi[1].clamp(0, h))
    if xb <= xa or yb <= ya:
        return None
    return ya, yb, xa, xb


@torch.inference_mode()
def cast_on_map(
    snapshot,
    proxy,
    probes,
    c2w,
    k,
    hw,
    *,
    keys=2,
    key_stride=2,
    soft_stride=8,
    band=15.0,
    t_max=40.0,
    visibility_range=20.0,
):
    """One-way shadow of the card on every surface of the map seen by camera c2w.

    Gain S = 1 - sum(E beta V) / sum(E V) per channel over the probe's lights, with E a
    light's irradiance at the receiver, beta the card's opacity toward it and V the
    map's own visibility toward key lights (a spot already in the scene's shadow is not
    darkened again). Returns shadows.Shadow (region, gain) or None.
    """
    up = -F.normalize(proxy.axes[:, 1], dim=0)
    key, soft = lights(probes, keys=keys, up=up)
    region = shadow_region(proxy, key, snapshot, c2w, k, hw, t_max=t_max)
    if region is None:
        return None
    foot_depth = float(((proxy.origin - _matrix(c2w, snapshot.device)[:3, 3]) @ _matrix(c2w, snapshot.device)[:3, 2]))
    depth_range = (max(0.05, foot_depth - band), foot_depth + band)
    y0, y1, x0, x1 = region
    size = (y1 - y0, x1 - x0)
    numerator = denominator = None

    def accumulate(stride, chosen, use_visibility):
        if not chosen:
            return None
        points, normals, hit, shape = _receivers(snapshot, c2w, k, hw, region, stride, depth_range)
        blocked = torch.zeros(points.shape[0], 3, device=points.device)
        total = torch.zeros_like(blocked)
        for light in chosen:
            incident, dirs, distance = _incident(light, points, normals)
            beta = _blocked(proxy, light, points, dirs, distance)
            if use_visibility:
                # Visibility changes the gain only where the card blocks this light.
                need = (beta > 1e-3) & hit
                if bool(need.any()):
                    visible = torch.ones_like(beta)
                    sub_dirs = dirs[:, need]
                    sub_distance = None if distance is None else distance[:, need]
                    visible[need] = _visible(
                        snapshot, light, points[need], normals[need], sub_dirs, sub_distance, visibility_range
                    )
                    incident = incident * visible[:, None]
            blocked += incident * beta[:, None]
            total += incident
        blocked *= hit[:, None]
        total *= hit[:, None]
        return blocked.reshape(*shape, 3), total.reshape(*shape, 3)

    def accumulate_soft(stride, chosen):
        # All directional soft bins at once: one opacity read for every (bin, receiver).
        if not len(chosen):
            return None
        points, normals, hit, shape = _receivers(snapshot, c2w, k, hw, region, stride, depth_range)
        dirs, irradiance = chosen.directions, chosen.irradiance
        cosine = (normals @ dirs.T).clamp_min(0) * hit[:, None]
        n, m = points.shape[0], dirs.shape[0]
        beta = proxy.opacity(points.repeat(m, 1), dirs.repeat_interleave(n, dim=0)).reshape(m, n).T
        return (((cosine * beta) @ irradiance).reshape(*shape, 3), (cosine @ irradiance).reshape(*shape, 3))

    for stride, chosen, use_visibility in ((key_stride, key, True), (soft_stride, soft, False)):
        result = accumulate(stride, chosen, use_visibility) if use_visibility else accumulate_soft(stride, chosen)
        if result is None:
            continue
        b, t = (_resize(x, size) for x in result)
        numerator = b if numerator is None else numerator + b
        denominator = t if denominator is None else denominator + t
    if numerator is None:
        return None
    gain = (1 - numerator / denominator.clamp_min(1e-9)).clamp(0, 1)
    gain = torch.where(denominator > 1e-9, gain, 1.0)
    if not bool((gain < 1 - 1e-4).any()):
        return None
    return shadows.Shadow(region, gain)
