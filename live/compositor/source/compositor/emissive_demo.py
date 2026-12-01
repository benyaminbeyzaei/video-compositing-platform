"""Four-panel demo of the emissive map lighting on the Blender and CARLA comparison clips.

Panels: ground truth | the fused map seen from the camera (its mesh, with the object's
card and probes drawn in) | the estimate (object lit by probes gathered from the map,
one-way shadow on every surface the map holds) | |estimate - ground truth|.

Run-time inputs are what the compositor has: the clean background, the object pasted at
its placement with its matte (supplied by the comparison suite, as in
diffuse.compare_relighting) and the camera's intrinsics and poses. Every scene quantity
comes from the 1x1 V-JEPA heads on the clean background; the object's normals and
materials from the same heads on the paste. The ground truth is read for the first and
last panels only.

    python -m compositor.emissive_demo blender --out data/heads/shared/demos/emissive_map_20261127
    python -m compositor.emissive_demo carla --view-index 0 --out data/heads/shared/demos/emissive_map_20261127
"""

import argparse
from contextlib import ExitStack, closing
import json
from math import atan, degrees, radians, tan
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from . import camhead, emission as E, light_transport as LT, overlay, relighting, shared_heads
from .scene_map import FusedMap
from .stream import HEAD_ROOT
from .video import Writer, write_png

SIZE = (1280, 720)
PANEL = (640, 360)
LABEL = 30
EVALUATION = Path("data/heads/shared/tests/diffuse_checkpoints_eval_20261125")
EXTERNAL = Path("data/heads/shared/tests/diffuse_external_720p_20261125")
ERROR_RANGE = 48.0


class MapCompositor:
    """Scene side on clean frames (heads, emission, one map per video); object side per frame."""

    def __init__(
        self, k, c2w_track, device="cuda", *, pipeline=None, voxel=0.25, max_range=40.0, fuse_every=3, probes=(2, 2)
    ):
        self.device = torch.device(device)
        self.pipeline = (
            pipeline if pipeline is not None else shared_heads.Pipeline.single_frame_relight(HEAD_ROOT, device)
        )
        self.pipeline.prepare()
        self.object_history = self.pipeline.new_history()
        self.object_heads = tuple((n, h) for n, h in self.pipeline.heads.snapshot() if n == "geometry_materials")
        self.shader = relighting.Shader(self.device)
        self.k = np.asarray(k, np.float64)
        self.intrinsics = (self.k[0, 0], self.k[1, 1], self.k[0, 2], self.k[1, 2])
        self.fov = degrees(2 * atan(SIZE[0] / (2 * self.k[0, 0])))
        self.map = FusedMap.around_track(
            np.asarray(c2w_track), self.k, SIZE[::-1], max_range=max_range, voxel=voxel, device=self.device
        )
        self.fuse_every, self.probe_grid = fuse_every, probes
        self.count, self.gain, self.scene, self.plane = 0, None, None, None
        self.energy = []
        self.timing = {
            key: [] for key in ("scene_heads", "integrate", "object_heads", "probes", "shade", "shadow", "energy")
        }

    def _timed(self, key, fn):
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        self.timing[key].append(1000 * (time.perf_counter() - start))
        return out

    @torch.inference_mode()
    def scene_step(self, background, c2w):
        """One clean frame: heads, emission, and (every few frames) fusion into the map."""
        out = self._timed("scene_heads", lambda: self.pipeline.push(np.ascontiguousarray(background), self.fov))
        if self.plane is None:
            camera = camhead.camera(out["camera_parameters"][0].float().cpu().numpy(), *SIZE)
            self.plane = camera.basis()[0], camera.h
        frame = torch.from_numpy(np.ascontiguousarray(background)).to(self.device)
        light = E.estimate(frame, out["hdr"], self.k, materials=out["materials"], previous_gain=self.gain)
        self.gain = light.gain
        if self.count % self.fuse_every == 0:
            self._timed(
                "integrate",
                lambda: self.map.integrate(out["depth"][0, 0].float(), c2w, self.k, emission=light.radiance),
            )
        self.count += 1
        self.scene = light
        self.scene_outputs = out

    def _energy(self, probes, mask, box, stride=6):
        """Energy gain from background pixels around the object (clean-frame heads)."""
        y0, y1, x0, x1 = box
        size = max(y1 - y0, x1 - x0)
        h, w = SIZE[1], SIZE[0]
        ya, yb = max(0, y0 - size // 2), min(h, y1 + size // 2)
        xa, xb = max(0, x0 - size), min(w, x1 + size)
        rows = torch.arange(ya, yb, stride, device=self.device)
        cols = torch.arange(xa, xb, stride, device=self.device)
        yy, xx = torch.meshgrid(rows, cols, indexing="ij")
        keep = ~torch.from_numpy(mask).to(self.device)[yy, xx] & ~self.scene.clipped[yy, xx]
        out = self.scene_outputs
        normals = out["normals"][0].permute(1, 2, 0)[yy, xx][keep].float()
        materials = out["materials"][0].permute(1, 2, 0)[yy, xx][keep].float()
        observed = self.scene.radiance[yy, xx][keep]
        fx, fy, cx, cy = self.intrinsics
        px = (xx[keep].float() + 0.5 - cx) / fx
        py = (yy[keep].float() + 0.5 - cy) / fy
        # Surface to camera in the shader's right/up/back basis (as relighting._camera_vectors).
        view = torch.nn.functional.normalize(torch.stack((-px, py, torch.ones_like(px)), dim=-1), dim=-1)
        foot = probes.canvas[:, 1] >= probes.canvas[:, 1].max() - 1e-6
        radiance = probes.radiance[foot].mean(dim=0)
        return LT.energy_gain(self.shader, radiance, normals, materials, observed, view)

    def _plane_depth(self, C):
        down, height = self.plane
        foot = np.asarray(C, np.float64)[:, 2]
        ray = np.linalg.inv(self.k) @ (foot / foot[2])
        along = float(np.asarray(down) @ ray)
        return height / along if along > 1e-6 else None

    @torch.inference_mode()
    def compose(self, index, background, paste, mask, visible, c2w):
        """The estimate for one frame, plus what the mesh panel draws."""
        snapshot = self.map.snapshot()
        back = torch.from_numpy(np.ascontiguousarray(background)).to(self.device)
        rough = torch.from_numpy(np.ascontiguousarray(paste)).to(self.device)
        if not mask.any():
            return background.copy(), snapshot, None, None
        canvas = overlay.make_canvas(rough, torch.from_numpy(mask).to(self.device), soft=False, clean=0)
        C = canvas.home_matrix()
        foot = LT.foot_depth(snapshot, C, self.k, c2w, fallback=self._plane_depth(C))
        if foot is None:
            return paste.copy(), snapshot, None, None
        alpha = canvas.rgba[3]
        proxy = LT.ObjectProxy.from_placement(alpha, canvas.anchor, canvas.size_factor, C, self.k, c2w, foot)
        points, canvas_points = proxy.probe_grid(*self.probe_grid)
        if points is None:
            return paste.copy(), snapshot, None, None
        probes = self._timed("probes", lambda: LT.gather(snapshot, points, canvas_points, c2w, self.scene.env))
        shadow = self._timed("shadow", lambda: LT.cast_on_map(snapshot, proxy, probes, c2w, self.k, SIZE[::-1]))
        # Object side: its normals and materials from the heads on the paste.
        bundle = self.object_history.encode_window(index, [paste])
        estimates = self._timed(
            "object_heads",
            lambda: self.pipeline.heads.predict(
                bundle, np.ascontiguousarray(paste), self.fov, selection=self.object_heads
            ),
        )
        x, y = canvas.origin
        h, w = alpha.shape
        region = (slice(y, y + h), slice(x, x + w))
        normals = estimates["normals"][0].permute(1, 2, 0)[region].float()
        params, rgb = estimates["materials"][0].permute(1, 2, 0)[region].float().split(3, dim=-1)
        base = relighting.Shader._foreground_base(overlay.srgb_to_linear(rgb), canvas.rgba[:3], alpha)
        rows = torch.arange(y, y + h, device=self.device, dtype=torch.float32)
        cols = torch.arange(x, x + w, device=self.device, dtype=torch.float32)
        view = relighting._camera_vectors(rows, cols, self.intrinsics)
        py, px = torch.meshgrid(
            torch.arange(h, device=self.device) + 0.5, torch.arange(w, device=self.device) + 0.5, indexing="ij"
        )
        weights = LT.grid_weights(px.float(), py.float(), probes.canvas, *self.probe_grid)
        lit = self._timed("shade", lambda: LT.shade(self.shader, normals, params, base, view, probes, weights))
        gain, used = self._timed("energy", lambda: self._energy(probes, mask, (y, y + h, x, x + w)))
        self.energy.append((gain, used))
        lit = lit * gain
        foreground = lit / (1 + lit)
        backdrop = back.clone()
        if shadow is not None:
            sy0, sy1, sx0, sx1 = shadow.region
            linear = overlay.to_linear(back[sy0:sy1, sx0:sx1])
            reduced = linear * shadow.gain
            backdrop[sy0:sy1, sx0:sx1] = overlay.to_u8(reduced / (1 - linear + reduced).clamp_min(1e-6))
        cover = torch.from_numpy(visible).to(self.device)[region].float() * (alpha > 0).float()
        out = backdrop.clone()
        blended = overlay.to_linear(backdrop[region]).lerp(foreground, cover[..., None])
        out[region] = torch.where((cover > 0)[..., None], overlay.to_u8(blended), out[region])
        return out.cpu().numpy(), snapshot, proxy, probes


def mesh_panel(snapshot, c2w, k, proxy=None, probes=None, grid=0.5):
    """The map seen from the camera: shaded geometry with a 0.5 m grid, tinted by emission."""
    view = snapshot.raycast_view(c2w, k, SIZE[::-1], stride=2)
    hit = view["hit"].cpu().numpy()
    normals = view["normals"].cpu().numpy()
    depth = view["depth"].cpu().numpy()
    emission = view["emission"].cpu().numpy()
    h, w = hit.shape
    v, u = np.mgrid[:h, :w] * 2 + 0.5
    rays = np.stack(((u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], np.ones_like(u)), axis=-1)
    c2w = np.asarray(c2w, np.float64)
    world = (rays * depth[..., None]) @ c2w[:3, :3].T + c2w[:3, 3]
    light = np.array([-0.3, -0.6, -0.7]) / np.linalg.norm([-0.3, -0.6, -0.7])
    shade = 0.35 + 0.65 * np.abs(normals @ light)
    cell = np.floor(world / grid).astype(np.int64)
    lines = np.zeros_like(hit)
    lines[:, 1:] |= (cell[:, 1:] != cell[:, :-1]).any(axis=-1)
    lines[1:, :] |= (cell[1:, :] != cell[:-1, :]).any(axis=-1)
    fade = np.clip(1.2 - depth / 50, 0.5, 1.0)
    teal = np.array([60.0, 165.0, 180.0])
    tint = np.clip(emission / (1 + emission), 0, 1) ** (1 / 2.2) * 255
    colour = (0.7 * teal + 0.3 * tint) * (shade * fade * np.where(lines, 0.55, 1.0))[..., None]
    image = np.full((h, w, 3), (18, 22, 30), np.float64)
    image[hit] = colour[hit]
    image = np.clip(image, 0, 255).astype(np.uint8)
    if proxy is not None:
        box = proxy.box()
        x0, y0, x1, y1 = box
        corners = (
            proxy.point(
                torch.tensor([x0, x1, x1, x0], device=proxy.alpha.device),
                torch.tensor([y0, y0, y1, y1], device=proxy.alpha.device),
            )
            .cpu()
            .numpy()
        )
        pixels = _project(corners, c2w, k) / 2
        cv2.polylines(image, [np.round(pixels).astype(np.int32)], True, (255, 255, 255), 1, cv2.LINE_AA)
    if probes is not None:
        for p in _project(probes.origins.cpu().numpy(), c2w, k) / 2:
            cv2.circle(image, (int(round(p[0])), int(round(p[1]))), 3, (255, 210, 60), -1, cv2.LINE_AA)
    return image


def _project(points, c2w, k):
    w2c = np.linalg.inv(np.asarray(c2w, np.float64))
    camera = points @ w2c[:3, :3].T + w2c[:3, 3]
    pixels = camera @ np.asarray(k, np.float64).T
    return pixels[:, :2] / pixels[:, 2:]


def error_panel(estimate, truth, mask):
    error = np.abs(estimate.astype(np.float32) - truth.astype(np.float32)).mean(axis=-1)
    scaled = np.clip(error / ERROR_RANGE * 255, 0, 255).astype(np.uint8)
    coloured = cv2.applyColorMap(scaled, cv2.COLORMAP_INFERNO)[..., ::-1]
    return cv2.resize(coloured, PANEL, interpolation=cv2.INTER_AREA), error


def frame_panels(truth, mesh, estimate, error_image, labels):
    out = np.zeros((2 * (PANEL[1] + LABEL), 2 * PANEL[0], 3), np.uint8)
    tiles = (
        cv2.resize(truth, PANEL, interpolation=cv2.INTER_AREA),
        cv2.resize(mesh, PANEL, interpolation=cv2.INTER_NEAREST),
        cv2.resize(estimate, PANEL, interpolation=cv2.INTER_AREA),
        error_image,
    )
    for i, (tile, label) in enumerate(zip(tiles, labels)):
        r, c = divmod(i, 2)
        y, x = r * (PANEL[1] + LABEL), c * PANEL[0]
        out[y + LABEL : y + LABEL + PANEL[1], x : x + PANEL[0]] = tile
        cv2.putText(out, label, (x + 10, y + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
    return out


def blender_clips():
    from diffuse.compare_relighting import external_frames

    manifest = json.loads((EXTERNAL / "blender/manifest.json").read_text())
    for clip in manifest["clips"]:
        fx = SIZE[0] / (2 * tan(radians(clip["horizontal_fov_deg"]) / 2))
        k = np.array([[fx, 0.0, SIZE[0] / 2], [0.0, fx, SIZE[1] / 2], [0.0, 0.0, 1.0]])
        yield clip["id"], clip["fps"], k, None, lambda clip=clip: enumerate(external_frames(EXTERNAL / "blender", clip))


def carla_clip(view_index, seconds=3.0):
    from diffuse.compare_relighting import carla_frames
    from . import ground

    base = json.loads((EVALUATION / "source/prepared/manifest.json").read_text())
    views = [v for v in base["views"] if v["split"] == "test"]
    view = views[view_index]
    take = Path(view["take"])
    intrinsics = json.loads((take / "meta.json").read_text())["intrinsics"][view["camera"]]
    poses = json.loads((take / "comp/run.json").read_text())["record"]["cameras"][view["camera"]]
    track = ground.CameraTrack.from_carla(poses, intrinsics).resized(*SIZE)
    length = round(seconds * view["source_fps"])
    start = (view["frames"] - length) // 2
    indices = set(range(start, start + length))
    name = f"{take.name}_{view['camera']}"
    return name, view["source_fps"], track.k[0], track.c2w, lambda: carla_frames(view, indices, 1)


def run_clip(name, fps, k, c2w_track, frames, writer, stills, *, pipeline, device="cuda"):
    """Composite one clip; c2w_track None means a static camera at the origin."""
    static = c2w_track is None
    track = np.eye(4)[None] if static else np.asarray(c2w_track)
    compositor = MapCompositor(k, track, device, pipeline=pipeline)
    rows = []
    for count, (index, frame) in enumerate(frames()):
        c2w = np.eye(4) if static else track[index]
        compositor.scene_step(frame.background, c2w)
        estimate, snapshot, proxy, probes = compositor.compose(
            index, frame.background, frame.paste, frame.mask, frame.visible, c2w
        )
        mesh = mesh_panel(snapshot, c2w, k, proxy, probes)
        error_image, error = error_panel(estimate, frame.reference, frame.mask)
        paste_error = np.abs(frame.paste.astype(np.float32) - frame.reference.astype(np.float32)).mean(axis=-1)
        object_mae = float(error[frame.mask].mean()) if frame.mask.any() else None
        rows.append(
            dict(
                clip=name,
                frame=int(index),
                mae=float(error.mean()),
                object_mae=object_mae,
                paste_mae=float(paste_error.mean()),
                paste_object_mae=float(paste_error[frame.mask].mean()) if frame.mask.any() else None,
                map_version=snapshot.version,
            )
        )
        labels = (
            f"Ground truth  ({name}, frame {index})",
            f"Fused map from head depth  ({snapshot.version} frames fused)",
            "Estimate: map light + one-way shadow",
            f"|estimate - truth| 0-{ERROR_RANGE:.0f} levels  object {object_mae or 0:.1f} (paste {rows[-1]['paste_object_mae'] or 0:.1f})",
        )
        panel = frame_panels(frame.reference, mesh, estimate, error_image, labels)
        writer.write(panel)
        if count in stills:
            write_png(str(stills[count]), panel)
    timing = {key: float(np.median(v)) if v else None for key, v in compositor.timing.items()}
    timing["energy_gain_median"] = float(np.median([g for g, _ in compositor.energy])) if compositor.energy else None
    return rows, timing


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=("blender", "carla"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--view-index", type=int, default=0, help="CARLA test view (0-8)")
    parser.add_argument("--seconds", type=float, default=3.0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    size = (2 * PANEL[0], 2 * (PANEL[1] + LABEL))
    if args.dataset == "blender":
        clips = list(blender_clips())
        name = "blender_all_clips"
        fps = clips[0][1]
    else:
        clips = [carla_clip(args.view_index, args.seconds)]
        name = f"carla_{clips[0][0]}"
        fps = clips[0][1]
    writer = Writer(str(args.out / f"{name}.mp4"), *size, fps)
    pipeline = shared_heads.Pipeline.single_frame_relight(HEAD_ROOT, "cuda")
    rows, timings = [], {}
    try:
        for clip_name, clip_fps, k, track, frames in clips:
            stem = name if len(clips) == 1 else f"{name}_{clip_name.replace('/', '_')}"
            stills = {0: args.out / f"{stem}_first.png", 10: args.out / f"{stem}_frame10.png"}
            clip_rows, timing = run_clip(clip_name, clip_fps, k, track, frames, writer, stills, pipeline=pipeline)
            rows += clip_rows
            timings[clip_name] = timing
            print(
                f"{clip_name}: {len(clip_rows)} frames, object MAE {np.mean([r['object_mae'] for r in clip_rows if r['object_mae'] is not None]):.2f} "
                f"(paste {np.mean([r['paste_object_mae'] for r in clip_rows if r['paste_object_mae'] is not None]):.2f}) levels, "
                f"timing {timing}",
                flush=True,
            )
    finally:
        writer.close()
    summary = dict(
        dataset=args.dataset,
        video=f"{name}.mp4",
        panels=["ground truth", "fused map mesh", "estimate", "error"],
        error_range_levels=ERROR_RANGE,
        timing_ms=timings,
        rows=rows,
        object_mae=float(np.mean([r["object_mae"] for r in rows if r["object_mae"] is not None])),
        paste_object_mae=float(np.mean([r["paste_object_mae"] for r in rows if r["paste_object_mae"] is not None])),
        frame_mae=float(np.mean([r["mae"] for r in rows])),
        paste_frame_mae=float(np.mean([r["paste_mae"] for r in rows])),
    )
    (args.out / f"{name}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: summary[key] for key in ("object_mae", "paste_object_mae", "frame_mae", "paste_frame_mae")}))


if __name__ == "__main__":
    main()
