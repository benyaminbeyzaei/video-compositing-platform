# Renders the lawn-v1 test clip. Run:
#   blender -b -P render/lawn_v1.py -- --out data/clips/lawn-v1 [--frames N] [--scale S]
#       [--only background|reference|object|markers|encode] [--frame-list 0,60,130]
# A full run (no options) also writes clip.json, track.json, atlas.mp4 and reference.mp4.
# Project coordinates: X right, Y up, Z forward (metres). Blender: X right, Y forward, Z up.
import argparse, json, math, os, shutil, subprocess, sys, time

import bpy
import numpy as np
from mathutils import Vector

W, H, FPS, N_FRAMES, LOOP = 1280, 720, 30, 150, 30
CAM_H, THETA_DEG, SENSOR, LENS = 1.6, 8.0, 36.0, 35.0
F = LENS * W / SENSOR
CX, CY = W / 2, H / 2
SUN = (-0.689, 0.643, -0.334)  # ground -> sun, project coordinates
OBJ_HEIGHT, REF_Z, TILE = 1.0, 8.0, 512
SAMPLES = 32
MARKERS = [(0, 6), (2, 6), (-2, 10), (0, 14), (3, 14)]  # (X, Z) of the coordinate-check spheres


def bl(x, y, z):
    """Project coordinates -> Blender coordinates."""
    return Vector((x, z, y))


def project(x, y, z):
    """The plan's pinhole formula (pixel coordinates, continuous, origin top-left)."""
    t = math.radians(THETA_DEG)
    yc = (CAM_H - y) * math.cos(t) - z * math.sin(t)
    zc = (CAM_H - y) * math.sin(t) + z * math.cos(t)
    return CX + F * x / zc, CY + F * yc / zc


def walk(f):
    """Foot position (x, z) on frame f; 2 m/s = 1/15 m per frame."""
    if f < 30:
        return 0.0, 8 + f / 15
    if f < 60:
        return (f - 30) / 15, 10.0
    if f < 120:
        return 2.0, 10 - (f - 60) / 15
    return 2 - (f - 120) / 15, 6.0


def material(name, color, emission=False):
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Roughness"].default_value = 0.5
    if emission:  # flat, unshaded colour so the marker centroid is not biased by lighting
        e = nt.nodes.new("ShaderNodeEmission")
        e.inputs["Color"].default_value = (*color, 1)
        nt.links.new(e.outputs["Emission"], nt.nodes["Material Output"].inputs["Surface"])
    return m


def add(kind, mat, parent, loc, **kw):
    getattr(bpy.ops.mesh, "primitive_" + kind + "_add")(location=loc, **kw)
    o = bpy.context.object
    o.data.materials.append(mat)
    o.parent = parent
    bpy.ops.object.shade_smooth()
    return o


def empty(name, parent=None, loc=(0, 0, 0)):
    e = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(e)
    e.parent, e.location = parent, loc
    return e


def build_scene(scale):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    r = s.render
    r.engine = "CYCLES"
    r.resolution_x, r.resolution_y, r.resolution_percentage = W, H, round(scale * 100)
    r.fps = FPS
    r.image_settings.file_format = "PNG"
    r.image_settings.color_depth = "8"
    r.image_settings.color_mode = "RGB"
    r.use_persistent_data = True
    s.view_settings.view_transform = "Standard"
    s.view_settings.look = "None"
    c = s.cycles
    c.device = "CPU"
    c.samples = SAMPLES
    c.use_denoising = True
    c.max_bounces = 4
    r.threads_mode, r.threads = "FIXED", 14

    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    s.collection.objects.link(cam)
    s.camera = cam
    cam.data.sensor_width, cam.data.sensor_fit, cam.data.lens = SENSOR, "HORIZONTAL", LENS
    cam.data.clip_end = 5000
    cam.location = bl(0, CAM_H, 0)
    cam.rotation_euler = (math.radians(90 - THETA_DEG), 0, 0)  # Blender camera looks down its -Z

    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    s.collection.objects.link(sun)
    sun.data.energy = 4.0
    sun.data.angle = math.radians(1.0)
    sun.rotation_euler = bl(*SUN).to_track_quat("Z", "Y").to_euler()  # a sun shines along its -Z

    world = bpy.data.worlds.new("sky")
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.45, 0.65, 1.0, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.8
    s.world = world

    # Lawn: fine animated noise ("breeze") over coarse patches, mapped to greens.
    bpy.ops.mesh.primitive_plane_add(size=4000)
    ground = bpy.context.object
    m = bpy.data.materials.new("grass")
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = 0.9
    coord = nt.nodes.new("ShaderNodeTexCoord")
    fine = nt.nodes.new("ShaderNodeTexNoise")
    fine.noise_dimensions = "4D"
    fine.inputs["Scale"].default_value = 25
    fine.inputs["Detail"].default_value = 4
    coarse = nt.nodes.new("ShaderNodeTexNoise")
    coarse.inputs["Scale"].default_value = 0.4
    mix = nt.nodes.new("ShaderNodeMix")
    mix.inputs["Factor"].default_value = 0.35
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.02, 0.06, 0.01, 1)
    ramp.color_ramp.elements[1].color = (0.12, 0.30, 0.04, 1)
    ramp.color_ramp.elements[0].position, ramp.color_ramp.elements[1].position = 0.3, 0.7
    nt.links.new(coord.outputs["Object"], fine.inputs["Vector"])
    nt.links.new(coord.outputs["Object"], coarse.inputs["Vector"])
    nt.links.new(fine.outputs["Fac"], mix.inputs["A"])
    nt.links.new(coarse.outputs["Fac"], mix.inputs["B"])
    nt.links.new(mix.outputs["Result"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    ground.data.materials.append(m)

    # Figure, 1.0 m tall, 0.5 m wide, foot point at the root's origin, facing the camera (-Y).
    root = empty("figure")
    red, blue = material("red", (0.8, 0.02, 0.02)), material("blue", (0.02, 0.05, 0.8))
    yellow, orange = material("yellow", (0.9, 0.75, 0.02)), material("orange", (0.9, 0.3, 0.0))
    magenta = material("magenta", (0.7, 0.0, 0.6))
    for sx in (-1, 1):  # thin legs so the lowest pixel stays at the foot point
        add("cube", blue, root, (0.07 * sx, 0, 0.21), scale=(0.045, 0.03, 0.21))
    add("cube", red, root, (0, 0, 0.585), scale=(0.15, 0.09, 0.165))
    arms = []
    for sx in (-1, 1):
        pivot = empty("arm", root, (0.205 * sx, 0, 0.73))
        add("cylinder", magenta, pivot, (0, 0, -0.175), radius=0.045, depth=0.35)
        arms.append(pivot)
    neck = empty("neck", root, (0, 0, 0.875))
    add("uv_sphere", yellow, neck, (0, 0, 0), radius=0.125)
    add("cone", orange, neck, (0, -0.15, 0), radius1=0.035, depth=0.08,
        rotation=(math.radians(90), 0, 0))

    markers = []
    pink = material("marker", (1.0, 0.0, 1.0), emission=True)
    for x, z in MARKERS:
        markers.append(add("uv_sphere", pink, None, bl(x, 0.05, z), radius=0.05))
    return s, cam, ground, root, arms, neck, fine, markers


def set_frame(f, fine, arms, neck):
    fine.inputs["W"].default_value = f * 0.002
    swing = math.sin(2 * math.pi * f / LOOP)
    arms[0].rotation_euler.x, arms[1].rotation_euler.x = 0.6 * swing, -0.6 * swing
    neck.rotation_euler.z = 0.7 * swing


def show(objs, visible):
    for o in objs:
        o.hide_render = not visible


def render(path):
    bpy.context.scene.render.filepath = path
    t = time.time()
    bpy.ops.render.render(write_still=True)
    print(f"rendered {path} in {time.time() - t:.1f} s", flush=True)


def load(path):
    img = bpy.data.images.load(path)
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    return px.reshape(h, w, 4)[::-1]  # Blender stores rows bottom-up


def marker_table(path, scale):
    px = load(path)
    weight = np.clip(np.minimum(px[..., 0], px[..., 2]) - px[..., 1], 0, None)  # magenta-ness
    worst = 0
    print("   X     Z   formula u,v        measured u,v       error px")
    for x, z in MARKERS:
        u, v = project(x, 0.05, z)
        u, v = u * scale, v * scale
        r = 15
        wt = weight[int(v) - r:int(v) + r, int(u) - r:int(u) + r]
        if wt.sum() < 1:
            print(f"{x:4} {z:5}  {u:7.2f} {v:7.2f}   not found")
            worst = math.inf
            continue
        ys, xs = np.mgrid[0:2 * r, 0:2 * r] + 0.5  # pixel centres
        mu = (wt * xs).sum() / wt.sum() + int(u) - r
        mv = (wt * ys).sum() / wt.sum() + int(v) - r
        e = math.hypot(mu - u, mv - v) / scale
        worst = max(worst, e)
        print(f"{x:4} {z:5}  {u:7.2f} {v:7.2f}   {mu:7.2f} {mv:7.2f}   {e:6.2f}")
    print(f"marker check: worst error {worst:.2f} px (full-size pixels) -> {'PASS' if worst <= 1.5 else 'FAIL'}")


def write_json(out, scene, cam):
    from bpy_extras.object_utils import world_to_camera_view
    frames = []
    for f in range(N_FRAMES):
        x, z = walk(f)
        uv = []
        for y in (0.0, OBJ_HEIGHT):  # foot point and the point 1 m above it
            c = world_to_camera_view(scene, cam, bl(x, y, z))  # x, y in 0..1 from bottom-left
            uv.append([round(c.x * W, 4), round((1 - c.y) * H, 4)])
        frames.append({"x": round(x, 6), "z": round(z, 6), "foot": uv[0], "head": uv[1]})
    with open(f"{out}/track.json", "w") as fh:
        json.dump({"frames": frames}, fh)

    ox, oy = tile_origin()
    fu, fv = project(0, 0, REF_Z)
    t = math.radians(THETA_DEG)
    zc = CAM_H * math.sin(t) + REF_Z * math.cos(t)
    clip = {
        "name": "lawn-v1",
        "complexity": {"level": 1, "ground": "flat", "occluders": "none", "camera": "fixed"},
        "width": W, "height": H, "fps": FPS, "frames": N_FRAMES,
        "camera": {"f": F, "cx": CX, "cy": CY, "h": CAM_H, "theta_deg": THETA_DEG,
                   "sensor_width_mm": SENSOR, "lens_mm": LENS},
        "sun": list(SUN),
        "atlas": {"width": W, "height": H + TILE,  # rectangles are [x, y, width, height]
                  "background": [0, 0, W, H], "color": [0, H, TILE, TILE],
                  "alpha": [TILE, H, TILE, TILE], "frame_code": [2 * TILE, H, W - 2 * TILE, TILE],
                  "code_bits": 8, "code_square": 32, "color_premultiplied": True},
        "loop": LOOP, "object_height": OBJ_HEIGHT, "reference_z": REF_Z,
        "tile": {"origin": [ox, oy], "size": TILE, "foot": [fu - ox, fv - oy], "px_per_m": F / zc},
    }
    with open(f"{out}/clip.json", "w") as fh:
        json.dump(clip, fh, indent=2)


ENCODE = ["-c:v", "libx264", "-crf", "14", "-g", "15", "-sc_threshold", "0", "-bf", "0",
          "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709",
          "-color_trc", "bt709", "-color_range", "tv", "-movflags", "+faststart"]
TO_YUV = "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"


def encode(out):
    """atlas.mp4: background on top; below it premultiplied colour, alpha, frame code."""
    for d, n in [("background", N_FRAMES), ("reference", N_FRAMES), ("object", LOOP)]:
        assert len(os.listdir(f"{out}/{d}")) == n, f"{d}: expected {n} frames"
    code = ",".join(f"drawbox=x={32 * i}:y=0:w=32:h=32:color=white:t=fill"
                    f":enable='mod(trunc(n/{2 ** (7 - i)}),2)'" for i in range(8))  # MSB first
    graph = (f"[1]split[a][b];[a]premultiply=inplace=1,format=rgb24[c];"
             f"[b]alphaextract,format=rgb24[al];"
             f"color=black:s={W - 2 * TILE}x{TILE}:r={FPS},format=rgb24,{code}[code];"
             f"[c][al][code]hstack=3[bot];[0]format=rgb24[top];[top][bot]vstack,{TO_YUV}[v]")
    seq = ["-framerate", str(FPS), "-start_number", "0", "-i"]
    subprocess.run(["ffmpeg", "-v", "error", "-y", *seq, f"{out}/background/%04d.png",
                    "-stream_loop", str(N_FRAMES // LOOP - 1), *seq, f"{out}/object/%04d.png",
                    "-filter_complex", graph, "-map", "[v]", "-frames:v", str(N_FRAMES),
                    *ENCODE, f"{out}/atlas.mp4"], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", *seq, f"{out}/reference/%04d.png",
                    "-vf", TO_YUV, *ENCODE, f"{out}/reference.mp4"], check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--frames", type=int, default=N_FRAMES)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--only", choices=["background", "reference", "object", "markers", "encode"])
    p.add_argument("--frame-list", help="comma-separated frames instead of 0..N-1 (previews)")
    a = p.parse_args(sys.argv[sys.argv.index("--") + 1:])
    out = os.path.abspath(a.out)
    frames = [int(f) for f in a.frame_list.split(",")] if a.frame_list else list(range(a.frames))

    s, cam, ground, root, arms, neck, fine, markers = build_scene(a.scale)
    figure = [o for o in s.objects if o.parent in (root, *arms, neck)]
    show(markers, False)

    if a.only == "markers":
        show(figure, False)
        show(markers, True)
        set_frame(0, fine, arms, neck)
        render(f"{out}/markers/0000.png")
        marker_table(f"{out}/markers/0000.png", a.scale)
        return
    if a.only == "encode":  # from frames already on disk
        write_json(out, s, cam)
        encode(out)
        return

    if a.only in (None, "background"):
        show(figure, False)
        for f in frames:
            set_frame(f, fine, arms, neck)
            render(f"{out}/background/{f:04d}.png")

    if a.only in (None, "reference"):
        show(figure, True)
        for f in frames:
            set_frame(f, fine, arms, neck)
            x, z = walk(f)
            root.location = bl(x, 0, z)
            render(f"{out}/reference/{f:04d}.png")

    if a.only in (None, "object"):
        show(figure, True)
        ground.hide_render = True
        s.render.film_transparent = True
        s.render.image_settings.color_mode = "RGBA"
        root.location = bl(0, 0, REF_Z)
        tmp = f"{out}/object_full"
        for f in [f for f in frames if f < LOOP]:
            set_frame(f, fine, arms, neck)
            render(f"{tmp}/{f:04d}.png")
        # Crop the 512 x 512 tile around the object (scaled with --scale).
        ox, oy = tile_origin()
        k = a.scale
        os.makedirs(f"{out}/object", exist_ok=True)
        for f in [f for f in frames if f < LOOP]:
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", f"{tmp}/{f:04d}.png", "-vf",
                            f"crop={round(TILE * k)}:{round(TILE * k)}:{round(ox * k)}:{round(oy * k)}",
                            f"{out}/object/{f:04d}.png"], check=True)
        shutil.rmtree(tmp)

    if a.only is None and frames == list(range(N_FRAMES)) and a.scale == 1:
        write_json(out, s, cam)
        encode(out)


def tile_origin():
    """Top-left pixel of the tile: centred on the object at the reference position."""
    _, foot_v = project(0, 0, REF_Z)
    _, head_v = project(0, OBJ_HEIGHT, REF_Z)
    return round(CX) - TILE // 2, round((foot_v + head_v) / 2) - TILE // 2


main()
