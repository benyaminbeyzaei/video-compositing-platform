# Code shared by the clip scripts (lawn_v1.py, meadow_v1.py, park_v1.py).
# Project coordinates: X right, Y up, Z forward (metres). Blender: X right, Y forward, Z up.
import argparse, json, math, os, shutil, subprocess, sys, time

import bpy
import numpy as np
from mathutils import Matrix, Vector

from encoding import ENCODE, TO_YUV, frame_code  # render/ is on sys.path (each clip script adds it)

W, H, FPS, N_FRAMES, LOOP, TILE, SENSOR = 1280, 720, 30, 150, 30, 512, 36.0
ASSETS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "assets")
FOX = os.path.join(ASSETS, "quaternius", "Fox.glb")
SKY_CLAMP = 50.0  # HDRI pixels brighter than this are the sun disk; the sun lamp replaces them


class Clip:
    """The values one clip needs; every one of them ends up in clip.json."""

    def __init__(
        self,
        name,
        complexity,
        cam_h,
        theta_deg,
        lens,
        sun,
        obj_height,
        ref_z,
        walk,
        markers,
        samples=32,
        sun_energy=4.0,
        static_background=False,
        extra_json=None,
        light=None,
        cam_move=None,
    ):
        self.name, self.complexity, self.walk, self.markers = name, complexity, walk, markers
        self.cam_h, self.theta_deg, self.lens, self.sun = cam_h, theta_deg, lens, sun
        self.obj_height, self.ref_z, self.samples, self.sun_energy = obj_height, ref_z, samples, sun_energy
        self.static_background = static_background  # nothing moves: render one background frame, copy it
        self.extra_json = extra_json or {}
        self.light = light  # None: fixed light; else frame -> (sun, sun_strength, sky_strength), relative to frame 0
        # None: fixed camera at (0, h, 0); else frame -> (x, z) of the camera on the ground, (0, 0) at frame 0;
        # height, pitch and lens never change and the camera never turns
        self.cam_move = cam_move
        self.f, self.cx, self.cy = lens * W / SENSOR, W / 2, H / 2

    def cam_at(self, f):
        return self.cam_move(f) if self.cam_move else (0.0, 0.0)

    def project(self, x, y, z, f=0):
        """The pinhole formula (pixel coordinates, continuous, origin top-left), camera of frame f."""
        cx_, cz_ = self.cam_at(f)
        x, z = x - cx_, z - cz_
        t = math.radians(self.theta_deg)
        yc = (self.cam_h - y) * math.cos(t) - z * math.sin(t)
        zc = (self.cam_h - y) * math.sin(t) + z * math.cos(t)
        return self.cx + self.f * x / zc, self.cy + self.f * yc / zc

    def zc(self, y, z, f=0):
        t = math.radians(self.theta_deg)
        return (self.cam_h - y) * math.sin(t) + (z - self.cam_at(f)[1]) * math.cos(t)

    def tile_origin(self):
        """Top-left pixel of the tile: centred on the object at the reference position."""
        _, foot_v = self.project(0, 0, self.ref_z)
        _, head_v = self.project(0, self.obj_height, self.ref_z)
        return round(self.cx) - TILE // 2, round((foot_v + head_v) / 2) - TILE // 2


def polyline(points, f):
    """Position (x, z) on frame f walking the points in order at 2 m/s (1/15 m per frame)."""
    d = f / 15
    for (x0, z0), (x1, z1) in zip(points, points[1:]):
        n = math.hypot(x1 - x0, z1 - z0)
        if d <= n:
            return x0 + (x1 - x0) * d / n, z0 + (z1 - z0) * d / n
        d -= n
    raise ValueError(f"frame {f} is past the end of the path")


def bl(x, y, z):
    """Project coordinates -> Blender coordinates."""
    return Vector((x, z, y))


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


def base_scene(c, scale):
    """Empty scene with the render settings, the camera and the sun lamp."""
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
    cy = s.cycles
    cy.device = "CPU"
    cy.samples = c.samples
    cy.use_denoising = True
    cy.max_bounces = 4
    r.threads_mode, r.threads = "FIXED", 14
    if os.environ.get("RENDER_DEVICE"):  # OPTIX or CUDA: render on the GPU (render/cluster_render.sbatch)
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = os.environ["RENDER_DEVICE"]
        prefs.get_devices()
        for d in prefs.devices:
            d.use = d.type == prefs.compute_device_type
        cy.device = "GPU"
        print("render device:", [d.name for d in prefs.devices if d.use], flush=True)

    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    s.collection.objects.link(cam)
    s.camera = cam
    cam.data.sensor_width, cam.data.sensor_fit, cam.data.lens = SENSOR, "HORIZONTAL", c.lens
    cam.data.clip_end = 5000
    cam.location = bl(0, c.cam_h, 0)
    cam.rotation_euler = (math.radians(90 - c.theta_deg), 0, 0)  # Blender camera looks down its -Z

    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    s.collection.objects.link(sun)
    sun.data.energy = c.sun_energy
    sun.data.angle = math.radians(1.0)
    sun.rotation_euler = bl(*c.sun).to_track_quat("Z", "Y").to_euler()  # a sun shines along its -Z
    return s, cam


def set_camera(c, f):
    """Put the camera where it is on frame f (clips with a moving camera only)."""
    if c.cam_move:
        bpy.context.scene.camera.location = bl(c.cam_at(f)[0], c.cam_h, c.cam_at(f)[1])


def set_light(c, f):
    """The sun direction and the sun and sky strengths of frame f (only clips whose light changes)."""
    if c.light is None:
        return
    sun, sun_k, sky_k = c.light(f)
    lamp = bpy.data.objects["sun"]
    lamp.data.energy = c.sun_energy * sun_k
    lamp.rotation_euler = bl(*sun).to_track_quat("Z", "Y").to_euler()
    sky = bpy.context.scene.world.node_tree.nodes["Background"].inputs["Strength"]
    if not hasattr(c, "sky0"):
        c.sky0 = sky.default_value  # the strength the scene was built with is frame 0's
    sky.default_value = c.sky0 * sky_k


def write_light(c, s, L, out, frames, scale):
    """light.json: the light of every frame, relative to frame 0."""
    os.makedirs(out, exist_ok=True)
    rows = []
    for f in range(N_FRAMES):
        sun, sun_k, sky_k = c.light(f)
        rows.append(
            {"sun": [round(v, 6) for v in sun], "sun_strength": round(sun_k, 6), "sky_strength": round(sky_k, 6)}
        )
    with open(f"{out}/light.json", "w") as fh:
        json.dump({"frames": rows}, fh)


def object_passes(c, s, L, out, frames, scale):
    """object_normal/: the object's world normal in project coordinates (n * 0.5 + 0.5) with its alpha, for the tile
    of the object loop."""
    import OpenImageIO as oiio

    show(L.figure, True)
    show(L.hidden_for_object, False)
    s.render.film_transparent = True
    vl = s.view_layers[0]
    vl.use_pass_normal = True
    s.render.image_settings.media_type = "MULTI_LAYER_IMAGE"  # every pass in one EXR
    s.render.image_settings.color_depth = "32"
    L.place(0, c.ref_z)
    ox, oy, t = round(c.tile_origin()[0] * scale), round(c.tile_origin()[1] * scale), round(TILE * scale)
    os.makedirs(f"{out}/object_normal", exist_ok=True)
    for f in [f for f in frames if f < LOOP]:
        L.set_frame(f)
        exr = f"{out}/object_passes_tmp.exr"
        render(exr)
        px = {}  # channel name -> pixels of the tile; each pass is one part of the EXR
        for i in range(oiio.ImageBuf(exr).nsubimages):
            buf = oiio.ImageBuf(exr, i, 0)
            for k, name in enumerate(buf.spec().channelnames):
                px[name] = buf.get_pixels(oiio.FLOAT)[oy : oy + t, ox : ox + t, k]
        ch = lambda layer, comps: np.stack([px[f"{vl.name}.{layer}.{k}"] for k in comps], -1)
        a = ch("Combined", "A")
        n = ch("Normal", "XZY")  # Blender (x, y, z) -> project (x, z, y)
        n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
        img = np.round(np.concatenate([n * 0.5 + 0.5, a], -1).clip(0, 1) * 255).astype(np.uint8)
        img[a[..., 0] <= 0] = 0
        oiio.ImageBuf(img).write(f"{out}/object_normal/{f:04d}.png")
        os.remove(exr)


def add_markers(c):
    pink = material("marker", (1.0, 0.0, 1.0), emission=True)
    return [add("uv_sphere", pink, None, bl(x, 0.05, z), radius=0.05) for x, z in c.markers]


def hdri_sun(path, turn_deg):
    """Where the sun of an HDRI turned by turn_deg about the vertical is, and the sun lamp strength
    that replaces its pixels above SKY_CLAMP: (unit vector ground -> sun in project coordinates,
    irradiance in W/m2)."""
    import OpenImageIO as oiio

    lum = oiio.ImageBuf(path).get_pixels(oiio.FLOAT)[..., :3].mean(-1)
    hh, ww = lum.shape
    j, i = np.nonzero(lum > SKY_CLAMP)
    el = (0.5 - (j + 0.5) / hh) * math.pi  # row 0 is straight up
    az = (0.5 - (i + 0.5) / ww) * 2 * math.pi  # Blender's equirect: az = atan2(y, x)
    w = (lum[j, i] - SKY_CLAMP) * np.cos(el) * (2 * math.pi / ww) * (math.pi / hh)  # radiance x solid angle
    d = Vector(
        ((w * np.cos(az) * np.cos(el)).sum(), (w * np.sin(az) * np.cos(el)).sum(), (w * np.sin(el)).sum())
    ).normalized()
    d.rotate(Matrix.Rotation(-math.radians(turn_deg), 3, "Z"))  # the world mapping turns by +turn
    return (round(d.x, 6), round(d.z, 6), round(d.y, 6)), round(float(w.sum()), 3)


def outdoor_world(path, turn_deg):
    """The HDRI as sky and fill light, turned by turn_deg, with its sun disk clamped away."""
    world = bpy.data.worlds.new("sky")
    nt = world.node_tree
    coord, mapping = nt.nodes.new("ShaderNodeTexCoord"), nt.nodes.new("ShaderNodeMapping")
    env, clamp = nt.nodes.new("ShaderNodeTexEnvironment"), nt.nodes.new("ShaderNodeVectorMath")
    mapping.inputs["Rotation"].default_value[2] = math.radians(turn_deg)
    env.image = bpy.data.images.load(path)
    clamp.operation = "MINIMUM"
    clamp.inputs[1].default_value = (SKY_CLAMP,) * 3
    nt.links.new(coord.outputs["Generated"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], env.inputs["Vector"])
    nt.links.new(env.outputs["Color"], clamp.inputs[0])
    nt.links.new(clamp.outputs["Vector"], nt.nodes["Background"].inputs["Color"])
    bpy.context.scene.world = world


def grass_ground():
    """Flat ground with the photographed grass texture (2 m x 2 m per repeat) and its normal map."""
    bpy.ops.mesh.primitive_plane_add(size=4000)
    ground = bpy.context.object
    m = bpy.data.materials.new("grass")
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Specular IOR Level"].default_value = 0.25  # grass blades scatter; less sky sheen at grazing angles
    coord, mapping = nt.nodes.new("ShaderNodeTexCoord"), nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (0.5, 0.5, 0.5)
    nt.links.new(coord.outputs["Object"], mapping.inputs["Vector"])
    tex = {}
    for k in ("diff", "nor_gl", "rough"):
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = bpy.data.images.load(f"{ASSETS}/polyhaven/leafy_grass/leafy_grass_{k}_2k.jpg")
        if k != "diff":
            t.image.colorspace_settings.name = "Non-Color"
        nt.links.new(mapping.outputs["Vector"], t.inputs["Vector"])
        tex[k] = t
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    # Seen at a grazing angle a lawn shows blades, not soil: blend towards green with distance.
    facing, mix = nt.nodes.new("ShaderNodeLayerWeight"), nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["B"].default_value = (0.05, 0.11, 0.02, 1)
    nt.links.new(facing.outputs["Facing"], mix.inputs["Factor"])
    nt.links.new(tex["diff"].outputs["Color"], mix.inputs["A"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(tex["rough"].outputs["Color"], bsdf.inputs["Roughness"])
    nt.links.new(tex["nor_gl"].outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    ground.data.materials.append(m)
    return ground


def grass_tufts(n, zmin, zmax):
    """n low grass clumps (Poly Haven, 0.1-0.2 m) scattered on the ground between zmin and zmax,
    always the same ones (fixed seed). Linked copies, so they cost little memory."""
    import random

    rnd = random.Random(0)
    s = bpy.context.scene
    before = set(s.objects)
    bpy.ops.import_scene.gltf(filepath=f"{ASSETS}/polyhaven/grass_medium_01/grass_medium_01_2k.gltf")
    clumps = sorted((o for o in set(s.objects) - before if o.type == "MESH"), key=lambda o: o.name)
    for o in clumps:
        o.data.transform(Matrix.Translation(-sum((Vector(c) for c in o.bound_box), Vector()) / 8 * Vector((1, 1, 0))))
    keep = [
        o
        for o in clumps
        if o.name.startswith(("grass_medium_01_large", "grass_medium_01_mid", "grass_medium_01_small"))
    ]
    for o in set(clumps) - set(keep):
        bpy.data.objects.remove(o)
    tufts = []
    for i in range(n):
        z = zmin + (zmax - zmin) * rnd.random() ** 2  # thinner with distance, so no visible edge
        o = keep[i] if i < len(keep) else rnd.choice(keep).copy()
        if i >= len(keep):
            s.collection.objects.link(o)
        o.location = bl(rnd.uniform(-0.75, 0.75) * z, 0, z)  # within the picture's width
        rnd.uniform(0, 2 * math.pi)  # unused draw (a turn the glTF import ignored); keeps the rendered layout
        o.scale = (rnd.uniform(0.8, 1.3),) * 3
        tufts.append(o)
    return tufts


def fox(height, heading_deg):
    """The Quaternius fox, scaled to `height` metres, facing heading_deg (0 = away from the camera,
    90 = to the right), playing its walk cycle stretched to one LOOP. Returns (objects, place, set_frame)."""
    s = bpy.context.scene
    before, actions = set(s.objects), set(bpy.data.actions)
    bpy.ops.import_scene.gltf(filepath=FOX)
    for o in set(s.objects) - before:
        if o.name.startswith("Icosphere"):  # a helper sphere shipped in the file, not part of the fox
            bpy.data.objects.remove(o)
    objs = list(set(s.objects) - before)
    # by prefix: a second fox in the same scene gets names ending in .001
    root = next(o for o in objs if o.name.startswith("RootNode"))
    arm = next(o for o in objs if o.name.startswith("AnimalArmature"))
    root.rotation_mode = "XYZ"
    root.rotation_euler = (0, 0, math.radians(180 - heading_deg))  # the model faces Blender -Y
    root.scale = (height / 2.6,) * 3  # the model is 2.6 units tall, feet at 0
    walk = next(a for a in set(bpy.data.actions) - actions if a.name.startswith("AnimalArmature|Walk"))
    arm.animation_data.action = walk
    cycle = walk.frame_range[1] - walk.frame_range[0]

    def place(x, z):
        root.location = bl(x, 0, z)

    def set_frame(f):
        t = walk.frame_range[0] + (f % LOOP) * cycle / LOOP
        s.frame_set(int(t), subframe=t - int(t))

    return objs, place, set_frame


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


def marker_table(c, path, scale, frame=0):
    px = load(path)
    weight = np.clip(np.minimum(px[..., 0], px[..., 2]) - px[..., 1], 0, None)  # magenta-ness
    worst = 0
    print("   X     Z   formula u,v        measured u,v       error px")
    for x, z in c.markers:
        u, v = c.project(x, 0.05, z, frame)
        u, v = u * scale, v * scale
        r = 15
        wt = weight[int(v) - r : int(v) + r, int(u) - r : int(u) + r]
        if wt.sum() < 1:
            print(f"{x:4} {z:5}  {u:7.2f} {v:7.2f}   not found")
            worst = math.inf
            continue
        ys, xs = np.mgrid[0 : 2 * r, 0 : 2 * r] + 0.5  # pixel centres
        mu = (wt * xs).sum() / wt.sum() + int(u) - r
        mv = (wt * ys).sum() / wt.sum() + int(v) - r
        e = math.hypot(mu - u, mv - v) / scale
        worst = max(worst, e)
        print(f"{x:4} {z:5}  {u:7.2f} {v:7.2f}   {mu:7.2f} {mv:7.2f}   {e:6.2f}")
    print(
        f"marker check (frame {frame}): worst error {worst:.2f} px (full-size pixels) -> {'PASS' if worst <= 1.5 else 'FAIL'}"
    )


def write_json(c, out, scene, cam):
    from bpy_extras.object_utils import world_to_camera_view

    frames = []
    for f in range(N_FRAMES):
        set_camera(c, f)
        bpy.context.view_layer.update()  # the camera matrix must be current
        x, z = c.walk(f)
        uv = []
        for y in (0.0, c.obj_height):  # foot point and the point one object height above it
            p = world_to_camera_view(scene, cam, bl(x, y, z))  # x, y in 0..1 from bottom-left
            uv.append([round(p.x * W, 4), round((1 - p.y) * H, 4)])
        frames.append({"x": round(x, 6), "z": round(z, 6), "foot": uv[0], "head": uv[1]})
        if c.cam_move:  # where the camera is on this frame (ground x, z; height, pitch, lens as in clip.json)
            frames[-1]["camera"] = {"x": round(c.cam_at(f)[0], 6), "z": round(c.cam_at(f)[1], 6)}
    set_camera(c, 0)
    with open(f"{out}/track.json", "w") as fh:
        json.dump({"frames": frames}, fh)

    ox, oy = c.tile_origin()
    fu, fv = c.project(0, 0, c.ref_z)
    clip = {
        "name": c.name,
        "complexity": c.complexity,
        "width": W,
        "height": H,
        "fps": FPS,
        "frames": N_FRAMES,
        "camera": {
            "f": c.f,
            "cx": c.cx,
            "cy": c.cy,
            "h": c.cam_h,
            "theta_deg": c.theta_deg,
            "sensor_width_mm": SENSOR,
            "lens_mm": c.lens,
            **({"moves": "frame 0's camera; track.json has the camera of every frame"} if c.cam_move else {}),
        },
        "sun": list(c.sun),
        "atlas": {
            "width": W,
            "height": H + TILE,  # rectangles are [x, y, width, height]
            "background": [0, 0, W, H],
            "color": [0, H, TILE, TILE],
            "alpha": [TILE, H, TILE, TILE],
            "frame_code": [2 * TILE, H, W - 2 * TILE, TILE],
            "code_bits": 8,
            "code_square": 32,
            "color_premultiplied": True,
        },
        "loop": LOOP,
        "object_height": c.obj_height,
        "reference_z": c.ref_z,
        "tile": {"origin": [ox, oy], "size": TILE, "foot": [fu - ox, fv - oy], "px_per_m": c.f / c.zc(0, c.ref_z)},
        **c.extra_json,
    }
    with open(f"{out}/clip.json", "w") as fh:
        json.dump(clip, fh, indent=2)


SEQ = ["-framerate", str(FPS), "-start_number", "0", "-i"]


def encode(out):
    """atlas.mp4: background on top; below it premultiplied colour, alpha, frame code."""
    for d, n in [("background", N_FRAMES), ("reference", N_FRAMES), ("object", LOOP)]:
        assert len(os.listdir(f"{out}/{d}")) == n, f"{d}: expected {n} frames"
    code = frame_code()
    graph = (
        f"[1]split[a][b];[a]premultiply=inplace=1,format=rgb24[c];"
        f"[b]alphaextract,format=rgb24[al];"
        f"color=black:s={W - 2 * TILE}x{TILE}:r={FPS},format=rgb24,{code}[code];"
        f"[c][al][code]hstack=3[bot];[0]format=rgb24[top];[top][bot]vstack,{TO_YUV}[v]"
    )
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            *SEQ,
            f"{out}/background/%04d.png",
            "-stream_loop",
            str(N_FRAMES // LOOP - 1),
            *SEQ,
            f"{out}/object/%04d.png",
            "-filter_complex",
            graph,
            "-map",
            "[v]",
            "-frames:v",
            str(N_FRAMES),
            *ENCODE,
            f"{out}/atlas.mp4",
        ],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            *SEQ,
            f"{out}/reference/%04d.png",
            "-vf",
            TO_YUV,
            *ENCODE,
            f"{out}/reference.mp4",
        ],
        check=True,
    )


def crop_tiles(c, src, dst, frames, scale):
    """Crop the 512 x 512 tile around the reference position (scaled with --scale)."""
    ox, oy = c.tile_origin()
    t = round(TILE * scale)
    os.makedirs(dst, exist_ok=True)
    for f in frames:
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-i",
                f"{src}/{f:04d}.png",
                "-vf",
                f"crop={t}:{t}:{round(ox * scale)}:{round(oy * scale)}",
                f"{dst}/{f:04d}.png",
            ],
            check=True,
        )


def backdrop(c, s, L, out, frames, scale):
    """object_backdrop.mp4: the object's loop at the reference position in front of a mid-grey
    floor and wall, with its shadow, cropped to the tile."""
    show(L.hidden_for_object, False)
    show(L.figure, True)
    grey = material("backdrop", (0.214, 0.214, 0.214))  # linear 0.214 = sRGB 128
    grey.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.9
    bpy.ops.mesh.primitive_plane_add(size=200, location=bl(0, 0, c.ref_z))
    bpy.context.object.data.materials.append(grey)
    bpy.ops.mesh.primitive_plane_add(size=200, location=bl(0, 0, c.ref_z + 2), rotation=(math.radians(90), 0, 0))
    bpy.context.object.data.materials.append(grey)
    L.place(0, c.ref_z)
    set_camera(c, 0)
    loop = [f for f in frames if f < LOOP]
    tmp = f"{out}/backdrop_full"
    for f in loop:
        L.set_frame(f)
        render(f"{tmp}/{f:04d}.png")
    crop_tiles(c, tmp, f"{out}/backdrop", loop, scale)
    shutil.rmtree(tmp)
    if len(loop) == LOOP:
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                *SEQ,
                f"{out}/backdrop/%04d.png",
                "-vf",
                TO_YUV,
                *ENCODE,
                f"{out}/object_backdrop.mp4",
            ],
            check=True,
        )
        shutil.rmtree(f"{out}/backdrop")


def main(c, build, extras=None):
    """build(c, scale) returns a namespace L with: figure (objects of the object), hidden_for_object
    (ground and occluders), markers, place(x, z) and set_frame(f). extras: name -> function
    (c, s, L, out, frames, scale) for outputs only some clips have, run last by a full run."""
    extras = extras or {}
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--frames", type=int, default=N_FRAMES)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--only", choices=["background", "reference", "object", "markers", "encode", *extras])
    p.add_argument("--frame-list", help="comma-separated frames instead of 0..N-1 (previews)")
    a = p.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    out = os.path.abspath(a.out)
    frames = [int(f) for f in a.frame_list.split(",")] if a.frame_list else list(range(a.frames))

    s, cam = base_scene(c, a.scale)
    L = build(c, a.scale)
    show(L.markers, False)

    if a.only == "markers":
        show(L.figure, False)
        show(L.markers, True)
        L.set_frame(frames[0])
        set_camera(c, frames[0])
        render(f"{out}/markers/{frames[0]:04d}.png")
        marker_table(c, f"{out}/markers/{frames[0]:04d}.png", a.scale, frames[0])
        return
    if a.only == "encode":  # from frames already on disk
        write_json(c, out, s, cam)
        encode(out)
        return

    if a.only in (None, "background"):
        show(L.figure, False)
        for i, f in enumerate(frames):
            if c.static_background and i > 0:
                shutil.copyfile(f"{out}/background/{frames[0]:04d}.png", f"{out}/background/{f:04d}.png")
                continue
            L.set_frame(f)
            set_camera(c, f)
            set_light(c, f)
            render(f"{out}/background/{f:04d}.png")

    if a.only in (None, "reference"):
        show(L.figure, True)
        for f in frames:
            L.set_frame(f)
            L.place(*c.walk(f))
            set_camera(c, f)
            set_light(c, f)
            render(f"{out}/reference/{f:04d}.png")

    if a.only in (None, "object"):
        show(L.figure, True)
        show(L.hidden_for_object, False)
        s.render.film_transparent = True
        s.render.image_settings.color_mode = "RGBA"
        L.place(0, c.ref_z)
        set_camera(c, 0)
        set_light(c, 0)  # an object video shows the object under one fixed light
        loop = [f for f in frames if f < LOOP]
        tmp = f"{out}/object_full"
        for f in loop:
            L.set_frame(f)
            render(f"{tmp}/{f:04d}.png")
        crop_tiles(c, tmp, f"{out}/object", loop, a.scale)
        shutil.rmtree(tmp)
        show(L.hidden_for_object, True)
        s.render.film_transparent = False
        s.render.image_settings.color_mode = "RGB"

    full = a.only is None and frames == list(range(N_FRAMES)) and a.scale == 1
    if full:
        write_json(c, out, s, cam)
        encode(out)
    for name, fn in extras.items():
        if a.only == name or full:
            fn(c, s, L, out, frames, a.scale)
