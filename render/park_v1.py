# Renders the park-v1 test clip (level 2: a tree and a bench the object passes behind). Run:
#   blender -b -P render/park_v1.py -- --out data/clips/park-v1 [--frames N] [--scale S]
#       [--only background|reference|object|markers|encode|backdrop|depth] [--frame-list 0,60,130]
#   blender -b -P render/park_v1.py -- --sunturn --out data/clips/park-sunturn-v1 --frames 5 --only background
#       (then --only reference, then --only sunturn_files): five stills of the same scene, the sun turned
#       0, 15, 30, 45, 60 deg about the vertical; reference/ has the fox standing at its frame-51 position.
#   blender -b -P render/park_v1.py -- --depthtest <scene> --out data/clips/depth-test-v1/<scene> --only depthtest
#       one still of another scene (DEPTH_TESTS) with its exact depth, for plan 021's depth bake-off and prep/score_rows.py.
# A full run (no options) also writes clip.json, track.json, atlas.mp4, reference.mp4,
# object_backdrop.mp4, depth/0000.exr and occluders/0000.png. Assets: render/ASSETS.md.
import copy, json, math, os, sys
from types import SimpleNamespace

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (
    ASSETS,
    Clip,
    add,
    add_markers,
    backdrop,
    bl,
    fox,
    grass_ground,
    grass_tufts,
    hdri_sun,
    main,
    material,
    outdoor_world,
    polyline,
    render,
    set_camera,
    show,
    write_json,
)

HDRI, HDRI_TURN = f"{ASSETS}/polyhaven/green_point_park/green_point_park_2k.hdr", 25  # sun behind-right
SUN, SUN_ENERGY = hdri_sun(HDRI, HDRI_TURN)
TREE, BENCH = (1.2, 9.0), (-1.7, 6.7)  # ground positions (x, z) of the trunk and the bench centre
HEADING = 156  # the fox faces the camera and a little right, and never turns
# Behind the bench and the trunk going right, in front of both coming forward-left. Found by a
# search: 10 m only fits all four passes with the occluders this close; each stretch is 63 deg
# off the heading, and the fox's body stays 0.1 m clear of both occluders.
PATH = [(-2.1, 9.75), (2.55, 9.55), (-0.85, 5.4)]

CLIP = Clip(
    "park-v1",
    {"level": 2, "ground": "flat", "occluders": "static", "camera": "fixed"},
    cam_h=1.7,
    theta_deg=10.0,
    lens=35.0,
    sun=SUN,
    sun_energy=SUN_ENERGY,
    obj_height=0.6,
    ref_z=8.0,
    walk=lambda f: polyline(PATH, f),
    markers=[(0, 5), (2.5, 5), (-2.5, 5), (0, 12), (3, 12)],
    static_background=True,
    extra_json={
        "occluders": {"tree_trunk": list(TREE), "bench": list(BENCH)},
        "object": "Quaternius Fox, walk cycle, heading_deg 156 (0 = away, 90 = right)",
        "path": PATH,
        "hdri": {"file": "green_point_park_2k.hdr", "turn_deg": HDRI_TURN},
        "sun_energy": SUN_ENERGY,
        "depth": "depth/0000.exr: zc in metres per pixel centre, background only; sky 1e10",
    },
)


def model(name, x, z, turn=0, scale=1):
    s = bpy.context.scene
    before = set(s.objects)
    if name in ("pole", "box"):  # primitives for the depth test stills: a 3 m pole 8 cm thick, a 60 x 50 x 40 cm box
        mat = material(name, (0.3, 0.3, 0.32) if name == "pole" else (0.12, 0.11, 0.1))
        if name == "pole":
            add("cylinder", mat, None, bl(x, 1.5, z), radius=0.04, depth=3.0)
        else:
            add("cube", mat, None, bl(x, 0.2, z), size=1, scale=(0.6, 0.5, 0.4))
    else:
        bpy.ops.import_scene.gltf(filepath=f"{ASSETS}/polyhaven/{name}/{name}_2k.gltf")
    objs = list(set(s.objects) - before)
    top = [o for o in objs if o.parent is None]
    for o in top:
        if name not in ("pole", "box"):  # the primitives are placed when added
            o.location = bl(x, 0, z)
        if turn:  # about the vertical, through the model's own origin (glTF imports use quaternions)
            o.rotation_mode = "XYZ"
            o.rotation_euler.z += math.radians(turn)
        o.scale *= scale
    for o in objs:
        o.pass_index = 1  # occluder mask
    return objs


PARK_OCCLUDERS = [
    ("tree_small_02", *TREE),
    ("painted_wooden_bench", *BENCH),
]  # as modelled: bench seat faces the camera


def build(c, scale, occluders=PARK_OCCLUDERS):
    outdoor_world(HDRI, HDRI_TURN)
    ground = [grass_ground(), *grass_tufts(300, 3.4, 4.6)]  # tufts only nearer than the fox ever comes
    occluders = [o for spec in occluders for o in model(*spec)]
    figure, place, set_frame = fox(c.obj_height, HEADING)
    return SimpleNamespace(
        figure=figure, hidden_for_object=[*ground, *occluders], markers=add_markers(c), set_frame=set_frame, place=place
    )


def depth(c, s, L, out, frames, scale):
    """depth/0000.exr (zc of the background at each pixel centre) and occluders/0000.png. A clip whose background
    moves (moving_v1.py) gets them for every frame, plus movers/NNNN.png: white where a moving scene object is."""
    saved = (s.cycles.samples, s.cycles.use_denoising, s.cycles.filter_width, s.render.filepath)
    show(L.figure, False)
    vl = s.view_layers[0]
    vl.use_pass_z = vl.use_pass_object_index = True
    s.cycles.samples, s.cycles.use_denoising = 1, False
    s.cycles.filter_width = 0.01  # one ray through each pixel centre: exact depth, hard mask
    s.render.image_settings.media_type = "MULTI_LAYER_IMAGE"  # Blender 5: then file_format is OPEN_EXR_MULTILAYER
    s.render.image_settings.color_depth = "32"
    tmp = f"{out}/depth_raw.exr"
    s.render.filepath = tmp
    for i, f in enumerate([0] if c.static_background else frames):
        L.set_frame(f)
        set_camera(c, f)
        depth_frame(c, s, L, out, scale, tmp, f, check=i == 0)
    s.cycles.samples, s.cycles.use_denoising, s.cycles.filter_width, s.render.filepath = saved
    s.render.image_settings.media_type = "IMAGE"
    s.render.image_settings.file_format, s.render.image_settings.color_depth = "PNG", "8"
    vl.use_pass_z = vl.use_pass_object_index = False


def depth_frame(c, s, L, out, scale, tmp, f, check):
    import OpenImageIO as oiio

    bpy.ops.render.render(write_still=True)
    passes = {}  # Blender 5 writes each pass as its own EXR part (an OIIO subimage)
    for i in range(oiio.ImageInput.open(tmp).spec().get_int_attribute("oiio:subimages", 1)):
        buf = oiio.ImageBuf(tmp, i, 0)
        for k, name in enumerate(buf.spec().channelnames):
            passes[name] = buf.get_pixels(oiio.FLOAT)[..., k]
    z = next(v for n, v in passes.items() if n.endswith("Depth.Z"))
    idx = next(v for n, v in passes.items() if n.endswith("Index.X"))
    os.remove(tmp)
    h, w = z.shape
    zc = z.copy()  # Cycles' depth pass already is the distance along the camera axis (checked below)
    zc[z > 1e9] = 1e10  # sky
    masks = {"occluders": idx > 0.5}  # pass index 1: static occluders, 2: moving scene objects
    if not c.static_background:
        masks["movers"] = idx > 1.5
    for d in ("depth", *masks):
        os.makedirs(f"{out}/{d}", exist_ok=True)
    o = oiio.ImageBuf(oiio.ImageSpec(w, h, 1, oiio.FLOAT))
    o.set_pixels(oiio.ROI(), zc.astype(np.float32)[..., None])
    o.write(f"{out}/depth/{f:04d}.exr")
    for d, mask in masks.items():
        m = oiio.ImageBuf(oiio.ImageSpec(w, h, 1, oiio.UINT8))
        m.set_pixels(oiio.ROI(), np.where(mask, 255, 0).astype(np.uint8)[..., None])
        m.write(f"{out}/{d}/{f:04d}.png")
    if not check:
        return
    # Check on ground pixels: zc from the formula for the ground point seen through the pixel centre.
    t, worst = math.radians(c.theta_deg), 0
    for u, v in [(100, 540), (640, 500), (1000, 450), (300, 400), (1200, 540)]:  # above the tufts
        i, j = int(u * scale), int(v * scale)
        k = ((j + 0.5) / scale - c.cy) / c.f  # the centre of the pixel the pass sampled
        gz = c.cam_h * (math.cos(t) - k * math.sin(t)) / (math.sin(t) + k * math.cos(t))
        want, got = c.zc(0, gz), zc[j, i]
        worst = max(worst, abs(got / want - 1))
        print(
            f"depth check pixel ({u}, {v}): formula zc {want:.4f} m, depth pass {got:.4f} m, "
            f"mask {int(idx[j, i] > 0.5)}"
        )
    print(f"depth check: worst {100 * worst:.3f} % -> {'PASS' if worst <= 0.01 else 'FAIL'}")


# Depth test stills (plan 021): scene -> (camera, occluders as (model, x, z, turn_deg, scale)). Each is one background
# frame with depth/0000.exr, occluders/0000.png and clip.json (the true camera), for prep/score_rows.py.
DEPTH_TESTS = {
    "two-trunks": (
        dict(cam_h=1.7, theta_deg=10.0, lens=35.0),  # the near trunk partly in front of the far one
        [("tree_small_02", 0.2, 6.5, 0, 1), ("tree_small_02", 1.0, 11.5, 70, 1)],
    ),
    "bench-box": (
        dict(cam_h=1.7, theta_deg=10.0, lens=35.0),  # the bench end-on, a low box near the camera
        [("painted_wooden_bench", -1.2, 7.0, 90, 1), ("box", 0.9, 4.6, 20, 1)],
    ),
    "pole-bush": (
        dict(cam_h=1.7, theta_deg=10.0, lens=35.0),  # thin and fuzzy: a pole, a small tree as a bush
        [("pole", 0.8, 7.5, 0, 1), ("tree_small_02", -1.2, 6.5, 0, 0.4)],
    ),
    "low-wide": (
        dict(cam_h=1.0, theta_deg=4.0, lens=20.0),  # lower, wider lens, occluders near the picture's edges
        [("tree_small_02", -4.0, 6.5, 0, 1), ("painted_wooden_bench", 2.6, 4.5, 30, 1)],
    ),
}


def depthtest(c, s, L, out, frames, scale):
    """One still: background/0000.png, depth/0000.exr, occluders/0000.png and clip.json (no track.json)."""
    show(L.figure, False)
    L.set_frame(0)
    render(f"{out}/background/0000.png")
    depth(c, s, L, out, frames, scale)
    write_json(c, out, s, s.camera)
    os.remove(f"{out}/track.json")
    d = json.load(open(f"{out}/clip.json"))
    d["frames"] = 1
    json.dump(d, open(f"{out}/clip.json", "w"), indent=2)


SUNTURN_STEP, SUNTURN_FRAMES = 15, 5  # degrees per still, number of stills


def sunturn(f):
    """Still f: park-v1's sun turned by 15 f degrees about the vertical, same height and strengths."""
    a, (x, y, z) = math.radians(SUNTURN_STEP * f), (v / math.hypot(*SUN) for v in SUN)
    return (x * math.cos(a) + z * math.sin(a), y, -x * math.sin(a) + z * math.cos(a)), 1.0, 1.0


def sunturn_files(c, s, L, out, frames, scale):
    """clip.json, track.json and light.json for the five stills."""
    write_json(c, out, s, s.camera)
    for name, key in (("clip.json", None), ("track.json", "frames")):
        d = json.load(open(f"{out}/{name}"))
        if key:
            d[key] = d[key][:SUNTURN_FRAMES]
        else:
            d["frames"] = SUNTURN_FRAMES
        json.dump(d, open(f"{out}/{name}", "w"), indent=2)
    rows = [
        {"sun": [round(v, 6) for v in c.light(f)[0]], "sun_strength": 1.0, "sky_strength": 1.0}
        for f in range(SUNTURN_FRAMES)
    ]
    json.dump({"frames": rows}, open(f"{out}/light.json", "w"))


if __name__ == "__main__":
    if "--depthtest" in sys.argv:
        i = sys.argv.index("--depthtest")
        scene = sys.argv[i + 1]
        del sys.argv[i : i + 2]
        cam, occluders = DEPTH_TESTS[scene]
        c = Clip(
            f"depth-test-v1/{scene}",
            CLIP.complexity,
            **cam,
            sun=SUN,
            sun_energy=SUN_ENERGY,
            obj_height=0.6,
            ref_z=8.0,
            walk=CLIP.walk,
            markers=CLIP.markers,
            static_background=True,
            extra_json={
                "depth_test": scene,
                "occluders": occluders,
                "hdri": CLIP.extra_json["hdri"],
                "depth": CLIP.extra_json["depth"],
            },
        )
        main(c, lambda c, scale: build(c, scale, occluders), {"depthtest": depthtest})
    elif "--sunturn" in sys.argv:
        sys.argv.remove("--sunturn")  # the shared option parser does not know it
        c = copy.copy(CLIP)
        c.name, c.light, c.static_background = "park-sunturn-v1", sunturn, False
        c.walk = lambda f: polyline(PATH, 51)  # the fox stands still; its pose still follows f
        c.extra_json = {**CLIP.extra_json, "sunturn_deg": [SUNTURN_STEP * f for f in range(SUNTURN_FRAMES)]}
        main(c, build, {"sunturn_files": sunturn_files})
    else:
        main(CLIP, build, {"depth": depth, "backdrop": backdrop})  # backdrop last: it adds a floor and a wall
