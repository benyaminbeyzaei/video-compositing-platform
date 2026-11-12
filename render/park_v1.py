# Renders the park-v1 test clip (level 2: a tree and a bench the object passes behind). Run:
#   blender -b -P render/park_v1.py -- --out data/clips/park-v1 [--frames N] [--scale S]
#       [--only background|reference|object|markers|encode|backdrop|depth] [--frame-list 0,60,130]
# A full run (no options) also writes clip.json, track.json, atlas.mp4, reference.mp4,
# object_backdrop.mp4, depth/0000.exr and occluders/0000.png. Assets: render/ASSETS.md.
import math, os, sys
from types import SimpleNamespace

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (ASSETS, Clip, add_markers, backdrop, bl, fox, grass_ground, grass_tufts, hdri_sun, main,
                    outdoor_world, polyline, show)

HDRI, HDRI_TURN = f"{ASSETS}/polyhaven/green_point_park/green_point_park_2k.hdr", 25  # sun behind-right
SUN, SUN_ENERGY = hdri_sun(HDRI, HDRI_TURN)
TREE, BENCH = (1.2, 9.0), (-1.7, 6.7)  # ground positions (x, z) of the trunk and the bench centre
HEADING = 156  # the fox faces the camera and a little right, and never turns
# Behind the bench and the trunk going right, in front of both coming forward-left. Found by a
# search: 10 m only fits all four passes with the occluders this close; each stretch is 63 deg
# off the heading, and the fox's body stays 0.1 m clear of both occluders.
PATH = [(-2.1, 9.75), (2.55, 9.55), (-0.85, 5.4)]

CLIP = Clip("park-v1", {"level": 2, "ground": "flat", "occluders": "static", "camera": "fixed"},
            cam_h=1.7, theta_deg=10.0, lens=35.0, sun=SUN, sun_energy=SUN_ENERGY,
            obj_height=0.6, ref_z=8.0, walk=lambda f: polyline(PATH, f),
            markers=[(0, 5), (2.5, 5), (-2.5, 5), (0, 12), (3, 12)], static_background=True,
            extra_json={"occluders": {"tree_trunk": list(TREE), "bench": list(BENCH)},
                        "object": "Quaternius Fox, walk cycle, heading_deg 156 (0 = away, 90 = right)",
                        "path": PATH, "hdri": {"file": "green_point_park_2k.hdr", "turn_deg": HDRI_TURN},
                        "sun_energy": SUN_ENERGY,
                        "depth": "depth/0000.exr: zc in metres per pixel centre, background only; sky 1e10"})


def model(name, x, z):
    s = bpy.context.scene
    before = set(s.objects)
    bpy.ops.import_scene.gltf(filepath=f"{ASSETS}/polyhaven/{name}/{name}_2k.gltf")
    objs = list(set(s.objects) - before)
    top = [o for o in objs if o.parent is None]
    for o in top:
        o.location = bl(x, 0, z)
    for o in objs:
        o.pass_index = 1  # occluder mask
    return objs


def build(c, scale):
    outdoor_world(HDRI, HDRI_TURN)
    ground = [grass_ground(), *grass_tufts(300, 3.4, 4.6)]  # tufts only nearer than the fox ever comes
    occluders = model("tree_small_02", *TREE) + model("painted_wooden_bench", *BENCH)  # as modelled: bench seat faces the camera
    figure, place, set_frame = fox(c.obj_height, HEADING)
    return SimpleNamespace(figure=figure, hidden_for_object=[*ground, *occluders], markers=add_markers(c),
                           set_frame=set_frame, place=place)


def depth(c, s, L, out, frames, scale):
    """depth/0000.exr (zc of the background at each pixel centre) and occluders/0000.png."""
    import OpenImageIO as oiio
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
    bpy.ops.render.render(write_still=True)
    passes = {}  # Blender 5 writes each pass as its own EXR part (an OIIO subimage)
    for i in range(oiio.ImageInput.open(tmp).spec().get_int_attribute("oiio:subimages", 1)):
        buf = oiio.ImageBuf(tmp, i, 0)
        for k, name in enumerate(buf.spec().channelnames):
            passes[name] = buf.get_pixels(oiio.FLOAT)[..., k]
    z = next(v for n, v in passes.items() if n.endswith("Depth.Z"))
    idx = next(v for n, v in passes.items() if n.endswith("Index.X"))
    os.remove(tmp)
    s.cycles.samples, s.cycles.use_denoising, s.cycles.filter_width, s.render.filepath = saved
    s.render.image_settings.media_type = "IMAGE"
    s.render.image_settings.file_format, s.render.image_settings.color_depth = "PNG", "8"
    vl.use_pass_z = vl.use_pass_object_index = False
    h, w = z.shape
    zc = z.copy()  # Cycles' depth pass already is the distance along the camera axis (checked below)
    zc[z > 1e9] = 1e10  # sky
    for d in ("depth", "occluders"):
        os.makedirs(f"{out}/{d}", exist_ok=True)
    o = oiio.ImageBuf(oiio.ImageSpec(w, h, 1, oiio.FLOAT))
    o.set_pixels(oiio.ROI(), zc.astype(np.float32)[..., None])
    o.write(f"{out}/depth/0000.exr")
    m = oiio.ImageBuf(oiio.ImageSpec(w, h, 1, oiio.UINT8))
    m.set_pixels(oiio.ROI(), np.where(idx > 0.5, 255, 0).astype(np.uint8)[..., None])
    m.write(f"{out}/occluders/0000.png")
    # Check on ground pixels: zc from the formula for the ground point seen through the pixel centre.
    t, worst = math.radians(c.theta_deg), 0
    for u, v in [(100, 540), (640, 500), (1000, 450), (300, 400), (1200, 540)]:  # above the tufts
        i, j = int(u * scale), int(v * scale)
        k = ((j + 0.5) / scale - c.cy) / c.f  # the centre of the pixel the pass sampled
        gz = c.cam_h * (math.cos(t) - k * math.sin(t)) / (math.sin(t) + k * math.cos(t))
        want, got = c.zc(0, gz), zc[j, i]
        worst = max(worst, abs(got / want - 1))
        print(f"depth check pixel ({u}, {v}): formula zc {want:.4f} m, depth pass {got:.4f} m, "
              f"mask {int(idx[j, i] > 0.5)}")
    print(f"depth check: worst {100 * worst:.3f} % -> {'PASS' if worst <= 0.01 else 'FAIL'}")


if __name__ == "__main__":
    main(CLIP, build, {"depth": depth, "backdrop": backdrop})  # backdrop last: it adds a floor and a wall
