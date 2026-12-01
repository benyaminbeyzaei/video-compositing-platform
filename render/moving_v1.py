# Renders the three clips where things move (plan 038), all built on park-v1's scene (park_v1.py):
#   blender -b -P render/moving_v1.py -- --scene movers   --out data/clips/park-movers-v1    (fixed camera, level 3)
#   blender -b -P render/moving_v1.py -- --scene dolly    --out data/clips/park-dolly-v1     (camera moves closer)
#   blender -b -P render/moving_v1.py -- --scene pullback --out data/clips/park-pullback-v1  (camera moves back and right)
# Same options and outputs as park_v1.py, except that background/, depth/ and occluders/ have all 150 frames, movers/
# (white where a moving scene object is) is added, and track.json holds the camera of every frame. render/README.md.
import os, sys
from types import SimpleNamespace

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import Clip, add, backdrop, bl, fox, main, material, polyline
from park_v1 import BENCH, CLIP as PARK, HEADING, PATH, SUN, SUN_ENERGY, TREE, build, depth


def keyed(*keys):
    """Piecewise-linear (x, z) through keys (frame, x, z), held before the first and after the last key."""

    def at(f):
        if f <= keys[0][0]:
            return keys[0][1:]
        for (f0, x0, z0), (f1, x1, z1) in zip(keys, keys[1:]):
            if f <= f1:
                t = (f - f0) / (f1 - f0)
                return x0 + (x1 - x0) * t, z0 + (z1 - z0) * t
        return keys[-1][1:]

    return at


def ball(radius, path):
    """A red and white chequered ball rolling along `path` (frame -> (x, z)) without slipping."""
    m = material("ball", (0.6, 0.05, 0.03))
    nt = m.node_tree
    chk = nt.nodes.new("ShaderNodeTexChecker")
    chk.inputs["Color1"].default_value, chk.inputs["Color2"].default_value = (0.6, 0.05, 0.03, 1), (0.8, 0.8, 0.8, 1)
    chk.inputs["Scale"].default_value = 3
    nt.links.new(chk.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"])
    o = add("uv_sphere", m, None, bl(0, radius, 0), radius=radius, segments=48, ring_count=24)
    o.rotation_mode = "XYZ"

    def update(f):
        x, z = path(f)
        o.location = bl(x, radius, z)
        o.rotation_euler = (0, (x - path(0)[0]) / radius, 0)  # the paths here only run along X

    return [o], update


def walker(height, heading, path):
    """A second fox, walking along `path` with the same walk cycle (it follows the scene frame)."""
    objs, place, _ = fox(height, heading)
    return objs, lambda f: place(*path(f))


def build_moving(c, scale, occluders, movers):
    L = build(c, scale, occluders)
    parts = [make() for make in movers]
    for objs, _ in parts:
        for o in objs:
            o.pass_index = 2  # the movers mask; static occluders are 1
    fox_frame = L.set_frame

    def set_frame(f):
        fox_frame(f)
        for _, update in parts:
            update(f)

    L.set_frame = set_frame
    L.hidden_for_object = [*L.hidden_for_object, *(o for objs, _ in parts for o in objs)]
    return L


def shifted(points, dz):
    return [(x, z + dz) for x, z in points]


DZ = 1.5  # dolly: park-v1's layout 1.5 m further away, so the fox stays in view when the camera is 3 m closer
SCENES = {
    # Fixed camera. A ball rolls left to right in front of the fox's path (frames 30-140, in front of the fox about
    # frame 100); a bigger fox walks right to left behind it (behind the fox about frame 51).
    "movers": dict(
        name="park-movers-v1",
        level=3,
        path=PATH,
        occluders=[("tree_small_02", *TREE), ("painted_wooden_bench", *BENCH)],
        movers={
            "ball": (0.2, keyed((30, -4.5, 6.2), (140, 4.5, 6.2))),
            "fox": (0.9, 270, keyed((0, 5.0, 12.0), (149, -5.0, 12.0))),
        },
        cam=None,
        markers=PARK.markers,
    ),
    # The camera moves 3 m forward at constant speed; the pole on the right leaves the picture, the tree top and the
    # grass clumps leave it at the top and bottom.
    "dolly": dict(
        name="park-dolly-v1",
        level=4,
        path=shifted(PATH, DZ),
        occluders=[
            ("tree_small_02", TREE[0], TREE[1] + DZ),
            ("painted_wooden_bench", BENCH[0], BENCH[1] + DZ),
            ("pole", 2.6, 7.0),
        ],
        movers={},
        cam=keyed((0, 0, 0), (149, 0, 3.0)),
        markers=[(0, 8), (1.5, 8), (-1.5, 8), (0, 13), (2, 13)],
    ),
    # The camera moves 2.5 m back and 1.2 m right. A fox walks left to right behind a crate in the bench's place
    # (1.8 m wide, 0.8 m high: the bench's open seat would show it) and comes out again; a ball rolls out of the
    # picture on the right (out of view in frames 47-86) and back in; the fox is fully hidden in frames 24-39.
    "pullback": dict(
        name="park-pullback-v1",
        level=4,
        path=PATH,
        occluders=[("tree_small_02", *TREE), ("box", *BENCH, 0, 3)],
        movers={
            "fox": (0.6, 90, keyed((0, -4.2, 7.8), (149, -4.2 + 149 / 15, 7.8))),
            "ball": (0.2, keyed((0, 1.0, 7.0), (70, 6.5, 7.0), (149, 1.0, 7.0))),
        },
        cam=keyed((0, 0, 0), (149, 1.2, -2.5)),
        markers=PARK.markers,
    ),
}


def clip(k):
    d = SCENES[k]
    movers = [(lambda a=a: ball(*a)) if name == "ball" else (lambda a=a: walker(*a)) for name, a in d["movers"].items()]
    cam = d["cam"]
    c = Clip(
        d["name"],
        {
            "level": d["level"],
            "ground": "flat",
            "occluders": "moving" if movers else "static",
            "camera": "moving" if cam else "fixed",
        },
        cam_h=PARK.cam_h,
        theta_deg=PARK.theta_deg,
        lens=PARK.lens,
        sun=SUN,
        sun_energy=SUN_ENERGY,
        obj_height=0.6,
        ref_z=8.0,
        walk=lambda f: polyline(d["path"], f),
        markers=d["markers"],
        cam_move=cam,
        extra_json={
            **PARK.extra_json,
            "occluders": {m: [x, z] for m, x, z, *_ in d["occluders"]},
            "path": d["path"],
            "movers": {
                name: {
                    "kind": name,
                    "size_m": a[0],
                    "path_frame_x_z": [[f, *a[-1](f)] for f in (0, 30, 60, 90, 120, 149)],
                }
                for name, a in d["movers"].items()
            },
            "depth": "depth/NNNN.exr: zc in metres per pixel centre, background only, every frame; sky 1e10",
            "movers_mask": "movers/NNNN.png: white where a moving scene object is (occluders/ includes it)",
        },
    )
    return c, lambda c, scale: build_moving(c, scale, d["occluders"], movers)


if __name__ == "__main__":
    i = sys.argv.index("--scene")
    k = sys.argv[i + 1]
    del sys.argv[i : i + 2]  # the shared option parser does not know it
    c, b = clip(k)
    main(c, b, {"depth": depth, "backdrop": backdrop})  # backdrop last: it adds a floor and a wall
