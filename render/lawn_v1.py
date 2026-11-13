# Renders the lawn-v1 test clip. Run:
#   blender -b -P render/lawn_v1.py -- --out data/clips/lawn-v1 [--frames N] [--scale S]
#       [--only background|reference|object|markers|encode] [--frame-list 0,60,130]
# A full run (no options) also writes clip.json, track.json, atlas.mp4 and reference.mp4.
import math, os, sys
from types import SimpleNamespace

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import Clip, add, bl, main, material, add_markers, LOOP


def walk(f):
    """Foot position (x, z) on frame f; 2 m/s = 1/15 m per frame."""
    if f < 30:
        return 0.0, 8 + f / 15
    if f < 60:
        return (f - 30) / 15, 10.0
    if f < 120:
        return 2.0, 10 - (f - 60) / 15
    return 2 - (f - 120) / 15, 6.0


SKY_STRENGTH = 0.8  # the plain sky's brightness, also recorded by lawn_light_v1.py

CLIP = Clip("lawn-v1", {"level": 1, "ground": "flat", "occluders": "none", "camera": "fixed"},
            cam_h=1.6, theta_deg=8.0, lens=35.0, sun=(-0.689, 0.643, -0.334),  # ground -> sun
            obj_height=1.0, ref_z=8.0, walk=walk,
            markers=[(0, 6), (2, 6), (-2, 10), (0, 14), (3, 14)])  # (X, Z) of the check spheres


def empty(name, parent=None, loc=(0, 0, 0)):
    e = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(e)
    e.parent, e.location = parent, loc
    return e


def build(c, scale):
    s = bpy.context.scene
    world = bpy.data.worlds.new("sky")
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.45, 0.65, 1.0, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = SKY_STRENGTH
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
    markers = add_markers(c)

    def set_frame(f):
        fine.inputs["W"].default_value = f * 0.002
        swing = math.sin(2 * math.pi * f / LOOP)
        arms[0].rotation_euler.x, arms[1].rotation_euler.x = 0.6 * swing, -0.6 * swing
        neck.rotation_euler.z = 0.7 * swing

    def place(x, z):
        root.location = bl(x, 0, z)

    figure = [o for o in s.objects if o.parent in (root, *arms, neck)]
    return SimpleNamespace(figure=figure, hidden_for_object=[ground], markers=markers,
                           set_frame=set_frame, place=place)


if __name__ == "__main__":
    main(CLIP, build)
