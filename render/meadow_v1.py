# Renders the meadow-v1 test clip (level 1: realistic empty lawn). Run:
#   blender -b -P render/meadow_v1.py -- --out data/clips/meadow-v1 [--frames N] [--scale S]
#       [--only background|reference|object|markers|encode|backdrop] [--frame-list 0,60,130]
# A full run (no options) also writes clip.json, track.json, atlas.mp4, reference.mp4 and
# object_backdrop.mp4. Assets: render/ASSETS.md.
import os, sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (
    ASSETS,
    Clip,
    add_markers,
    backdrop,
    fox,
    grass_ground,
    grass_tufts,
    hdri_sun,
    main,
    outdoor_world,
    polyline,
)

HDRI, HDRI_TURN = f"{ASSETS}/polyhaven/meadow_2/meadow_2_2k.hdr", 120  # sun behind-left of the camera
SUN, SUN_ENERGY = hdri_sun(HDRI, HDRI_TURN)
HEADING = 45  # the fox faces away and to the right, and never turns
PATH = [(-2.6, 5.0), (2.0, 9.6), (5.5, 9.6)]  # away along the heading, then across to the right

CLIP = Clip(
    "meadow-v1",
    {"level": 1, "ground": "flat", "occluders": "none", "camera": "fixed"},
    cam_h=1.4,
    theta_deg=6.0,
    lens=28.0,
    sun=SUN,
    sun_energy=SUN_ENERGY,
    obj_height=0.6,
    ref_z=6.0,
    walk=lambda f: polyline(PATH, f),
    markers=[(0, 5), (2, 5), (-2, 8), (0, 12), (3, 12)],
    static_background=True,
    extra_json={
        "object": "Quaternius Fox, walk cycle, heading_deg 45 (0 = away, 90 = right)",
        "path": PATH,
        "hdri": {"file": "meadow_2_2k.hdr", "turn_deg": HDRI_TURN},
        "sun_energy": SUN_ENERGY,
    },
)


def build(c, scale):
    outdoor_world(HDRI, HDRI_TURN)
    ground = [grass_ground(), *grass_tufts(300, 2.9, 4.6)]  # tufts only nearer than the fox ever comes
    figure, place, set_frame = fox(c.obj_height, HEADING)
    return SimpleNamespace(
        figure=figure, hidden_for_object=ground, markers=add_markers(c), set_frame=set_frame, place=place
    )


if __name__ == "__main__":
    main(CLIP, build, {"backdrop": backdrop})
