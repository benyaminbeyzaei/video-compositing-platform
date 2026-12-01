# Renders lawn-v1 with light that changes over the clip. Run:
#   blender -b -P render/lawn_light_v1.py -- --light cloud --out data/clips/lawn-cloud-v1 [lawn_v1.py options]
#   blender -b -P render/lawn_light_v1.py -- --light sunmove --out data/clips/lawn-sunmove-v1
# cloud: the sun strength dips from 1.0 to 0.25 around frame 75 and back (a passing cloud).
# sunmove: the sun turns 60 degrees about the vertical at constant speed, same height.
import copy, math, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import N_FRAMES, main, object_passes, write_light
from lawn_v1 import CLIP, SKY_STRENGTH, build

i = sys.argv.index("--light")
kind = sys.argv[i + 1]
del sys.argv[i : i + 2]  # the shared option parser does not know --light
SUN = tuple(v / math.hypot(*CLIP.sun) for v in CLIP.sun)  # lawn-v1's sun, made exactly unit length


def cloud(f):
    return SUN, 0.625 + 0.375 * math.cos(2 * math.pi * f / (N_FRAMES - 1)), 1.0


def sunmove(f):
    a = math.radians(60 * f / (N_FRAMES - 1))
    x, y, z = SUN
    return (x * math.cos(a) + z * math.sin(a), y, -x * math.sin(a) + z * math.cos(a)), 1.0, 1.0


c = copy.copy(CLIP)
c.name = f"lawn-{kind}-v1"
c.complexity = {**CLIP.complexity, "light": "changing"}
c.light = {"cloud": cloud, "sunmove": sunmove}[kind]
c.extra_json = {"light_frame0": {"sun": list(SUN), "sun_strength": CLIP.sun_energy, "sky_strength": SKY_STRENGTH}}

if __name__ == "__main__":
    main(c, build, {"light": write_light, "passes": object_passes})
