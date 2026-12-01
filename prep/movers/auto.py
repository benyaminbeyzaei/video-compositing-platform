# Movers stage, auto method (the default): measures how much of the video moves and takes none (everything estimated
# once, the cheap path) below a threshold, frame_diff above it; the measurement and the choice go into movers.json.
# inputs: as frame_diff   params: none   -> as the method it takes (docs/CONTRACTS.md)
import json

from movers import frame_diff, none
from plate.median import MOTION_PX

VERSION = 1
# A video takes frame_diff when at least FRAMES_SHARE of its frames have a moving blob and on average at most PIXEL_MAX of
# its pixels move. Chosen from the benchmark clips (plan 041): the still ones measure 0 of frames (lawn-cloud-v1 0.13,
# from cloud shadows), park-movers-v1 1.0 (the second fox is in every frame) with 0.95 % of pixels; the clips whose camera
# moves (park-dolly-v1 1.0 px, park-pullback-v1 2.2 px, under MOTION_PX) have every frame moving too, but 4.6 % and 3.8 %
# of pixels: the whole picture drifts against the plate. 0.25 and 3 % sit between them.
# shortcut: a busy scene with many large movers (a crowd) passes PIXEL_MAX and gets none; force frame_diff in its config.
FRAMES_SHARE = 0.25
PIXEL_MAX = 0.03


def run(inputs, out, params):
    plate = json.load(open(f"{inputs['plate']}/plate.json"))
    if plate["camera_motion_px"] > MOTION_PX:  # the plate is wrong anyway; the difference to it is the camera's motion
        return none.write(
            out,
            "auto",
            f"the camera moves ({plate['camera_motion_px']:.0f} px): frames are not compared with the plate",
        )
    clip, s, per_frame = frame_diff.detections(inputs)
    m = frame_diff.measure(clip, s, per_frame)
    busy = m["frames_share"] >= FRAMES_SHARE and m["pixel_share"] <= PIXEL_MAX
    why = (
        f"{m['frames_share']:.0%} of frames have moving things, {m['pixel_share']:.2%} of pixels on average; "
        f"frame by frame from {FRAMES_SHARE:.0%} of frames up to {PIXEL_MAX:.0%} of pixels (more: the whole picture "
        f"changes, as with a moving camera)"
    )
    print(f"movers auto: {why} -> {'frame_diff' if busy else 'none'}")
    if not busy:
        return none.write(out, "auto", why, m)
    frame_diff.write(inputs, out, "auto", why, m)
