# Builds the clip.json the page reads from the stages' own files (docs/CONTRACTS.md, Assembled for the page). The stages
# write into the prepared folder under their own names, so clip.json is the only file made here; nothing else writes it.
# prep/pair.py calls it; after running stages by hand (prep/stage.py): prep/.venv/bin/python prep/assemble.py <folder>
import json, os, sys

PLATE_WARNING = "the camera moves"  # the start of the plate stage's only warning


def load(path):
    return json.load(open(path)) if os.path.exists(path) else {}


def pick(data, *keys):
    return {k: data[k] for k in keys if k in data}


def write(folder, clip):
    with open(f"{folder}/clip.json", "w") as fh:
        json.dump(clip, fh, indent=2)


def background(folder, version):
    """clip.json of a prepared background from plate.json, camera.json and (once made) shadow.json."""
    plate, camera, shadow = (load(f"{folder}/{n}.json") for n in ("plate", "camera", "shadow"))
    write(folder, {"name": os.path.basename(folder), "prepared": True, **pick(plate, "source", "input"), "version": version,
                   **pick(plate, "width", "height", "fps", "frames"),
                   **pick(camera, "camera", "confidence", "horizon_spread_px", "occlusion"),
                   **pick(plate, "camera_motion_px"), **pick(camera, "scale_source", "estimates"),
                   "warnings": camera.get("warnings", []) + plate.get("warnings", []), "sun": None,
                   **pick(plate, "atlas"), **shadow})


def obj(folder, record=None):
    """clip.json of a prepared object from matte.json; record: the input video's (pair.py), when known."""
    matte = load(f"{folder}/matte.json")
    write(folder, {"name": os.path.basename(folder), "prepared": True,
                   **pick(matte, "source", "method", "loop", "object_height", "height_source", "tile"), "sun": None,
                   **pick(matte, "object_sheet"), **({"input": record} if record else {})})


SHADOW = ("sun_source", "sun_confidence", "sun_reason", "shadow", "shadow_source", "sun_estimates", "shadow_warnings",
          "shadow_recipe")


def split(folder):
    """A folder prepared before the stages (only a clip.json): writes the stage files it would have, so prep/pair.py
    skips the stages and keeps a camera height set by hand. Nothing when the stage files are there."""
    # shortcut: kept until every prepared folder in use has been run once with the stages; plan 028 changes the layout.
    clip = load(f"{folder}/clip.json")
    if not clip or os.path.exists(f"{folder}/plate.json") or os.path.exists(f"{folder}/matte.json"):
        return
    if "atlas" in clip:  # a background
        warnings = clip.get("warnings", [])
        plate = pick(clip, "source", "input", "width", "height", "fps", "frames", "camera_motion_px")
        plate["warnings"] = [w for w in warnings if w.startswith(PLATE_WARNING)]
        plate["atlas"] = clip["atlas"]
        camera = pick(clip, "camera", "confidence", "horizon_spread_px", "occlusion", "scale_source", "estimates")
        camera["warnings"] = [w for w in warnings if not w.startswith(PLATE_WARNING)]
        stages = {"plate": plate, "camera": camera}
        if "shadow_recipe" in clip:
            stages["shadow"] = {"sun": clip["sun"], **pick(clip, *SHADOW)}
    else:
        stages = {"matte": pick(clip, "source", "method", "loop", "object_height", "height_source", "tile", "object_sheet")}
    for name, data in stages.items():
        with open(f"{folder}/{name}.json", "w") as fh:
            json.dump(data, fh, indent=2)
    print(f"{folder}: split clip.json into {', '.join(n + '.json' for n in stages)}")


if __name__ == "__main__":
    folder = os.path.abspath(sys.argv[1])
    old = load(f"{folder}/clip.json")  # pair.py's values: the version, the object video's record
    if os.path.exists(f"{folder}/matte.json"):
        obj(folder, old.get("input"))
    else:
        background(folder, old.get("version", 1))
    print(f"wrote {folder}/clip.json")
