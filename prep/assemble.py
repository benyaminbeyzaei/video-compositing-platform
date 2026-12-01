# Builds the folder the page reads (docs/CONTRACTS.md, Assembled for the page): links to the stages' files (link) and
# clip.json made from their JSON files, the only file made here; nothing else writes it.
# prep/run.py calls it; after running stages by hand (prep/stage.py): prep/.venv/bin/python prep/assemble.py <folder>
import json, os, sys


def load(path):
    return json.load(open(path)) if os.path.exists(path) else {}


def pick(data, *keys):
    return {k: data[k] for k in keys if k in data}


def write(folder, clip):
    with open(f"{folder}/clip.json", "w") as fh:
        json.dump(clip, fh, indent=2)


def link(stage_folders, folder):
    """Links every file of the stage output folders into folder at the same place (their stage.json records stay out).
    The links are relative, so they hold from every checkout that shares data/."""
    for src in stage_folders:
        for where, _, files in os.walk(src):
            for f in files:
                if where == src and f == "stage.json":
                    continue
                dst = os.path.join(folder, os.path.relpath(os.path.join(where, f), src))
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                os.symlink(os.path.relpath(os.path.join(where, f), os.path.dirname(dst)), dst)


def background(folder, version, name=None):
    """clip.json of a prepared background from plate.json, camera.json, movers/movers.json and (once made) shadow.json;
    name: the page name, default the folder's."""
    plate, camera, shadow = (load(f"{folder}/{n}.json") for n in ("plate", "camera", "shadow"))
    movers = load(f"{folder}/movers/movers.json")
    write(
        folder,
        {
            "name": name or os.path.basename(folder),
            "prepared": True,
            **pick(plate, "source", "input"),
            "version": version,
            **pick(plate, "width", "height", "fps", "frames"),
            **pick(camera, "camera", "confidence", "horizon_spread_px", "occlusion"),
            **pick(plate, "camera_motion_px"),
            **pick(camera, "scale_source", "estimates"),
            "warnings": camera.get("warnings", []) + plate.get("warnings", []),
            "sun": None,
            **pick(plate, "atlas"),
            **shadow,
            **({"movers": movers} if movers else {}),
        },
    )


def obj(folder, record=None, name=None):
    """clip.json of a prepared object from matte.json; record: the input video's (prep/run.py), when known."""
    matte = load(f"{folder}/matte.json")
    write(
        folder,
        {
            "name": name or os.path.basename(folder),
            "prepared": True,
            **pick(matte, "source", "method", "loop", "object_height", "height_source", "tile"),
            "sun": None,
            **pick(matte, "object_sheet"),
            **({"input": record} if record else {}),
        },
    )


if __name__ == "__main__":
    folder = os.path.abspath(sys.argv[1])
    old = load(f"{folder}/clip.json")  # values only a runner knows: the version, the object video's record
    if os.path.exists(f"{folder}/matte.json"):
        obj(folder, old.get("input"))
    else:
        background(folder, old.get("version", 1))
    print(f"wrote {folder}/clip.json")
