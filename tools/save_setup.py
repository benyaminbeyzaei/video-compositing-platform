"""Merges the set-up text the page shows on P into web/clips/<bg>.json. For a run of prep/run.py (<config>.<video>) the
"setup" also goes into data/inputs/<video>.json, the video's own settings, so the next prep/run.py makes the stages that
use the camera again.
Usage: .venv/bin/python tools/save_setup.py <bg> < setup.json   (or paste the text, then Ctrl+D)"""
import json
import sys
from pathlib import Path


def merge(old, new):
    """`old` with the "setup" of `new` and its "objects" entries, keeping everything else. The page writes six set-up
    keys: light is "sun" or "lamp", lamp is [X, Z, height] in metres or null. Exports from before plan 051 have only the
    first four and get the sun and no lamp."""
    keys = set(new.get("setup", {}))
    if keys == {"theta_deg", "f", "sun", "shadow"}:
        new = {**new, "setup": {**new["setup"], "light": "sun", "lamp": None}}
    elif keys != {"theta_deg", "f", "sun", "shadow", "light", "lamp"}:
        raise ValueError('expected {"setup": {"theta_deg", "f", "sun", "shadow"[, "light", "lamp"]}, "objects": {...}}')
    objects = {**old.get("objects", {})}
    for name, values in new.get("objects", {}).items():
        objects[name] = {**objects.get(name, {}), **values}
    return {**old, "setup": new["setup"], "objects": objects}


if __name__ == "__main__":
    lists = [Path("web/clips.json"), Path("web/clips.local.json")]
    entries = {e if isinstance(e, str) else e["name"]: e for f in lists if f.exists() for e in json.loads(f.read_text())}
    if sys.argv[1] not in entries:
        sys.exit(f"{sys.argv[1]} is not in web/clips.json or web/clips.local.json")
    path = Path("web/clips") / f"{sys.argv[1]}.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    new = json.load(sys.stdin)
    path.write_text(json.dumps(merge(old, new)) + "\n")
    print(f"wrote {path}")
    folder = Path(entries[sys.argv[1]]["path"]) if isinstance(entries[sys.argv[1]], dict) else None
    if folder and folder.parts[:2] == ("data", "runs"):
        video = Path("data/inputs") / f"{folder.name}.json"
        video.parent.mkdir(parents=True, exist_ok=True)
        settings = json.loads(video.read_text()) if video.exists() else {}
        video.write_text(json.dumps({**settings, "setup": new["setup"]}, indent=1) + "\n")
        print(f"wrote {video}: run prep/run.py again so the stages that use the camera follow the set-up")
