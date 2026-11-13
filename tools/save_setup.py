"""Merges the set-up text the page shows on P into web/clips/<bg>.json.
Usage: .venv/bin/python tools/save_setup.py <bg> < setup.json   (or paste the text, then Ctrl+D)"""
import json
import sys
from pathlib import Path


def merge(old, new):
    """`old` with the "setup" of `new` and its "objects" entries, keeping everything else."""
    if set(new.get("setup", {})) != {"theta_deg", "f", "sun", "shadow"}:
        raise ValueError('expected {"setup": {"theta_deg", "f", "sun", "shadow"}, "objects": {...}}')
    objects = {**old.get("objects", {})}
    for name, values in new.get("objects", {}).items():
        objects[name] = {**objects.get(name, {}), **values}
    return {**old, "setup": new["setup"], "objects": objects}


if __name__ == "__main__":
    lists = [Path("web/clips.json"), Path("web/clips.local.json")]
    names = [e if isinstance(e, str) else e["name"] for f in lists if f.exists() for e in json.loads(f.read_text())]
    if sys.argv[1] not in names:
        sys.exit(f"{sys.argv[1]} is not in web/clips.json or web/clips.local.json")
    path = Path("web/clips") / f"{sys.argv[1]}.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps(merge(old, json.load(sys.stdin))) + "\n")
    print(f"wrote {path}")
