"""Builds the starter set that tools/setup.py downloads on a new machine: one zip to upload, and tools/starter.json.

    .venv/bin/python tools/make_starter.py [--out dist/starter]

It writes <out>/vc-starter.zip, with paths relative to the checkout's root:
  - the chosen backgrounds and objects (STARTER, ids of app/catalog.config.json) as the page and the live methods read
    them: rendered clips without their frame folders, every config's run of them, their catalogue entries and
    pictures, the page's lists (web/clips.local.json, web/clips/<run>.json) and the input videos, each with its
    settings file, all under data/inputs/ (here some are in the older data/prepared/inputs/);
  - data/models/compositor/: the V-JEPA compositor's heads and media, the V-JEPA 2.1 checkpoint with the official code
    at its pinned commit, and DINOv3-B, each with its licence file.
and tools/starter.json: the zip's name, size and SHA-256, keeping the "url" already written there. Upload the zip, put
its link into tools/starter.json, commit it.
"""

import argparse, hashlib, json, os, sys, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from build_catalog import folder  # noqa: E402  a page name's folder

STARTER = {"backgrounds": ["lawn", "park", "park-movers", "garden"], "objects": ["figure", "fox-towards", "person"]}
SKIP_DIRS = {"background", "reference", "preview", "cache", "__pycache__", ".git"}  # frame folders, model caches
SKIP_ENDS = (".exr",)
STORED = (".pt", ".safetensors", ".mp4", ".mkv", ".jpg", ".png", ".webm")  # already compressed: stored as they are
MANIFEST = ROOT / "tools" / "starter.json"
VIDEO_DIRS = ("data/inputs", "data/prepared/inputs")  # where prep/run.py finds a video, in its order


def input_files(video, root=ROOT):
    """A video's files as {path in the zip: file}: the video from the first of VIDEO_DIRS that has it and its settings
    file when there is one, both under data/inputs/. Stops when the video is in neither folder."""
    hits = [f for d in VIDEO_DIRS for f in sorted((root / d).glob(f"{video}.*")) if f.suffix != ".json"]
    if not hits:
        sys.exit(
            f"no source video {video} in {' or '.join(VIDEO_DIRS)}: a starter install could not run a config on it"
        )
    settings = root / "data/inputs" / f"{video}.json"
    return {f"data/inputs/{f.name}": f for f in [hits[0]] + [settings] * settings.exists()}


def files(path):
    """Every file under path (links to files and folders followed) that the page or a method reads."""
    if path.is_file():
        yield path
    for folder, dirs, names in os.walk(path, followlinks=True):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        for name in sorted(names):
            if not name.endswith(SKIP_ENDS):
                yield Path(folder) / name


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", default="dist/starter")
    args = p.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    catalog = json.loads((ROOT / "data/catalog/catalog.json").read_text())
    paths, names, inputs = set(), set(), {}
    for shelf, ids in STARTER.items():
        catalog[shelf] = [item for item in catalog[shelf] if item["id"] in ids]
        if missing := set(ids) - {item["id"] for item in catalog[shelf]}:
            sys.exit(f"not in the catalogue: {', '.join(sorted(missing))} (run tools/build_catalog.py)")
        for item in catalog[shelf]:
            item["versions"] = [v for v in item["versions"] if folder(v["name"]).is_dir()]
            for v in item["versions"]:
                names.add(v["name"])
                paths |= {
                    folder(v["name"]),
                    ROOT / "data/catalog" / ("bg" if shelf == "backgrounds" else "obj") / v["name"],
                    ROOT / "web/clips" / f"{v['name']}.json",
                }
            if item.get("video"):
                inputs |= input_files(item["video"])
    local = [e for e in json.loads((ROOT / "web/clips.local.json").read_text()) if e["name"] in names]
    paths.add(ROOT / "data/models/compositor")  # links followed: the checkpoint and the V-JEPA code may be links here

    zip_path = out / "vc-starter.zip"
    count = 0
    with zipfile.ZipFile(zip_path, "w", allowZip64=True) as z:
        for path in sorted(paths):
            for f in files(path):
                name = path.relative_to(ROOT) / f.relative_to(path) if path.is_dir() else path.relative_to(ROOT)
                z.write(f, str(name), zipfile.ZIP_STORED if f.suffix in STORED else zipfile.ZIP_DEFLATED)
                count += 1
        for name, f in sorted(inputs.items()):
            z.write(f, name, zipfile.ZIP_STORED if f.suffix in STORED else zipfile.ZIP_DEFLATED)
            count += 1
        z.writestr("data/catalog/catalog.json", json.dumps(catalog), zipfile.ZIP_DEFLATED)
        z.writestr("web/clips.local.json", json.dumps(local, indent=1), zipfile.ZIP_DEFLATED)

    old = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    manifest = {
        "name": zip_path.name,
        "size": zip_path.stat().st_size,
        "sha256": sha256(zip_path),
        "url": old.get("url", ""),
    }
    MANIFEST.write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"{count} files, {manifest['size'] / 1e6:.0f} MB: {zip_path}")
    print(f'upload it, then put its link as "url" in {MANIFEST.relative_to(ROOT)}')


if __name__ == "__main__":
    main()
