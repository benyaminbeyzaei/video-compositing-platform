"""One results table over every rendered clip: captures each page variant with tools/capture.mjs, measures it against
the clip's reference with tools/measure.py, and writes docs/results.json and docs/results.md.
The server must already run (web/README.md). Captures and their numbers in data/out/eval/<clip>/ are reused unless --force.
Sections of docs/results.md after the table (a "## " heading, written from other tools) are kept.
--prepare first makes the runs for the "from plain videos" rows with prep/run.py and the default config (PREPARED,
prepare()); without them the table stops with the command to run.
Usage: .venv/bin/python tools/evaluate.py --prepare      (once; models on the CPU, about 20 min per pair; stored outputs are reused)
       .venv/bin/python tools/evaluate.py [--port 8000] [--force]"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from measure import measure  # noqa: E402

CLIPS = ["lawn-v1", "meadow-v1", "park-v1", "lawn-cloud-v1", "lawn-sunmove-v1"]
# (key, label, page switches); every switch is listed in web/README.md, Modes.
VARIANTS = [
    ("bare", "bare background (no object)", "noobject=1"),
    ("plain", "plain composite (baseline)", "shadow=0&mask=hard&occlusion=0&light=off"),
    ("no-shadow", "ours, no shadow", "shadow=0"),
    ("hard-mask", "ours, hard mask", "mask=hard"),
    ("no-occlusion", "ours, no occlusion", "occlusion=0"),
    ("no-relight", "ours, no relighting", "light=off"),
    ("ours", "ours", ""),
]
# Clips with a run made by prep/run.py (config CONFIG) from two plain videos, only the object's height given (0.6 m, the
# true size, in data/inputs/<clip>-obj.json): the background video <clip> is the clip's background/ frames encoded as a
# plain video (prep/README.md), the object video <clip>-obj its object_backdrop.mp4. prep/run.py lists the runs
# <config>.<clip> and <config>.<clip>-obj in the git-ignored web/clips.local.json.
PREPARED = ["meadow-v1", "park-v1"]
CONFIG = "default"
# Further prepared clips listed for tools/demo.mjs, if they exist (the garden video of plan 013).
EXTRA_LOCAL = [("p017-garden", "background")]
OUT = Path("data/out/eval")


def listed():
    local = Path("web/clips.local.json")
    return json.loads(local.read_text()) if local.exists() else []


def list_extra():
    entries = listed()
    names = {e["name"] for e in entries}
    entries += [{"name": n, "path": f"data/prepared/{n}", "kind": k} for n, k in EXTRA_LOCAL
                if n not in names and Path(f"data/prepared/{n}/clip.json").exists()]
    Path("web/clips.local.json").write_text(json.dumps(entries, indent=1))


def names(clip):
    """The page names of the clip's background and object runs."""
    return f"{CONFIG}.{clip}", f"{CONFIG}.{clip}-obj"


def prepare():
    inputs = Path("data/inputs")
    inputs.mkdir(parents=True, exist_ok=True)
    for clip in PREPARED:
        if not any(Path(d, f"{clip}.mp4").exists() for d in (inputs, Path("data/prepared/inputs"))):
            subprocess.run(["ffmpeg", "-v", "error", "-framerate", "30", "-start_number", "0", "-i",
                            f"data/clips/{clip}/background/%04d.png", "-c:v", "libx264", "-crf", "16",
                            "-pix_fmt", "yuv420p", str(inputs / f"{clip}.mp4")], check=True)
        if not (inputs / f"{clip}-obj.mp4").exists():
            shutil.copyfile(f"data/clips/{clip}/object_backdrop.mp4", inputs / f"{clip}-obj.mp4")
        (inputs / f"{clip}-obj.json").write_text(json.dumps({"object_height": 0.6}) + "\n")
        subprocess.run(["prep/.venv/bin/python", "prep/run.py", "--config", CONFIG, "--background", clip,
                        "--object", f"{clip}-obj"], check=True)


def check_prepared():
    listed_names = {e["name"] for e in listed()}
    missing = [n for clip in PREPARED for n in names(clip)
               if n not in listed_names or not Path(f"data/runs/{CONFIG}/{n.split('.', 1)[1]}/clip.json").exists()]
    if missing:
        sys.exit(f"missing runs {', '.join(missing)}: run .venv/bin/python tools/evaluate.py --prepare")


def walk_for_prepared(clip, folder):
    """The clip's walk scaled by h_estimated / h_true: a video does not show absolute scale (as plan 013 and
    prep/score_background.py do). Written next to the capture for capture.mjs --track."""
    k = (json.loads(Path(f"data/runs/{CONFIG}/{clip}/clip.json").read_text())["camera"]["h"] /
         json.loads(Path(f"data/clips/{clip}/clip.json").read_text())["camera"]["h"])
    frames = json.loads(Path(f"data/clips/{clip}/track.json").read_text())["frames"]
    path = folder.with_suffix(".walk.json")
    path.write_text(json.dumps({"scale": k, "frames": [{"x": f["x"] * k, "z": f["z"] * k} for f in frames]}))
    return path


def run(clip, key, query, port, force, track=None):
    folder, numbers = OUT / clip / key, OUT / clip / f"{key}.json"
    frames = json.loads(Path(f"data/clips/{clip}/clip.json").read_text())["frames"]
    if force:
        shutil.rmtree(folder, ignore_errors=True)
        numbers.unlink(missing_ok=True)
    if len(list(folder.glob("*.png"))) != frames:
        numbers.unlink(missing_ok=True)
        cmd = ["node", "tools/capture.mjs", f"eval/{clip}/{key}", "--query", query, "--port", str(port)]
        subprocess.run(cmd + (["--track", str(track)] if track else []), check=True)
    if not numbers.exists():
        mask = Path(f"data/clips/{clip}/occluders/0000.png")
        r = measure(folder, f"data/clips/{clip}/reference", f"data/clips/{clip}/track.json",
                    mask_file=mask if mask.exists() else None, clip_dir=f"data/clips/{clip}")
        numbers.write_text(json.dumps(r, indent=2))
    return json.loads(numbers.read_text())


def table(rows):
    lines = ["| clip | variant | object box mean / max | extra flicker mean / max | overlap region mean / max | detail |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        m = r["numbers"]
        o = m.get("error_overlap")
        overlap = f"{o['mean']:.3f} / {o['max']:.3f}" if o else "-"
        lines.append(f"| {r['clip']} | {r['label']} | {m['error_box']['mean']:.3f} / {m['error_box']['max']:.3f} "
                     f"| {m['flicker']['mean']:.3f} / {m['flicker']['max']:.3f} | {overlap} | {m['detail']:.3f} |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", default=8000, type=int)
    p.add_argument("--force", action="store_true", help="capture and measure again even where results exist")
    p.add_argument("--prepare", action="store_true", help="make the pairs for the rows from plain videos, then stop")
    a = p.parse_args()
    if a.prepare:
        return prepare()
    check_prepared()
    start, rows = time.time(), []
    list_extra()
    for clip in CLIPS:
        for key, label, switches in VARIANTS:
            query = f"obj={clip}&bg={clip}" + (f"&{switches}" if switches else "")
            rows.append({"clip": clip, "variant": key, "label": label, "query": query,
                         "numbers": run(clip, key, query, a.port, a.force)})
            print(f"{clip:16} {label:30} box {rows[-1]['numbers']['error_box']['mean']:.3f}", flush=True)
        if clip in PREPARED:
            bg, obj = names(clip)
            OUT.joinpath(clip).mkdir(parents=True, exist_ok=True)
            track = walk_for_prepared(clip, OUT / clip / "from-videos")
            query = f"obj={obj}&bg={bg}"
            rows.append({"clip": clip, "variant": "from-videos", "label": "ours from plain videos", "query": query,
                         "walk_scale": json.loads(track.read_text())["scale"],
                         "numbers": run(clip, "from-videos", query, a.port, a.force, track)})
            print(f"{clip:16} {'ours from plain videos':30} box {rows[-1]['numbers']['error_box']['mean']:.3f}", flush=True)
    minutes = (time.time() - start) / 60
    Path("docs").mkdir(exist_ok=True)
    Path("docs/results.json").write_text(json.dumps({"rows": rows}, indent=2))
    old = Path("docs/results.md").read_text() if Path("docs/results.md").exists() else ""
    kept = old[old.find("\n## "):] if "\n## " in old else ""  # sections written by other tools (plan 019) stay
    Path("docs/results.md").write_text(f"""# Results

Written by `tools/evaluate.py`. Every row is the live page captured frame by frame with `tools/capture.mjs` along the clip's scripted walk and measured against the
clip's `reference/` with `tools/measure.py`; all numbers are also in `docs/results.json`, with each row's page address.

- **object box**: mean absolute colour difference (0-255) in a box around the object, mean and worst frame.
- **extra flicker**: how much more the object box changes from frame to frame than in the reference (0-255); negative
  when the box changes less than the reference (for example with no object at all).
- **overlap region**: the error where the object box overlaps the trees and bench of `park-v1` (its occluder mask).
- **detail**: mean brightness-gradient strength inside the object (the reference's object mask, shrunk 2 px) in the
  page's frames divided by the reference's; 1.0 is as sharp as the truth, below 1 blurrier. Valid only where the
  reference's object has the outline of the flat picture the page draws (`docs/REPORT.md`, Resolution and detail).
- **ours from plain videos**: background and object prepared by `prep/` from two videos with only the object's height
  given; the walk is scaled by the estimated camera height over the true one. Where the estimated camera puts the
  object far from the true box, the box error mostly measures background (`docs/REPORT.md`).

{table(rows)}
{kept}""")
    print(f"wrote docs/results.md and docs/results.json in {minutes:.1f} min")


if __name__ == "__main__":
    main()
