# From two plain video files to the live page: runs background.py (with light.py and the ground-row picture, depth.py
# --rows-only, so the object goes behind things), gbuffer.py (so the light keys relight the background), object.py,
# normals.py (model method, so the light keys shade the object by direction) and (with --depth) depth.py one after
# another (each model needs several GB of memory), lists the pair in web/clips.local.json and prints the address.
# Then prep/shadow.py writes the object's first shadow, estimated from the scene's own shadows, into clip.json.
# Run: prep/.venv/bin/python prep/pair.py <background video> <object video> --name <pair>
#          [--object-height M] [--camera-height M] [--depth] [--force] [--port 8000]
#      -> data/prepared/<pair>-bg/, data/prepared/<pair>-obj/
# Reads nothing but the two videos. A step whose output exists is skipped unless --force; the G-buffer and the depth are
# also made again when the camera or the depth recipe they were made with (stored beside them) is not the current one, the
# ground rows when their recipe is not, the shadow when its camera or recipe is not.
# A name made from other videos stops the run, unless --force.
import argparse, json, os, subprocess, sys, time

from background import check_input, input_record, probe
from depth import ROWS_RECIPE, camera, made_with, recipe
import shadow

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREP = os.path.join(ROOT, "data", "prepared")
TILE, BIG_TILE_LOOP, MAX_LOOP = 512, 150, 300  # tile size; longer loops get SMALL_TILE so the sheet stays in GPU memory
SMALL_TILE = 384
CUT_S = 17  # seconds per frame of object.py with BiRefNet on this laptop's CPU (6 threads, plan 020: 2574 s for 150)


def object_input(video, pair, fps):
    """object.py takes a square video as one loop, and the page shows object frame i on background frame i:
    pad a wide or tall video to a square, scale it to the tile size, convert it to the background's fps, cut to MAX_LOOP."""
    w, h, rate, n = probe(video)
    loop = round(n * fps / rate)  # after the frame-rate conversion
    if loop > MAX_LOOP:
        print(f"warning: the object video has {loop} frames at {fps:g} fps; only the first {MAX_LOOP} are used")
        loop = MAX_LOOP
    tile = TILE if loop <= BIG_TILE_LOOP else SMALL_TILE
    print(f"object: {loop} frames of {tile} px; the cut-out takes about {loop * CUT_S / 60:.0f} min ({CUT_S} s per frame)")
    if w == h == tile and n <= MAX_LOOP and abs(rate - fps) < 0.01:
        return video
    # shortcut: the pad is black and a loop longer than MAX_LOOP is cut, not looped smoothly (the whole loop is one sheet
    # texture and the cut-out takes CUT_S s per frame); upgrade to a video texture when objects longer than 10 s matter.
    out = os.path.join(PREP, "inputs", f"{pair}-obj.mp4")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-frames:v", str(MAX_LOOP), "-vf",
                    f"fps={fps:g},pad='max(iw,ih)':'max(iw,ih)':(ow-iw)/2:(oh-ih)/2,scale={tile}:{tile}",
                    "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", out], check=True)
    w2, h2, rate2, n2 = probe(out)
    print(f"object video {w}x{h}, {rate:g} fps, {n} frames -> {out}: {w2}x{h2}, {rate2:g} fps, {n2} frames")
    return out


def step(label, output, args, force):
    """Runs the script and arguments that args() gives, unless output exists. True when it ran."""
    if os.path.exists(output) and not force:
        print(f"{label}: skipped, {os.path.relpath(output, ROOT)} exists")
        return False
    t = time.time()
    subprocess.run([sys.executable, *args()], check=True, cwd=ROOT)
    print(f"{label}: {time.time() - t:.0f} s")
    return True


def update_json(path, change):
    with open(path) as fh:
        data = json.load(fh)
    change(data)
    with open(path, "w") as fh:
        json.dump(data, fh, indent=2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("background")
    p.add_argument("object")
    p.add_argument("--name", required=True)
    p.add_argument("--object-height", type=float, help="the object's real height in metres (default: keep, first run 1.0)")
    p.add_argument("--camera-height", type=float, help="the background camera's height in metres (default: estimate)")
    p.add_argument("--depth", action="store_true", help="also estimate metric depth (the ground rows are always made)")
    p.add_argument("--force", action="store_true", help="run every step again")
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()
    a.background, a.object = os.path.abspath(a.background), os.path.abspath(a.object)  # the tools run from ROOT
    sys.stdout.reconfigure(line_buffering=True)  # step times appear in order with the tools' own output
    bg, obj = f"{a.name}-bg", f"{a.name}-obj"
    start = time.time()
    check_input(f"{PREP}/{bg}", a.background, a.force)  # stops when the name was used for other videos, unless --force
    # a new object video under --force: its saved size lives in the background's set-up, which is removed (version 2+)
    new_object = check_input(f"{PREP}/{obj}", a.object, a.force, setup=bg) > 1
    had_record = os.path.exists(f"{PREP}/{obj}/clip.json") and "input" in json.load(open(f"{PREP}/{obj}/clip.json"))

    step("background", f"{PREP}/{bg}/clip.json",
         lambda: ["prep/background.py", a.background, bg, *(["--force"] if a.force else [])], a.force)
    # for backgrounds prepared before light.py; a forced background run has just written it
    step("light", f"{PREP}/{bg}/light.json", lambda: ["prep/light.py", bg], False)
    if new_object:  # so the page ignores the object size the browser saved for the old video
        update_json(f"{PREP}/{bg}/clip.json", lambda c: c.update(version=c.get("version", 1) + 1))
    with open(f"{PREP}/{bg}/clip.json") as fh:
        clip = json.load(fh)
    if clip.get("confidence") == "low":
        print("note: the camera estimate is unsure (confidence low): on the page press [ and ] until the red line lies on"
              " the horizon, then save the set-up (prep/README.md); hiding behind things does not depend on it")
    if a.camera_height and a.camera_height != clip["camera"]["h"]:
        clip["camera"]["h"] = a.camera_height
        clip["scale_source"] = "given"
        clip["warnings"] = [w for w in clip["warnings"] if not w.startswith("camera height not measured")]
        with open(f"{PREP}/{bg}/clip.json", "w") as fh:
            json.dump(clip, fh, indent=2)
    cam = made_with(camera(f"{PREP}/{bg}", bg))  # the estimate, or the saved set-up's f and theta_deg

    def stale(label, record, part):  # depth and G-buffer are baked with the camera and a recipe: made again when either changed
        made = part(json.load(open(record))) if os.path.exists(record) else {}
        why = [k for k, now in (("camera", cam), ("recipe", recipe())) if made.get(k) != now]
        if why and os.path.exists(record):
            print(f"{label}: made again, the {' and the '.join(why)} changed")
        return bool(why)
    rows = f"{PREP}/{bg}/depth/rows.json"  # no camera in it: made again only for a new recipe
    old_rows = os.path.exists(rows) and json.load(open(rows)).get("recipe") != ROWS_RECIPE
    if old_rows:
        print("rows: made again, the recipe changed")
    step("rows", f"{PREP}/{bg}/depth/rows.png", lambda: ["prep/depth.py", bg, bg, "--rows-only"], a.force or old_rows)
    # the shadow depends on the camera and the ground rows: made again when either or its recipe changed (prep/shadow.py)
    made = shadow.stored(f"{PREP}/{bg}")
    old_shadow = old_rows or made != shadow.current(cam)  # it reads the ground rows too
    if old_shadow and made:
        print("shadow: made again, the camera, the ground rows or the recipe changed")
    step("shadow", f"{PREP}/{bg}/depth/shadow_mask.png", lambda: ["prep/shadow.py", bg], old_shadow)  # --force: background.py made it
    gb = f"{PREP}/{bg}/gbuffer/gbuffer.json"
    step("gbuffer", gb, lambda: ["prep/gbuffer.py", bg], a.force or stale("gbuffer", gb, lambda d: d.get("estimated", {})))
    height = ["--height", str(a.object_height)] if a.object_height else []
    cut = step("object", f"{PREP}/{obj}/clip.json",
               lambda: ["prep/object.py", object_input(a.object, a.name, clip["fps"]), obj, *height], a.force)

    def set_height(c):  # a skipped object step keeps its cut-out; only the size changes
        c["tile"]["px_per_m"] *= c["object_height"] / a.object_height
        c.update(object_height=a.object_height, height_source="given")
    if a.object_height:
        update_json(f"{PREP}/{obj}/clip.json", set_height)
    if cut or had_record:  # an older folder without a record may hold another video: no record vouches for it
        update_json(f"{PREP}/{obj}/clip.json", lambda c: c.update(input=input_record(a.object)))
    step("normals", f"{PREP}/{obj}/object_normal_model_sheet.png",
         lambda: ["prep/normals.py", f"{PREP}/{obj}", "--method", "model"], a.force)

    local = os.path.join(ROOT, "web", "clips.local.json")
    entries = json.load(open(local)) if os.path.exists(local) else []
    entries = [e for e in entries if e["name"] not in (bg, obj)] + [
        {"name": bg, "path": f"data/prepared/{bg}", "kind": "background"},
        {"name": obj, "path": f"data/prepared/{obj}", "kind": "object"}]
    with open(local, "w") as fh:
        json.dump(entries, fh, indent=1)

    if a.depth or os.path.exists(f"{PREP}/{bg}/depth/0000.png"):  # an existing depth must follow the camera too
        step("depth", f"{PREP}/{bg}/depth/0000.png", lambda: ["prep/depth.py", bg, bg],
             a.force or stale("depth", f"{PREP}/{bg}/depth/0000.json", lambda d: d))
    print(f"done in {time.time() - start:.0f} s. Start the server from {ROOT}:\n"
          f"  python3 -m http.server {a.port} --bind 127.0.0.1\n"
          f"then open http://127.0.0.1:{a.port}/web/?obj={obj}&bg={bg}&normals=model")


if __name__ == "__main__":
    main()
