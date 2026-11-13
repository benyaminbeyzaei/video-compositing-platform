# From two plain video files to the live page: runs background.py (with light.py), gbuffer.py (so the light keys relight the
# background), object.py, normals.py (model method, so the light keys shade the object by direction) and (with --depth) depth.py one after
# another (each model needs several GB of memory), lists the pair in web/clips.local.json and prints the address.
# Run: prep/.venv/bin/python prep/pair.py <background video> <object video> --name <pair>
#          [--object-height M] [--camera-height M] [--depth] [--force] [--port 8000]
#      -> data/prepared/<pair>-bg/, data/prepared/<pair>-obj/
# Reads nothing but the two videos. A step whose output exists is skipped unless --force.
import argparse, json, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREP = os.path.join(ROOT, "data", "prepared")
TILE, MAX_LOOP = 512, 90  # the object's square tile and the longest loop the page's sheet takes comfortably


def probe(video):
    """Width, height, frame rate and frame count."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                          "stream=width,height,r_frame_rate,nb_read_frames", "-of", "csv=p=0", video],
                         check=True, capture_output=True, text=True).stdout
    w, h, rate, n = out.strip().split(",")[:4]
    num, den = map(int, rate.split("/"))
    return int(w), int(h), num / den, int(n)


def object_input(video, pair, fps):
    """object.py takes a square video as one loop, and the page shows object frame i on background frame i:
    pad a wide or tall video to a square, scale it to TILE, convert it to the background's fps, cut to MAX_LOOP."""
    w, h, rate, n = probe(video)
    if w == h and n <= MAX_LOOP and abs(rate - fps) < 0.01:
        return video
    # shortcut: the pad is black and only the first MAX_LOOP frames are kept; pick the loop by hand if it matters.
    out = os.path.join(PREP, "inputs", f"{pair}-obj.mp4")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-frames:v", str(MAX_LOOP), "-vf",
                    f"fps={fps:g},pad='max(iw,ih)':'max(iw,ih)':(ow-iw)/2:(oh-ih)/2,scale={TILE}:{TILE}",
                    "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", out], check=True)
    w2, h2, rate2, n2 = probe(out)
    print(f"object video {w}x{h}, {rate:g} fps, {n} frames -> {out}: {w2}x{h2}, {rate2:g} fps, {n2} frames")
    return out


def step(label, output, args, force):
    """Runs the script and arguments that args() gives, unless output exists."""
    if os.path.exists(output) and not force:
        print(f"{label}: skipped, {os.path.relpath(output, ROOT)} exists")
        return
    t = time.time()
    subprocess.run([sys.executable, *args()], check=True, cwd=ROOT)
    print(f"{label}: {time.time() - t:.0f} s")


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
    p.add_argument("--depth", action="store_true", help="also estimate depth for occlusion")
    p.add_argument("--force", action="store_true", help="run every step again")
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()
    a.background, a.object = os.path.abspath(a.background), os.path.abspath(a.object)  # the tools run from ROOT
    sys.stdout.reconfigure(line_buffering=True)  # step times appear in order with the tools' own output
    bg, obj = f"{a.name}-bg", f"{a.name}-obj"
    start = time.time()

    step("background", f"{PREP}/{bg}/clip.json", lambda: ["prep/background.py", a.background, bg], a.force)
    # for backgrounds prepared before light.py; a forced background run has just written it
    step("light", f"{PREP}/{bg}/light.json", lambda: ["prep/light.py", bg], False)
    with open(f"{PREP}/{bg}/clip.json") as fh:
        clip = json.load(fh)
    if clip.get("confidence") == "low":
        print("note: the camera estimate is unsure (confidence low): occlusion starts off; on the page press [ and ]"
              " until the red line lies on the horizon, then save the set-up (prep/README.md)")
    new_h = a.camera_height and a.camera_height != clip["camera"]["h"]  # the depth must then be fitted again
    if new_h:
        clip["camera"]["h"] = a.camera_height
        clip["scale_source"] = "given"
        clip["warnings"] = [w for w in clip["warnings"] if not w.startswith("camera height not measured")]
        with open(f"{PREP}/{bg}/clip.json", "w") as fh:
            json.dump(clip, fh, indent=2)
        if os.path.exists(f"{PREP}/{bg}/depth/0000.png"):  # fitted to the old height: the next --depth fits it again
            os.remove(f"{PREP}/{bg}/depth/0000.png")
    gb, setup = f"{PREP}/{bg}/gbuffer/gbuffer.json", os.path.join(ROOT, "web", "clips", f"{bg}.json")
    saved_later = os.path.exists(gb) and os.path.exists(setup) and os.path.getmtime(setup) > os.path.getmtime(gb)
    step("gbuffer", gb, lambda: ["prep/gbuffer.py", bg], a.force or new_h or saved_later)  # baked with the camera
    height = ["--height", str(a.object_height)] if a.object_height else []
    step("object", f"{PREP}/{obj}/clip.json",
         lambda: ["prep/object.py", object_input(a.object, a.name, clip["fps"]), obj, *height], a.force)

    def set_height(c):  # a skipped object step keeps its cut-out; only the size changes
        c["tile"]["px_per_m"] *= c["object_height"] / a.object_height
        c.update(object_height=a.object_height, height_source="given")
    if a.object_height:
        update_json(f"{PREP}/{obj}/clip.json", set_height)
    step("normals", f"{PREP}/{obj}/object_normal_model_sheet.png",
         lambda: ["prep/normals.py", f"{PREP}/{obj}", "--method", "model"], a.force)

    local = os.path.join(ROOT, "web", "clips.local.json")
    entries = json.load(open(local)) if os.path.exists(local) else []
    entries = [e for e in entries if e["name"] not in (bg, obj)] + [
        {"name": bg, "path": f"data/prepared/{bg}", "kind": "background"},
        {"name": obj, "path": f"data/prepared/{obj}", "kind": "object"}]
    with open(local, "w") as fh:
        json.dump(entries, fh, indent=1)

    if a.depth:
        step("depth", f"{PREP}/{bg}/depth/0000.png", lambda: ["prep/depth.py", bg, bg], a.force or new_h)
    print(f"done in {time.time() - start:.0f} s. Start the server from {ROOT}:\n"
          f"  python3 -m http.server {a.port} --bind 127.0.0.1\n"
          f"then open http://127.0.0.1:{a.port}/web/?obj={obj}&bg={bg}&normals=model")


if __name__ == "__main__":
    main()
