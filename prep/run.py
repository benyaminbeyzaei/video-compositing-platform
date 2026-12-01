# From plain videos to the live page with a named config (configs/<name>.json: the method, params and runtime of each
# stage). Runs the stages in a fixed order, each in its own process (each model needs several GB of memory), and keeps
# each output in the store under a key of everything that produced it, so an output is made once and shared by every
# config that agrees on it, and a changed setting reruns only what depends on it (prep/README.md, Configs and the store).
# Run: prep/.venv/bin/python prep/run.py --config <name> --background <video> [--object <video>] [--force <stage>]
#      ... --runtime local   every stage on this machine (no cluster); its outputs have their own store keys
#      ... --dry-run [folder]   where each stage would run, and each cluster job's files, without running anything
#      prep/.venv/bin/python prep/run.py --list              configs, videos and the runs that exist
#      prep/.venv/bin/python prep/run.py --import-caches     once: copies the model outputs of data/prepared/*/cache/
# A video is a file in data/inputs/ or data/prepared/inputs/, named without its ending; its own settings (object_height,
# camera_height, a set-up saved from the page) are in data/inputs/<video>.json.
#   -> data/store/<stage>/<key>/ (the stage's files and stage.json, its record), data/store/models/ (the depth models'
#      outputs), data/runs/<config>/<video>/ (links into the store, clip.json, run.json), listed for the page as
#      <config>.<video> in web/clips.local.json.
import argparse, glob, hashlib, importlib, json, os, platform, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import assemble
import cluster
import metric_depth
from models import ROOT, device
from plate.median import input_record, probe

DATA = os.path.join(ROOT, "data")
STORE, RUNS, MODELS = f"{DATA}/store", f"{DATA}/runs", f"{DATA}/store/models"
CONFIGS = os.path.join(ROOT, "configs")
VIDEO_DIRS = (f"{DATA}/inputs", f"{DATA}/prepared/inputs")
# every stage in the order it runs, with what it reads: earlier stages' outputs or "video"
INPUTS = {
    "plate": ["video"],
    "camera": ["plate"],
    "light": ["plate", "camera"],
    "movers": ["video", "plate", "light"],
    "rows": ["plate"],
    "shadow": ["plate", "camera", "rows"],
    "gbuffer": ["plate", "camera"],
    "depth": ["plate", "camera"],
    "matte": ["video"],
    "normals": ["matte"],
}
OBJECT = ("matte", "normals")
MODEL_STAGES = ("camera", "rows", "shadow", "gbuffer", "depth")  # take the "cache" param: data/store/models
SETUP_STAGES = ("shadow", "gbuffer", "depth")  # use metric_depth: the saved set-up's f and theta_deg, its VERSION
VIDEO_SETTINGS = ("object_height", "camera_height", "setup")
CONFIG_KEYS, ENTRY_KEYS = {"title", "description", "kind", "stages", "untested"}, {"method", "params", "runtime"}
TILE, SMALL_TILE, BIG_TILE_LOOP, MAX_LOOP = 512, 384, 150, 300  # longer loops get SMALL_TILE so the sheet fits the GPU
CUT_S = (
    17  # seconds per frame of the matte stage with BiRefNet on this laptop's CPU (6 threads, plan 020: 2574 s for 150)
)


def methods(stage):
    return sorted(f[:-3] for f in os.listdir(f"{HERE}/{stage}") if f.endswith(".py") and f != "__init__.py")


def module(stage, method):
    return importlib.import_module(f"{stage}.{method}")


def resolve(config, name, runtime=None):
    """The config with every stage filled in: configs/depthpro-dav2.json's entry for each stage it does not name (or names
    with the same method), the default's runtime for the stage when it names none (else local), the method's PARAMS for
    the params it leaves out. runtime: every stage on this runtime instead (--runtime local: a run without the
    cluster). ValueError for any unknown key, stage, method, param or runtime."""

    def bad(why):
        raise ValueError(f"configs/{name}.json: {why}")

    default = json.load(open(f"{CONFIGS}/depthpro-dav2.json"))["stages"]
    if set(config) - CONFIG_KEYS:
        bad(f"unknown key {', '.join(sorted(set(config) - CONFIG_KEYS))}; keys: {', '.join(sorted(CONFIG_KEYS))}")
    kind = config.get("kind", "prepared")
    if kind != "prepared":
        bad(f"kind {kind!r}: the only kind is prepared")
    names = list(INPUTS)
    given = config.get("stages", {})
    for s in given:
        if s not in names:
            bad(f"unknown stage {s!r}; the stages of a {kind} config: {', '.join(names)}")
    stages = {}
    for s in names:
        entry = given.get(s, {})
        if set(entry) - ENTRY_KEYS:
            bad(
                f"stage {s}: unknown key {', '.join(sorted(set(entry) - ENTRY_KEYS))}; keys: {', '.join(sorted(ENTRY_KEYS))}"
            )
        base = default[s] if entry.get("method", default[s]["method"]) == default[s]["method"] else {}
        entry = {
            "runtime": default[s].get("runtime", "local"),
            **base,
            **entry,
            "params": {**base.get("params", {}), **entry.get("params", {})},
        }
        entry["runtime"] = runtime or entry["runtime"]
        if entry["method"] not in methods(s):
            bad(f"stage {s}: no method {entry['method']!r}; methods: {', '.join(methods(s))}")
        if entry["runtime"] != "local":
            try:
                cluster.settings(entry["runtime"])
            except ValueError as e:
                bad(f"stage {s}: {e}")
        known = getattr(module(s, entry["method"]), "PARAMS", {})
        if set(entry.get("params", {})) - set(known):
            bad(
                f"stage {s}: method {entry['method']} has no param {', '.join(sorted(set(entry['params']) - set(known)))}"
                f"; params: {', '.join(known) or 'none'}"
            )
        stages[s] = {
            "method": entry["method"],
            "params": {**known, **entry.get("params", {})},
            "runtime": entry["runtime"],
        }
    out = {
        "title": config.get("title", name),
        "description": config.get("description", ""),
        "kind": kind,
        "stages": stages,
        "untested": bool(config.get("untested")),
    }
    return out


def load_config(name, runtime=None):
    path = f"{CONFIGS}/{name}.json"
    if not os.path.exists(path):
        raise ValueError(f"no config {name}; configs: {', '.join(n for n in configs())}")
    return resolve(json.load(open(path)), name, runtime)


def configs():
    return sorted(os.path.basename(p)[:-5] for p in glob.glob(f"{CONFIGS}/*.json"))


def key(stage, entry, inputs, settings):
    """The store key of a stage's output: a hash of the stage, the method, its VERSION (with metric_depth's for the
    stages that use it), the params (defaults filled in), the keys of what it reads (a video: its content hash), the
    videos' settings it reads and the runtime when it is not local."""
    version = module(stage, entry["method"]).VERSION
    if stage in SETUP_STAGES:
        version = [version, metric_depth.VERSION]
    what = [stage, entry["method"], version, entry["params"], inputs, settings]
    if entry["runtime"] != "local":  # a GPU's output differs in rounding and has its own cost record (plan 034)
        what.append(entry["runtime"])
    return hashlib.sha1(json.dumps(what, sort_keys=True).encode()).hexdigest()[:16]


def keys(config, videos, settings):
    """Every stage's key in run order; videos: {"background": hash, "object": hash or None}; settings: per stage what it
    reads (stage_settings). The object stages only with an object."""
    out = {}
    for s, entry in config["stages"].items():
        if s in OBJECT and not videos.get("object"):
            continue
        video = videos["object" if s in OBJECT else "background"]
        out[s] = key(s, entry, {i: video if i == "video" else out[i] for i in INPUTS[s]}, settings.get(s, {}))
    return out


def stage_settings(bg, obj, fps):
    """What each stage reads of the videos' own settings: the camera the given camera height, the stages that use the
    camera the saved set-up's f and theta_deg, the matte the object's height and the background's fps (the object video
    is converted to it)."""
    out = {"matte": {"fps": fps, **{k: obj[k] for k in ("object_height",) if k in obj}}}
    if "camera_height" in bg:
        out["camera"] = {"camera_height": bg["camera_height"]}
    setup = {k: v for k, v in bg.get("setup", {}).items() if k in ("f", "theta_deg")}
    for s in SETUP_STAGES if setup else ():
        out[s] = {"setup": setup}
    return out


def find_video(name):
    for d in VIDEO_DIRS:
        hits = sorted(p for p in glob.glob(f"{d}/{glob.escape(name)}.*") if not p.endswith(".json"))
        if hits:
            return hits[0]
    raise ValueError(f"no video {name} in data/inputs/ or data/prepared/inputs/ (prep/run.py --list shows the videos)")


def video_settings(name):
    path = f"{DATA}/inputs/{name}.json"
    s = json.load(open(path)) if os.path.exists(path) else {}
    if set(s) - set(VIDEO_SETTINGS):
        raise ValueError(
            f"{path}: unknown key {', '.join(sorted(set(s) - set(VIDEO_SETTINGS)))}; keys: {', '.join(VIDEO_SETTINGS)}"
        )
    return s


def content_hash(path):
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def machine():
    cpu = platform.processor()
    if os.path.exists("/proc/cpuinfo"):
        cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), cpu)
    gpu = None
    if shutil.which("nvidia-smi"):
        names = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True
        ).stdout.split("\n")
        gpu = names[0].strip() or None
    return {
        "cpu": cpu,
        "cores": os.cpu_count(),
        "memory_mb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**20),
        "gpu": gpu,
    }


def object_input(video, fps, folder):
    """The matte stage takes a square video as one loop, and the page shows object frame i on background frame i:
    pad a wide or tall video to a square, scale it to the tile size, convert it to the background's fps, cut to MAX_LOOP.
    The video itself when it is already so, else the converted video in folder."""
    w, h, rate, n = probe(video)
    loop = round(n * fps / rate)  # after the frame-rate conversion
    if loop > MAX_LOOP:
        print(f"warning: the object video has {loop} frames at {fps:g} fps; only the first {MAX_LOOP} are used")
        loop = MAX_LOOP
    tile = TILE if loop <= BIG_TILE_LOOP else SMALL_TILE
    print(
        f"object: {loop} frames of {tile} px; the cut-out takes about {loop * CUT_S / 60:.0f} min ({CUT_S} s per frame)"
    )
    if w == h == tile and n <= MAX_LOOP and abs(rate - fps) < 0.01:
        return video
    # shortcut: the pad is black and a loop longer than MAX_LOOP is cut, not looped smoothly (the whole loop is one sheet
    # texture and the cut-out takes CUT_S s per frame); upgrade to a video texture when objects longer than 10 s matter.
    os.makedirs(folder, exist_ok=True)
    out = os.path.join(folder, os.path.splitext(os.path.basename(video))[0] + ".mp4")  # matte.json keeps its name
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            video,
            "-frames:v",
            str(MAX_LOOP),
            "-vf",
            f"fps={fps:g},pad='max(iw,ih)':'max(iw,ih)':(ow-iw)/2:(oh-ih)/2,scale={tile}:{tile}",
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            out,
        ],
        check=True,
    )
    print(f"object video {w}x{h}, {rate:g} fps, {n} frames -> {tile}x{tile}, {fps:g} fps")
    return out


def set_camera_height(folder, h):
    """The video's given camera height replaces the estimate in camera.json: the user's correction of this stage."""
    path = f"{folder}/camera.json"
    est = json.load(open(path))
    est["camera"]["h"] = h
    est["scale_source"] = "given"
    est["warnings"] = [w for w in est["warnings"] if not w.startswith("camera height not measured")]
    json.dump(est, open(path, "w"), indent=2)


def frame_count(stage, inputs, out):
    """The frames a frame-by-frame stage worked through, else None."""
    if stage in ("light", "movers"):
        return json.load(open(f"{inputs['plate']}/plate.json"))["frames"]
    if stage in OBJECT:
        return json.load(open(f"{out if stage == 'matte' else inputs['matte']}/matte.json"))["loop"]
    return None


def run_stage(stage, entry, inputs, out, extra, record):
    """Runs prep/stage.py into out.tmp, then writes the record stage.json there and renames it to out, so a stage that
    fails leaves nothing in the store. extra: params that are not the config's (cache, setup, height)."""
    tmp = f"{out}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    cmd = [
        sys.executable,
        f"{HERE}/stage.py",
        stage,
        entry["method"],
        *[f"--in={k}={v}" for k, v in inputs.items()],
        "--out",
        tmp,
        "--params",
        json.dumps({**entry["params"], **extra}),
    ]
    start, t = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()
    child = subprocess.Popen(cmd, cwd=ROOT)
    _, status, usage = os.wait4(child.pid, 0)  # the child's own peak memory
    child.returncode = os.waitstatus_to_exitcode(status)
    seconds = time.time() - t
    if child.returncode:
        sys.exit(f"{stage} {entry['method']} failed (exit {child.returncode}); nothing was stored")
    if stage == "camera" and "camera_height" in record["settings"]:
        set_camera_height(tmp, record["settings"]["camera_height"])
    peak = usage.ru_maxrss / (2**20 if sys.platform == "darwin" else 2**10)  # bytes on macOS, KB on Linux
    # the models run on the GPU when there is one (prep/models.py); peak_mb is the CPU side's memory, the GPU's is
    # gpu_peak_mb and gpu_process_mb from prep/stage.py (none without a GPU)
    gpu = f"{tmp}.gpu.json"
    record.update(
        runtime=entry["runtime"],
        start=start,
        seconds=round(seconds, 2),
        peak_mb=round(peak),
        **(json.load(open(gpu)) if os.path.exists(gpu) else {}),
        device=device(),
        machine=machine(),
    )
    if os.path.exists(gpu):
        os.remove(gpu)
    frames = frame_count(stage, inputs, tmp)
    if frames:
        record.update(frames=frames, seconds_per_frame=round(seconds / frames, 3))
    json.dump(record, open(f"{tmp}/stage.json", "w"), indent=2)
    shutil.rmtree(out, ignore_errors=True)  # only with --force
    os.rename(tmp, out)
    print(f"{stage}: {seconds:.0f} s, peak {peak:.0f} MB")


def merge_json(path, change):
    data = json.load(open(path)) if os.path.exists(path) else []
    data = change(data)
    with open(path, "w") as fh:
        json.dump(data, fh, indent=1)


def make_run(config_name, config, video, path, ks, kind, setup=None):
    """data/runs/<config>/<video>/: links into the store, clip.json and run.json, listed for the page; the page name."""
    name, folder = f"{config_name}.{video}", f"{RUNS}/{config_name}/{video}"
    shutil.rmtree(folder, ignore_errors=True)  # only links and the two files below: made again from the store
    assemble.link([f"{STORE}/{s}/{k}" for s, k in ks.items()], folder)
    if kind == "background":
        assemble.background(folder, 1, name)
    else:
        assemble.obj(folder, input_record(path), name)
    records = [json.load(open(f"{STORE}/{s}/{k}/stage.json")) for s, k in ks.items()]
    cost = {
        "stages": records,
        "seconds": round(sum(r["seconds"] for r in records), 2),
        "peak_mb": max(r["peak_mb"] for r in records),
    }
    with open(f"{folder}/run.json", "w") as fh:
        json.dump({"config": config_name, "video": video, "resolved": config, "keys": ks, "cost": cost}, fh, indent=2)
    merge_json(
        f"{ROOT}/web/clips.local.json",
        lambda e: (
            [x for x in e if x["name"] != name] + [{"name": name, "path": os.path.relpath(folder, ROOT), "kind": kind}]
        ),
    )
    if kind == "background":  # the page reads the depth's scale and a saved set-up from web/clips/<name>.json
        depth = assemble.load(f"{folder}/depth/0000.json").get("inv_zc_max")
        page = {**({"depth": {"inv_zc_max": depth}} if depth else {}), **({"setup": setup} if setup else {})}
        if page:
            settings = f"{ROOT}/web/clips/{name}.json"
            old = json.load(open(settings)) if os.path.exists(settings) else {}
            with open(settings, "w") as fh:
                json.dump({**old, **page}, fh)
    return name


def run_tasks(tasks, dry=None):
    """Runs the tasks (the stages not in the store, in run order; run_stage's arguments): a local one as soon as none of
    its inputs is still to be made, the others in one job per runtime with every stage whose inputs are made or made in
    the same job (prep/cluster.py), so the queue is waited in once. dry: a folder; nothing runs, each stage is printed
    with where it would run and each job's files are written there. Returns the stages run."""
    todo, ran = list(tasks), []
    pending = {t["out"] for t in tasks}

    def finish(t):
        todo.remove(t)
        pending.discard(t["out"])
        ran.append(t["stage"])
        shutil.rmtree(f"{t['out']}.input", ignore_errors=True)

    while todo:
        for t in list(todo):
            if t["entry"]["runtime"] == "local" and not pending & set(t["inputs"].values()):
                print(
                    f"{t['stage']}: {'local' if dry else 'running'} {t['entry']['method']} -> {os.path.relpath(t['out'], ROOT)}"
                )
                if not dry:
                    os.makedirs(os.path.dirname(t["out"]), exist_ok=True)
                    run_stage(**t)
                finish(t)
        batch = []
        for t in todo:
            runtime = t["entry"]["runtime"]
            if (
                runtime != "local"
                and (not batch or runtime == batch[0]["entry"]["runtime"])
                and not (pending - {b["out"] for b in batch}) & set(t["inputs"].values())
            ):
                batch.append(t)
        for t in batch if dry else ():
            print(f"{t['stage']}: {t['entry']['runtime']} {t['entry']['method']} -> {os.path.relpath(t['out'], ROOT)}")
        if batch:
            runtime = batch[0]["entry"]["runtime"]
            if dry:
                cluster.dry(batch, runtime, DATA, dry)
            else:
                cluster.run(batch, runtime, DATA, f"{DATA}/out/{runtime}")
            for t in batch:
                finish(t)
    return ran


def prepare(config_name, background, obj=None, force=(), dry=None, runtime=None):
    config = load_config(config_name, runtime)
    if config["untested"]:
        print(f"note: config {config_name} is marked untested: its methods have never run (prep/README.md)")
    bg_video, obj_video = find_video(background), obj and find_video(obj)
    bg_set, obj_set = video_settings(background), video_settings(obj) if obj else {}
    fps = probe(bg_video)[2]
    settings = stage_settings(bg_set, obj_set, fps)
    ks = keys(config, {"background": content_hash(bg_video), "object": obj_video and content_hash(obj_video)}, settings)
    forced = set(force)
    if forced - set(ks):
        raise ValueError(
            f"--force {', '.join(sorted(forced - set(ks)))}: not a stage of this run; stages: {', '.join(ks)}"
        )
    start, tasks = time.time(), []
    for s, k in ks.items():
        entry, out = config["stages"][s], f"{STORE}/{s}/{k}"
        if any(i in forced for i in INPUTS[s]):
            forced.add(s)  # its input was made again
        if os.path.exists(out) and s not in forced:
            print(f"{s}: in store ({entry['method']}, {k})")
            continue
        inputs = {i: f"{STORE}/{i}/{ks[i]}" for i in INPUTS[s] if i != "video"}
        extra = {
            **({"cache": MODELS} if s in MODEL_STAGES else {}),
            **({"setup": settings.get(s, {}).get("setup", {})} if s in SETUP_STAGES else {}),
            **({"height": obj_set["object_height"]} if s == "matte" and "object_height" in obj_set else {}),
        }
        if s in ("plate", "movers"):
            inputs["video"] = bg_video
        if s == "matte":
            inputs["video"] = obj_video if dry else object_input(obj_video, fps, f"{out}.input")
        tasks.append(
            {
                "stage": s,
                "entry": entry,
                "inputs": inputs,
                "out": out,
                "extra": extra,
                "record": {
                    "stage": s,
                    "method": entry["method"],
                    "version": module(s, entry["method"]).VERSION,
                    "params": entry["params"],
                    "inputs": {i: (ks[i] if i != "video" else os.path.basename(inputs["video"])) for i in INPUTS[s]},
                    "settings": settings.get(s, {}),
                },
            }
        )
    if dry:
        os.makedirs(dry, exist_ok=True)
        run_tasks(tasks, dry)
        print(f"dry run: nothing ran; job files in {os.path.relpath(dry, ROOT)}")
        return
    ran = run_tasks(tasks)
    bg_name = make_run(
        config_name,
        config,
        background,
        bg_video,
        {s: k for s, k in ks.items() if s not in OBJECT},
        "background",
        bg_set.get("setup"),
    )
    obj_name = obj and make_run(
        config_name, config, obj, obj_video, {s: k for s, k in ks.items() if s in OBJECT}, "object"
    )
    print(f"done in {time.time() - start:.0f} s; ran {', '.join(ran) or 'nothing'}")
    query = f"bg={bg_name}" + (f"&obj={obj_name}&normals={config['stages']['normals']['method']}" if obj else "")
    print(
        f"start the server from {ROOT}:  python3 -m http.server 8000 --bind 127.0.0.1\n"
        f"then open http://127.0.0.1:8000/web/?{query}"
    )


def run_job(path):
    """On the cluster node: the tasks of a job file (prep/cluster.py), paths relative to the run's copy."""
    os.chdir(ROOT)
    for t in json.load(open(path)):
        os.makedirs(os.path.dirname(t["out"]), exist_ok=True)
        run_stage(**t)


def list_all():
    print("configs:")
    for name in configs():
        c = json.load(open(f"{CONFIGS}/{name}.json"))
        print(
            f"  {name:20} {c.get('kind', 'prepared'):9} {c.get('title', '')}"
            + (" (untested)" if c.get("untested") else "")
        )
    print("videos:")
    for name in sorted(
        {
            os.path.splitext(os.path.basename(p))[0]
            for d in VIDEO_DIRS
            for p in glob.glob(f"{d}/*")
            if not p.endswith(".json")
        }
    ):
        print(f"  {name}")
    print("runs (page name, seconds of compute):")
    for path in sorted(glob.glob(f"{RUNS}/*/*/run.json")):
        r = json.load(open(path))
        print(f"  {r['config']}.{r['video']:30} {r['cost']['seconds']:8.0f}")


def import_caches():
    """Copies the depth models' outputs kept in data/prepared/*/cache/ into data/store/models/ (the same names: model and
    plate hash), never changing data/prepared/."""
    os.makedirs(MODELS, exist_ok=True)
    copied = 0
    for path in sorted(glob.glob(f"{DATA}/prepared/*/cache/*.npz")):
        dst = f"{MODELS}/{os.path.basename(path)}"
        if not os.path.exists(dst):
            shutil.copyfile(path, f"{dst}.tmp")
            os.rename(f"{dst}.tmp", dst)
            copied += 1
    print(f"copied {copied} model outputs into {os.path.relpath(MODELS, ROOT)}")


def main():
    p = argparse.ArgumentParser(description="Prepares videos for the page with a named config (configs/<name>.json).")
    p.add_argument("--config")
    p.add_argument("--background", help="a video name (prep/run.py --list)")
    p.add_argument("--object", help="a video name")
    p.add_argument(
        "--force",
        action="append",
        default=[],
        metavar="STAGE",
        help="run this stage and what depends on it again; may be given more than once",
    )
    p.add_argument("--list", action="store_true", help="the configs, videos and runs")
    p.add_argument(
        "--import-caches", action="store_true", help="copy the model outputs of data/prepared/ into the store"
    )
    p.add_argument(
        "--dry-run",
        nargs="?",
        const=f"{DATA}/out/dry",
        metavar="FOLDER",
        help="print where each stage would run and write each cluster job's files to FOLDER (default "
        "data/out/dry); runs and contacts nothing",
    )
    p.add_argument(
        "--runtime", help="run every stage on this runtime instead of the config's (local: without the cluster)"
    )
    p.add_argument("--job", help=argparse.SUPPRESS)  # the cluster job script's call (prep/cluster.py)
    a = p.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # the stages' output and ours in order
    try:
        if a.list:
            return list_all()
        if a.import_caches:
            return import_caches()
        if a.job:
            return run_job(a.job)
        if not (a.config and a.background):
            p.error("give --config and --background, or --list, or --import-caches")
        prepare(a.config, a.background, a.object, a.force, a.dry_run and os.path.abspath(a.dry_run), a.runtime)
    except ValueError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
