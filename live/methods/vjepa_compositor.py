# Live method: Guolong's V-JEPA compositor (live/compositor/), whole frames made on the GPU.
# The renderer (live/compositor/source/, his code unchanged) runs in a child process, live/compositor/runtime.py: a
# frozen V-JEPA 2.1 model reads the background, small trained heads give camera, hiding and light, DINOv3-B gives depth,
# normals and materials of the rough composite, and the renderer places, relights and shadows the object. This file
# only starts that process for the chosen scene and actor, passes keys, clicks and size steps down and its frames up.
import importlib.util, json, os, shutil, struct, subprocess, sys, tempfile, threading, time
from pathlib import Path

VERSION = 1
KIND = "frame"
FPS = 30
TITLE = "V-JEPA compositor"
OPTIONS = ("scene", "actor")

HERE = Path(__file__).resolve().parents[1] / "compositor"
SOURCE = HERE / "source"
PRESETS = Path(os.environ.get("VC_COMPOSITOR_PRESETS", HERE / "presets.json"))
PYTHON = os.environ.get("VC_COMPOSITOR_PYTHON", sys.executable)  # the Python with torch, opencv and transformers
KEYS = ("KeyW", "KeyA", "KeyS", "KeyD", "ArrowUp", "ArrowLeft", "ArrowDown", "ArrowRight")  # what runtime.py knows
DEFAULTS = {
    "heads": ["camera", "occlusion"],
    "pipeline": "shared",
    "relight": False,
    "cast_shadow": True,
    "shadow_mode": "fast",
    "rescale": False,
    "speed": 1.5,
}
ENCODER = [
    "data/vjepa21_probe/src/vjepa2/app/vjepa_2_1/models/vision_transformer.py",
    "data/vjepa21_probe/ckpt/vjepa2_1_vitb_dist_vitG_384.pt",
]
HEADS = {  # the files each pipeline loads, under source/
    "shared": ["data/heads/camera/checkpoints/camera.pt", "data/heads/occlusion/checkpoints/expanded_occlusion.pt"],
    "joint": [
        "data/heads/camera/checkpoints/fresh_192x2_720p.pt",
        "data/heads/lighting/checkpoints/jepa_sun_hdr_720p.pt",
        "data/heads/occlusion/checkpoints/single_frame_visibility_calibration_720p.pt",
        "data/heads/shared/checkpoints/separate_compositor_720p_1x1_icf_e15.pt",
        "data/heads/shared/checkpoints/shared_geometry_bc_dinov3_b_feature_only_720p.pt",
        "data/heads/shared/runs/dinov3_20261127/assets/vitb/config.json",
        "data/heads/shared/runs/dinov3_20261127/assets/vitb/model.safetensors",
    ],
}

child = None  # {"proc", "latest": (header, jpeg) or None, "seq", "keys", "keys_at", "log"}
lock = threading.Lock()


def presets():
    """(scenes by id, actors by id, the default scene): presets.json with the renderer's defaults filled in and the
    media paths made absolute (they are relative to the file)."""
    doc = json.loads(PRESETS.read_text())
    place = lambda v: str((PRESETS.parent / v).resolve())
    actors = {a["id"]: {**a, **{k: place(a[k]) for k in ("object", "alpha") if k in a}} for a in doc["actors"]}
    scenes = {}
    for raw in doc["presets"]:
        p = {**DEFAULTS, **raw, "background": place(raw["background"])}
        if "camera_track" in p:
            p["camera_track"] = place(p["camera_track"])
        scenes[p["id"]] = p
    return scenes, actors, doc["default_preset"]


def check():
    """What is missing on this machine for the scenes in presets.json: files and Python packages. [] when it can run."""
    if not PRESETS.exists():
        return [f"{PRESETS} (the scenes)"]
    scenes, actors, _ = presets()
    files = {SOURCE / f for f in ENCODER}
    for p in scenes.values():
        files |= {SOURCE / f for f in HEADS[p["pipeline"]]} | {
            Path(p[k]) for k in ("background", "camera_track") if k in p
        }
    for a in actors.values():
        files |= {Path(a[k]) for k in ("object", "alpha") if k in a}
    root = Path(__file__).resolve().parents[2]
    missing = sorted(str(f.relative_to(root)) if f.is_relative_to(root) else str(f) for f in files if not f.exists())
    if PYTHON == sys.executable:
        missing += [
            f"the Python package {name}"
            for name, module in (
                ("torch", "torch"),
                ("opencv-python-headless", "cv2"),
                ("transformers", "transformers"),
            )
            if importlib.util.find_spec(module) is None
        ]
    missing += [f"the program {tool}" for tool in ("ffmpeg", "ffprobe") if not shutil.which(tool)]
    return missing


def choices():
    """What the page may pick: {"scene": {"label", "default", "options": [{"id", "label"}]}, "actor": {...}}."""
    scenes, actors, default = presets()
    return {
        "scene": {
            "label": "Scene",
            "default": default,
            "options": [{"id": k, "label": v["label"]} for k, v in scenes.items()],
        },
        "actor": {
            "label": "Foreground actor",
            "default": scenes[default]["actor"],
            "options": [{"id": k, "label": v["label"]} for k, v in actors.items()],
        },
    }


def read_frames(c, stream):
    """The child's packets: a 4-byte length, a JSON header line, a JPEG. Only the newest is kept."""
    try:
        while True:
            size = stream.read(4)
            if len(size) < 4:
                return
            header, _, jpeg = stream.read(struct.unpack("!I", size)[0]).partition(b"\n")
            c["latest"] = (json.loads(header), jpeg)
    finally:
        stream.close()


def send(message):
    """One input line to the renderer; its sequence number rises, so a later input always wins."""
    with lock:
        c = child
        if c is None or c["proc"].poll() is not None:
            return
        c["seq"] += 1
        try:
            c["proc"].stdin.write(json.dumps({**message, "epoch": 0, "seq": c["seq"]}).encode() + b"\n")
            c["proc"].stdin.flush()
        except BrokenPipeError:
            pass


def open(request):
    global child
    close()
    scenes, actors, default = presets()
    scene = scenes.get(request.get("scene", default))
    if scene is None:
        raise ValueError(f"unknown scene {request.get('scene')!r} (known: {', '.join(scenes)})")
    actor = actors.get(request.get("actor", scene["actor"]))
    if actor is None:
        raise ValueError(f"unknown actor {request.get('actor')!r} (known: {', '.join(actors)})")
    preset = {**scene, **{k: actor[k] for k in ("object", "alpha", "object_key") if k in actor}, "actor": actor["id"]}
    device = "cuda" if shutil.which("nvidia-smi") else "cpu"
    read_fd, write_fd = os.pipe()
    log = tempfile.NamedTemporaryFile("w+", prefix="vjepa-compositor-", suffix=".log", delete=False)
    proc = subprocess.Popen(
        [PYTHON, "-u", str(HERE / "runtime.py"), str(write_fd)],
        stdin=subprocess.PIPE,
        stdout=log,
        stderr=log,
        pass_fds=(write_fd,),
        start_new_session=True,
    )
    os.close(write_fd)
    proc.stdin.write(
        json.dumps(
            {"fake": False, "preset": preset, "device": device, "source_root": str(SOURCE), "camera_socket": None}
        ).encode()
        + b"\n"
    )
    proc.stdin.flush()
    child = {"proc": proc, "latest": None, "seq": 0, "keys": None, "keys_at": 0.0, "log": log.name}
    threading.Thread(target=read_frames, args=(child, os.fdopen(read_fd, "rb")), daemon=True).start()
    return {
        "scene": scene["id"],
        "actor": actor["id"],
        "device": device,
        "click": True,
        "resize": True,
        "loading": "loading V-JEPA, DINOv3 and the heads",
    }


def step(t, keys):
    c = child
    if c is None:
        return None, {}
    if c["proc"].poll() is not None and c["latest"] is None:
        tail = Path(c["log"]).read_text().strip().splitlines()[-3:]
        raise RuntimeError("the renderer stopped: " + " | ".join(tail))
    held = sorted(k for k in keys if k in KEYS)
    now = time.monotonic()
    if held != c["keys"] or (
        held and now - c["keys_at"] > 0.5
    ):  # the renderer drops keys it has not heard of for 1.5 s
        c["keys"], c["keys_at"] = held, now
        send({"type": "keys", "keys": held})
    latest, c["latest"] = c["latest"], None
    if latest is None:
        return None, {}
    header, jpeg = latest
    meta = {k: header[k] for k in ("source_frame", "relit", "shadowed", "placed")}
    return jpeg, {"render_ms": max(0, header["rendered"] - header["captured"]), "meta": meta}


def event(m):
    """A click on the picture ({"kind": "click", "x", "y" in 0..1, "source_frame"}) places the object there; a size step
    ({"kind": "resize", "step": 1 or -1}) makes it 5 % bigger or smaller."""
    if m.get("kind") == "click" and all(isinstance(m.get(k), (int, float)) and 0 <= m[k] <= 1 for k in ("x", "y")):
        send({"type": "click", "x": m["x"], "y": m["y"], "source_frame": int(m.get("source_frame") or 0)})
    elif m.get("kind") == "resize" and m.get("step") in (1, -1):
        send({"type": "resize", "step": m["step"]})


def close():
    global child
    with lock:
        c, child = child, None
    if c is None:
        return
    proc = c["proc"]
    try:
        proc.stdin.close()
    except OSError:
        pass
    try:
        proc.wait(3)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, 15)
        try:
            proc.wait(3)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, 9)
    Path(c["log"]).unlink(missing_ok=True)
