"""The live GPU program (live/README.md): runs one live method and streams its pictures over a WebSocket.

    python live/server.py --info-dir DIR [--host 0.0.0.0] [--port 0] [--idle 600] [--limit 1800] [--background DIR]

It makes a random token, writes it to DIR/token (readable only by the user) and its address to DIR/info.json, then
serves, with the token as "Authorization: Bearer <token>":
  GET /health   {"gpu", "idle_s", "left_s", "client", "methods": [{"name", "kind", "version", "title", "choices",
                "state": ready | loading | missing | failed, "detail"}]} (list_methods and the preload's outcome)
  GET /stream   WebSocket. Up: JSON text {"type": "open", "method": <name>, "request": {options, only keys in the
                method's OPTIONS}}, {"type": "keys", "keys": [codes], "t": <client ms>}, {"type": "state", "bg", "frame",
                "x", "z", "foot_px", "px_per_m", "object_height", "camera"} (the page's latest, live/README.md),
                {"type": "event", ...} (a click, a size step: given to the method's event(), if it has one),
                {"type": "ping", "t": ...}. Down: {"type": "hello", "kind", "version", "fps", "open_ms", "background"
                (its name or null), "panels" (object_layer), and what the method's open returned, such as
                "object_height"} or {"type": "error", "message"}, {"type": "loading", "message"} (an open waits for the
                models' preload) and {"type": "pong", "t"} as text, and one binary message per picture: a JSON header line
                {"frame", "sent", "key_t", "timings"}, a newline, then a JPEG (encode()).
It exits after --idle seconds without a client and after --limit seconds in all.
"""

import argparse, asyncio, hmac, importlib.util, inspect, io, json, os, platform, re, secrets, socket, subprocess, sys, time
from pathlib import Path

import numpy as np
from aiohttp import WSMsgType, web
from PIL import Image

METHODS = Path(__file__).parent / "methods"
# The methods import each other (given_mask) and the normals stage (prep/normals/, which expects prep/ first, as prep/stage.py
# has it). Once per process: list_methods runs every method file again on each status request.
sys.path[:0] = [p for p in (str(METHODS), str(Path(__file__).parents[1] / "prep")) if p not in sys.path]


def list_methods():
    """One entry per live/methods/<name>.py: {"name", "kind", "version", "title", "choices" (what the page may pick, from
    the method's choices(), else {}), "missing" (what the method's check() says is not there on this machine: files,
    packages; [] when it can run)}. Nothing heavy is imported for it."""
    out = []
    for p in sorted(METHODS.glob("[a-z]*.py")):
        m = load_method(p.stem)
        entry = {
            "name": p.stem,
            "kind": m.KIND,
            "version": m.VERSION,
            "title": getattr(m, "TITLE", p.stem.replace("_", " ")),
            "choices": {},
            "missing": [],
        }
        try:
            entry["missing"] = list(m.check()) if hasattr(m, "check") else []
            entry["choices"] = m.choices() if hasattr(m, "choices") else {}
        except Exception as e:  # a broken method is listed with its reason, the others still work
            entry["missing"] = [f"{type(e).__name__}: {e}"]
        out.append(entry)
    return out


def load_method(name):
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or not (METHODS / f"{name}.py").exists():
        raise ValueError(f"no live method {name!r} in live/methods/")
    spec = importlib.util.spec_from_file_location(f"live_method_{name}", METHODS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.KIND not in ("object_layer", "frame"):
        raise ValueError(f"live method {name}: KIND must be object_layer or frame, not {module.KIND!r}")
    return module


def encode(picture, kind, panels=None, quality=85):
    """One JPEG; a method's own JPEG (bytes) goes out as it is. object_layer: the RGBA tile as premultiplied colour on the left and alpha as grey on the right; or a
    method's own array, already packed (live/README.md: one square panel per name in panels), sent as it is."""
    if isinstance(picture, bytes):
        return picture
    if isinstance(picture, np.ndarray):
        picture = Image.fromarray(picture)
    elif kind == "object_layer":
        a = np.asarray(picture.convert("RGBA"), dtype=np.uint16)
        alpha = a[..., 3:]
        colour = (a[..., :3] * alpha // 255).astype(np.uint8)
        picture = Image.fromarray(np.concatenate([colour, np.repeat(alpha, 3, axis=2).astype(np.uint8)], axis=1))
    if panels and picture.width != len(panels) * picture.height:
        raise ValueError(f"the picture is {picture.width} x {picture.height}, not {len(panels)} square panels {panels}")
    out = io.BytesIO()
    picture.convert("RGB").save(out, "JPEG", quality=quality)
    return out.getvalue()


def gpu_name():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, timeout=10
        )
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip().splitlines()[0]
    except (OSError, subprocess.TimeoutExpired):
        pass
    if (
        sys.platform == "darwin" and platform.machine() == "arm64"
    ):  # the normals methods use it (methods/_normals_gpu.py)
        return f"Apple GPU ({socket.gethostname()})"
    return f"CPU ({socket.gethostname()})"


class Live:
    def __init__(self, token, idle, limit, background=None):
        self.token, self.idle, self.limit = token, idle, limit
        self.background = background  # the page's background copied for the methods (a folder), or None
        self.background_name = json.loads((background / "background.json").read_text())["name"] if background else None
        self.started = self.last_seen = time.monotonic()
        self.client = None  # the one connected WebSocket; a new one replaces it
        self.gpu = gpu_name()
        self.done = asyncio.Event()
        self.preloaded = None  # the task running every method's preload(), started with the server
        self.loaded = {}  # method -> {"state": loading | ready | failed, "detail"}: how its preload went, for /health
        self.method = None  # the method now streaming, closed when the stream ends or another opens

    @staticmethod
    def preload(where, loaded=None):
        """Each method's optional preload() (loading a model), once when the program starts, so a first open is quick.
        A method whose check() names something missing is not loaded. How each went is kept in `loaded`."""
        loaded = {} if loaded is None else loaded
        for p in sorted(METHODS.glob("[a-z]*.py")):
            try:
                t = time.perf_counter()
                method = load_method(p.stem)
                if hasattr(method, "preload") and not (hasattr(method, "check") and method.check()):
                    loaded[p.stem] = {"state": "loading", "detail": "loading its model"}
                    method.preload()
                    loaded[p.stem] = {"state": "ready", "detail": f"model loaded in {time.perf_counter() - t:.1f} s"}
                    print(f"preloaded {p.stem} {where} in {time.perf_counter() - t:.1f} s", flush=True)
            except Exception as e:  # its open will show the reason
                loaded[p.stem] = {"state": "failed", "detail": f"{type(e).__name__}: {e}"}
                print(f"preload of {p.stem} failed: {type(e).__name__}: {e}", flush=True)

    def methods(self):
        """list_methods with each method's state on this machine: missing (check() names what), loading, failed or ready."""
        out = []
        for m in list_methods():
            missing = m.pop("missing")
            state = (
                {"state": "missing", "detail": "; ".join(missing)}
                if missing
                else self.loaded.get(m["name"], {"state": "ready", "detail": ""})
            )
            out.append({**m, **state})
        return out

    async def preload_all(self):
        """First a separate process preloads, so the files come into the OS cache: torch's libraries are gigabytes on the
        cluster's network disk, and loading them here directly holds Python's lock for minutes (no answers meanwhile).
        Then the same here, from the cache, in seconds."""
        for f in sorted(METHODS.glob("[a-z]*.py")):  # /health says "loading" from the start, not "ready" until its turn
            m = load_method(f.stem)
            if hasattr(m, "preload") and not (hasattr(m, "check") and m.check()):
                self.loaded[f.stem] = {"state": "loading", "detail": "reading its files from the disk"}
        p = await asyncio.create_subprocess_exec(sys.executable, __file__, "--preload-only")
        await p.wait()
        await asyncio.to_thread(self.preload, "in the program", self.loaded)

    def allowed(self, request):
        given = request.headers.get("Authorization", "").removeprefix("Bearer ")
        return hmac.compare_digest(given.encode(), self.token.encode())

    async def health(self, request):
        if not self.allowed(request):
            raise web.HTTPUnauthorized()
        now = time.monotonic()
        return web.json_response(
            {
                "gpu": self.gpu,
                "idle_s": 0 if self.client else round(now - self.last_seen),
                "left_s": round(self.limit - (now - self.started)),
                "client": self.client is not None,
                "methods": await asyncio.to_thread(self.methods),
            }
        )

    def close_method(self):
        method, self.method = self.method, None
        if method is not None and hasattr(method, "close"):
            try:
                method.close()
            except Exception as e:
                print(f"close failed: {type(e).__name__}: {e}", flush=True)

    async def stream(self, request):
        if not self.allowed(request):
            raise web.HTTPUnauthorized()
        ws = web.WebSocketResponse(heartbeat=20)
        await ws.prepare(request)
        if self.client is not None:
            await self.client.close(message=b"replaced by a new client")
        self.client = ws
        held = {"keys": [], "key_t": None, "state": None}
        sender = None
        try:
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    continue
                m = json.loads(msg.data)
                if m["type"] == "open":
                    if sender:
                        sender.cancel()
                    await asyncio.to_thread(self.close_method)
                    try:
                        opened = time.perf_counter()
                        if not self.preloaded.done():  # the models are still loading (preload): say so, then wait
                            await ws.send_json({"type": "loading", "message": "loading the model on the GPU"})
                            await self.preloaded
                        method = load_method(m["method"])
                        if missing := (method.check() if hasattr(method, "check") else []):
                            raise ValueError(
                                f"live method {m['method']} cannot run here, missing: {'; '.join(missing)}"
                            )
                        request, known = m.get("request", {}), getattr(method, "OPTIONS", ())
                        if unknown := [k for k in request if k not in known]:
                            raise ValueError(
                                f"live method {m['method']}: unknown option '{unknown[0]}' (known: {', '.join(known) or 'none'})"
                            )
                        args = (
                            (request, self.background)
                            if len(inspect.signature(method.open).parameters) >= 2
                            else (request,)
                        )
                        self.method = method
                        info = await asyncio.to_thread(method.open, *args) or {}
                        if method.KIND == "object_layer":
                            info.setdefault("panels", ["colour", "alpha"])
                        info["open_ms"] = round((time.perf_counter() - opened) * 1000)
                    except Exception as e:  # the browser shows the reason
                        await ws.send_json({"type": "error", "message": f"{type(e).__name__}: {e}"})
                        continue
                    fps = getattr(method, "FPS", 30)
                    await ws.send_json(
                        {
                            **info,
                            "type": "hello",
                            "method": m["method"],
                            "kind": method.KIND,
                            "version": method.VERSION,
                            "fps": fps,
                            "background": self.background_name,
                        }
                    )
                    sender = asyncio.create_task(self.send(ws, method, fps, held, info.get("panels")))
                elif m["type"] == "keys":
                    held.update(keys=list(m["keys"]), key_t=m.get("t"))
                elif m["type"] == "state":
                    held["state"] = {k: v for k, v in m.items() if k != "type"}
                elif m["type"] == "event" and hasattr(self.method, "event"):
                    self.method.event({k: v for k, v in m.items() if k != "type"})
                elif m["type"] == "ping":
                    await ws.send_json({"type": "pong", "t": m.get("t")})
        finally:
            if sender:
                sender.cancel()
            if self.client is ws:
                # not awaited: when the browser goes away this handler is being cancelled, and an await would never run
                asyncio.get_running_loop().run_in_executor(None, self.close_method)
                self.client = None
                self.last_seen = time.monotonic()
        return ws

    async def send(self, ws, method, fps, held, panels):
        """Always the newest frame: the frame number follows the clock, so a slow send skips frames, never queues them."""
        t0, last = time.monotonic(), -1
        wants_state = len(inspect.signature(method.step).parameters) >= 3  # step(t, keys, state)
        while not ws.closed:
            n = int((time.monotonic() - t0) * fps)
            if n == last:
                await asyncio.sleep(max(0, (n + 1) / fps - (time.monotonic() - t0)))
                continue
            last = n
            keys, key_t = list(held["keys"]), held["key_t"]
            args = (n / fps, keys, held["state"]) if wants_state else (n / fps, keys)
            a = time.perf_counter()
            try:
                picture, timings = await asyncio.to_thread(method.step, *args)
                if picture is None:  # nothing new since the last step (a method with its own clock)
                    continue
                meta = timings.pop("meta", {})  # a method's own facts about the picture, such as its source frame
                b = time.perf_counter()
                data = await asyncio.to_thread(encode, picture, method.KIND, panels)
            except Exception as e:  # the browser shows the reason; the stream stops
                await ws.send_json({"type": "error", "message": f"{type(e).__name__}: {e}"})
                return
            c = time.perf_counter()
            header = {
                **meta,
                "frame": n,
                "sent": time.time() * 1000,
                "key_t": key_t,
                "timings": {**timings, "step_ms": round((b - a) * 1000, 2), "encode_ms": round((c - b) * 1000, 2)},
            }
            try:
                await ws.send_bytes(json.dumps(header).encode() + b"\n" + data)
            except ConnectionError:
                return

    async def watchdog(self):
        while True:
            await asyncio.sleep(1)
            now = time.monotonic()
            if now - self.started > self.limit:
                print("time limit reached", flush=True)
                break
            if self.client is None and now - self.last_seen > self.idle:
                print(f"no client for {self.idle} s", flush=True)
                break
        self.done.set()


async def main(args):
    info_dir = Path(args.info_dir).expanduser()
    info_dir.mkdir(parents=True, exist_ok=True)
    token = secrets.token_urlsafe(32)
    background = Path(args.background) if args.background and Path(args.background).is_dir() else None
    live = Live(token, args.idle, args.limit, background)
    app = web.Application()
    app.router.add_get("/health", live.health)
    app.router.add_get("/stream", live.stream)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    sock = socket.create_server((args.host, args.port))
    port = sock.getsockname()[1]
    await web.SockSite(runner, sock).start()
    (info_dir / "token").unlink(missing_ok=True)
    fd = os.open(info_dir / "token", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(token)
    info = {"host": socket.gethostname(), "port": port, "gpu": live.gpu, "pid": os.getpid()}
    (info_dir / "info.json.tmp").write_text(json.dumps(info))
    (info_dir / "info.json.tmp").rename(info_dir / "info.json")  # appears whole
    print(f"serving on {info['host']}:{port}, {live.gpu}", flush=True)
    live.preloaded = asyncio.create_task(live.preload_all())
    watchdog = asyncio.create_task(live.watchdog())
    await live.done.wait()
    watchdog.cancel()
    await runner.cleanup()


if __name__ == "__main__":
    if sys.argv[1:] == ["--list"]:  # what this Python could run, for the back end when no session is there
        print(json.dumps(list_methods()))
        sys.exit()
    if sys.argv[1:] == ["--preload-only"]:  # Live.preload_all's separate process
        Live.preload("in a separate process")
        sys.exit()
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--info-dir", required=True, help="where token and info.json go")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=0, help="0: any free port")
    p.add_argument("--idle", type=float, default=600, help="seconds without a client before it exits")
    p.add_argument("--limit", type=float, default=1800, help="seconds before it exits in any case")
    p.add_argument(
        "--background",
        help="the page's background for the methods (tools/live_session.py start --bg); a missing folder means none",
    )
    asyncio.run(main(p.parse_args()))
