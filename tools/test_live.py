"""Tests of the live path that need no cluster (live/README.md): the GPU program with both test methods, its options, panels,
state and background, the session command in local mode and its file, the status states with a made-up cluster session,
and the back end's files and API."""

import asyncio, io, json, os, subprocess, sys, time, types
from pathlib import Path

import aiohttp
import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "live")]
import live_session  # noqa: E402
import serve  # noqa: E402
import server  # noqa: E402


@pytest.fixture
def session_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(live_session, "LIVE", tmp_path)
    monkeypatch.setattr(live_session, "SESSION", tmp_path / "session.json")
    monkeypatch.setattr(live_session, "TOKEN", tmp_path / "token")
    monkeypatch.setattr(live_session, "START_LOG", tmp_path / "start.log")
    return tmp_path


def start_server(info_dir, idle):
    p = subprocess.Popen([sys.executable, "live/server.py", "--info-dir", str(info_dir), "--idle", str(idle)], cwd=ROOT)
    for _ in range(100):
        if (info_dir / "info.json").exists():
            return p, json.loads((info_dir / "info.json").read_text()), (info_dir / "token").read_text()
        time.sleep(0.1)
    p.kill()
    raise RuntimeError("the server did not start")


async def receive(ws, count):
    """[(header, picture)] for the next count pictures, and the text messages met on the way."""
    got, texts = [], []
    async for msg in ws:
        if msg.type == aiohttp.WSMsgType.TEXT:
            texts.append(json.loads(msg.data))
            if texts[-1]["type"] == "error":
                break
            continue
        head, _, jpg = msg.data.partition(b"\n")
        got.append((json.loads(head), Image.open(io.BytesIO(jpg))))
        if len(got) == count:
            break
    return got, texts


def test_server_streams_both_methods_and_exits_when_idle(tmp_path):
    p, info, token = start_server(tmp_path, idle=2)
    try:
        assert oct((tmp_path / "token").stat().st_mode & 0o777) == "0o600"
        base = f"http://127.0.0.1:{info['port']}"

        async def run():
            async with aiohttp.ClientSession() as http:
                async with http.get(base + "/health") as r:
                    assert r.status == 401
                async with http.get(base + "/health", headers={"Authorization": "Bearer wrong"}) as r:
                    assert r.status == 401
                auth = {"Authorization": "Bearer " + token}
                async with http.get(base + "/health", headers=auth) as r:
                    assert (await r.json())["gpu"]
                async with http.ws_connect(base + "/stream", headers=auth) as ws:
                    sizes, hellos = {}, {}
                    for method in ("given_mask", "test_frame"):
                        await ws.send_json({"type": "open", "method": method, "request": {}})
                        got, texts = await receive(ws, 4)
                        hello = next(t for t in texts if t["type"] == "hello")
                        frames = [h["frame"] for h, _ in got if h["frame"] >= 0][-3:]
                        assert frames == sorted(frames) and len(set(frames)) == 3, frames
                        sizes[method], hellos[method] = (hello["kind"], got[-1][1].size), hello
                    assert sizes == {"given_mask": ("object_layer", (1024, 512)), "test_frame": ("frame", (1280, 720))}
                    assert hellos["given_mask"]["object_height"] > 0 and "object_height" not in hellos["test_frame"]
                    await ws.send_json({"type": "open", "method": "../server", "request": {}})
                    _, texts = await receive(ws, 1000)
                    assert "no live method" in texts[-1]["message"]

        asyncio.run(run())
        assert p.wait(timeout=10) == 0  # no client for 2 s: it exits by itself
    finally:
        p.kill()


def live_client(background=None):
    """A TestClient on Live's /stream in this process, with the preload already done."""
    live = server.Live("token", 60, 60, background)
    live.preloaded = asyncio.get_running_loop().create_future()
    live.preloaded.set_result(None)
    app = web.Application()
    app.router.add_get("/stream", live.stream)
    return TestClient(TestServer(app))


async def open_method(ws, method, request):
    """The hello (or error) after an open, and the first picture."""
    await ws.send_json({"type": "open", "method": method, "request": request})
    got, texts = await receive(ws, 1)
    return next(t for t in texts if t["type"] in ("hello", "error"))


def test_options_are_checked_and_the_hello_names_the_panels(monkeypatch):
    if not (ROOT / "data/clips/meadow-v1/clip.json").exists():
        pytest.skip("no data/")
    monkeypatch.chdir(ROOT)

    async def run():
        async with live_client() as client:
            async with client.ws_connect("/stream", headers={"Authorization": "Bearer token"}) as ws:
                bad = await open_method(ws, "given_mask", {"nope": 1})
                assert (
                    bad["type"] == "error"
                    and "live method given_mask: unknown option 'nope' (known: clip)" in bad["message"]
                )
                bad = await open_method(ws, "test_frame", {"clip": "park-v1"})
                assert "unknown option 'clip' (known: none)" in bad["message"]
                bad = await open_method(ws, "given_mask", {"clip": "nowhere"})  # the option reaches open
                assert "data/clips/nowhere/object: no object frames" in bad["message"]
                hello = await open_method(ws, "given_mask", {"clip": "meadow-v1"})
                assert (
                    hello["object_height"]
                    == json.loads((ROOT / "data/clips/meadow-v1/clip.json").read_text())["object_height"]
                )
                assert hello["panels"] == ["colour", "alpha"] and hello["background"] is None
                hello = await open_method(ws, "test_frame", {})
                assert hello["kind"] == "frame" and "panels" not in hello

    asyncio.run(run())


def test_state_and_background_reach_a_method_that_asks_for_them(tmp_path, monkeypatch):
    (tmp_path / "background.json").write_text('{"name": "park-v1", "source": "data/clips/park-v1"}')
    opened, states = [], []

    def open_(request, background):
        opened.append((request, background))
        return {"panels": ["colour", "alpha", "extra"]}

    def step(t, keys, state):
        states.append(state)
        return np.zeros((8, 24, 3), np.uint8), {}

    fake = types.SimpleNamespace(KIND="object_layer", VERSION=1, FPS=30, OPTIONS=("a",), open=open_, step=step)
    monkeypatch.setattr(server, "load_method", lambda name: fake)
    sent = {
        "bg": "park-v1",
        "frame": 42,
        "x": 0.0,
        "z": 8.0,
        "foot_px": [640.0, 512.3],
        "px_per_m": 150.2,
        "object_height": 1.7,
        "camera": {"f": 2174.0, "theta_deg": 5.37, "h": 1.65, "cx": 640.0, "cy": 360.0},
    }

    async def run():
        async with live_client(tmp_path) as client:
            async with client.ws_connect("/stream", headers={"Authorization": "Bearer token"}) as ws:
                hello = await open_method(ws, "fake", {"a": 1})
                assert hello["panels"] == ["colour", "alpha", "extra"] and hello["background"] == "park-v1"
                await ws.send_json({"type": "state", **sent})
                for _ in range(30):
                    await receive(ws, 1)
                    if states[-1] is not None:
                        break

    asyncio.run(run())
    assert opened == [({"a": 1}, tmp_path)]
    assert states[0] is None and states[-1] == sent


def test_a_picture_must_match_its_panels():
    assert server.encode(np.zeros((4, 12, 3), np.uint8), "object_layer", ["colour", "alpha", "normals"])
    with pytest.raises(ValueError, match="not 2 square panels"):
        server.encode(np.zeros((4, 12, 3), np.uint8), "object_layer", ["colour", "alpha"])


def test_copy_background(tmp_path):
    if not (ROOT / "data/clips/park-v1/atlas.mp4").exists():
        pytest.skip("no data/")
    live_session.copy_background("park-v1", tmp_path / "bg")
    assert {"clip.json", "atlas.mp4", "background.json"} <= {p.name for p in (tmp_path / "bg").iterdir()}
    assert json.loads((tmp_path / "bg" / "background.json").read_text()) == {
        "name": "park-v1",
        "source": "data/clips/park-v1",
    }
    with pytest.raises(SystemExit, match="nowhere is not in web/clips.json or web/clips.local.json"):
        live_session.copy_background("nowhere", tmp_path / "other")


def test_given_mask_reports_the_object_height():
    m = server.load_method("given_mask")
    if not (ROOT / "data/clips/park-v1/clip.json").exists():
        pytest.skip("no data/")
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        info = m.open({"clip": "park-v1"})
    finally:
        os.chdir(cwd)
    assert info["object_height"] == json.loads((ROOT / "data/clips/park-v1/clip.json").read_text())["object_height"]
    picture, timings = m.step(0.5, [])
    assert picture.size == (512, 512) and picture.mode == "RGBA" and timings == {}


def test_local_session_start_status_refuse_stop(session_dir):
    assert live_session.status()["state"] == "none"
    live_session.start(5, local=True)
    try:
        st = live_session.status()
        assert st["state"] == "connected" and st["gpu"] and st["minutes_left"] == 5
        assert oct(live_session.TOKEN.stat().st_mode & 0o777) == "0o600"
        assert "token" not in live_session.SESSION.read_text()
        with pytest.raises(SystemExit, match="already connected"):
            live_session.start(5, local=True)
    finally:
        live_session.stop()
    st = live_session.status()
    assert st["state"] == "ended" and st["reason"] == "stopped" and not live_session.TOKEN.exists()


def test_a_start_waits_for_a_program_that_is_loading_but_not_for_one_that_is_gone(session_dir, monkeypatch):
    """The first answer may take a while (the program answers nothing while it loads its models); a session whose
    program, port forward or job has gone is told apart at once, with the reason."""
    assert live_session.ANSWER_S >= 120
    exited = subprocess.Popen([sys.executable, "-c", "pass"])
    time.sleep(0.5)  # exited, not collected: a signal would still reach it
    assert not live_session.alive(exited.pid) and live_session.alive(os.getpid()) and not live_session.alive(None)
    running = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        assert live_session.gone({"mode": "local", "pid": running.pid}) is None
        assert "server.log" in live_session.gone({"mode": "local", "pid": exited.pid})
        states = {"state": "RUNNING"}
        monkeypatch.setattr(live_session, "job_state", lambda job, max_age=0: states["state"])
        s = {"mode": "cluster", "job": "9", "tunnel_pid": running.pid}
        assert live_session.gone(s) is None
        states["state"] = None  # the cluster gave no answer: not a reason to give up
        assert live_session.gone(s) is None
        states["state"] = "PREEMPTED"
        assert "bumped" in live_session.gone(s)
        states["state"] = "RUNNING"
        assert "port forward" in live_session.gone({**s, "tunnel_pid": exited.pid})
    finally:
        running.kill()
        running.wait()


def test_cluster_states_with_a_made_up_session(session_dir, monkeypatch):
    queue = {"state": "PENDING"}
    monkeypatch.setattr(live_session, "job_state", lambda job, max_age=0: queue["state"])
    monkeypatch.setattr(live_session, "health", lambda s, timeout=2: None)
    live_session.write({"mode": "cluster", "job": "123", "minutes": 30, "submitted": time.time(), "state": "queued"})
    assert live_session.status()["state"] == "queued"
    queue["state"] = "RUNNING"
    assert live_session.status()["state"] == "running"
    s = live_session.read()
    s.update(started=time.time() - 600, local_port=1, state="connected")
    live_session.write(s)
    monkeypatch.setattr(live_session, "health", lambda s, timeout=2: {"gpu": "NVIDIA L40S", "left_s": 7000})
    st = live_session.status()
    assert (st["state"], st["gpu"], st["minutes_left"]) == ("connected", "NVIDIA L40S", 20)
    monkeypatch.setattr(live_session, "health", lambda s, timeout=2: None)
    queue["state"] = None  # the cluster gave no answer: not ended
    assert live_session.status()["state"] == "running"
    queue["state"] = "COMPLETED"  # the program exited when idle
    assert live_session.status()["state"] == "ended"
    assert live_session.read()["ended"] and "no browser" in live_session.read()["reason"]


@pytest.mark.parametrize("after, reason", [("PREEMPTED", "bumped"), ("PENDING", "requeued")])
def test_a_bumped_cluster_session_ends_and_says_why(session_dir, monkeypatch, after, reason):
    calls = []
    monkeypatch.setattr(live_session, "job_state", lambda job, max_age=0: after)
    monkeypatch.setattr(live_session, "health", lambda s, timeout=2: None)
    monkeypatch.setattr(live_session, "helper", lambda *a: calls.append(a) or "")
    live_session.write(
        {
            "mode": "cluster",
            "tier": "free",
            "job": "7",
            "minutes": 30,
            "submitted": time.time(),
            "started": time.time(),
            "local_port": 1,
            "state": "connected",
        }
    )
    st = live_session.status()
    assert st["state"] == "ended" and reason in st["reason"]
    assert calls == ([("run", "scancel 7")] if after == "PENDING" else [])


def test_a_failed_scancel_of_a_requeued_job_keeps_the_session(session_dir, monkeypatch):
    def fail(*a):
        raise RuntimeError("no answer")

    monkeypatch.setattr(live_session, "job_state", lambda job, max_age=0: "PENDING")
    monkeypatch.setattr(live_session, "health", lambda s, timeout=2: None)
    monkeypatch.setattr(live_session, "helper", fail)
    live_session.write({"mode": "cluster", "job": "7", "minutes": 30, "submitted": time.time(), "state": "connected"})
    assert live_session.status()["state"] == "running" and not live_session.read().get("ended")


@pytest.mark.parametrize(
    "settings, options",
    [
        ("", []),
        (', "live_tier": "free"', ["--partition=ICF-Free", "--account=research", "--qos=research"]),
        (', "sbatch": {"paid": ["--account=mine"]}', ["--account=mine"]),
    ],
)
def test_the_tier_from_runtimes_local_json_reaches_the_submit(session_dir, tmp_path, monkeypatch, settings, options):
    root = tmp_path / "root"
    for d in ("live", "prep/normals", "tools"):
        (root / d).mkdir(parents=True)
    for f in ("prep/models.py", "prep/contract.py", "tools/make_sheet.py"):  # what the copy for the job takes along
        (root / f).touch()
    (root / "runtimes.local.json").write_text('{"cluster": {"ssh_host": "mlp", "setup": "source env"%s}}' % settings)
    monkeypatch.setattr(live_session, "ROOT", root)
    calls = []

    def helper(*a):
        calls.append(a)
        if a[0] == "submit":
            raise SystemExit("submitted")

    monkeypatch.setattr(live_session, "helper", helper)
    with pytest.raises(SystemExit, match="submitted"):
        live_session.start_cluster(20)
    assert calls[-1] == ("submit", "live/session.sbatch", "--time=20", *options)
    assert (
        session_dir / "run" / "live" / "env.sh"
    ).read_text() == "source env\n"  # the job's environment, from the settings
    assert live_session.read()["starter_pid"] == os.getpid() and "job" not in live_session.read()


def test_a_gpu_type_reaches_the_submit_and_the_session(session_dir, tmp_path, monkeypatch):
    root = tmp_path / "root"
    for d in ("live", "prep/normals", "tools"):
        (root / d).mkdir(parents=True)
    for f in ("prep/models.py", "prep/contract.py", "tools/make_sheet.py"):
        (root / f).touch()
    own = '{"cluster": {"ssh_host": "mlp", "sbatch": {"paid": ["--account=mine", "--gres=gpu:nvidia_l40s:1"]}}}'
    (root / "runtimes.local.json").write_text(own)
    monkeypatch.setattr(live_session, "ROOT", root)
    calls = []

    def helper(*a):
        calls.append(a)
        if a[0] == "submit":
            raise SystemExit("submitted")

    monkeypatch.setattr(live_session, "helper", helper)
    with pytest.raises(SystemExit, match="submitted"):
        live_session.start_cluster(20)  # none asked for: the tier's own options, untouched
    assert calls[-1][3:] == ("--account=mine", "--gres=gpu:nvidia_l40s:1") and "gpu_type" not in live_session.read()
    with pytest.raises(SystemExit, match="submitted"):
        live_session.start_cluster(20, None, "a40")  # asked for: it replaces the tier's own GPU option
    assert calls[-1][3:] == ("--account=mine", "--gres=gpu:a40:1") and live_session.read()["gpu_type"] == "a40"
    for bad in ("a40; rm -rf ~", "$(id)", "-x", ""):
        assert not live_session.GPU_TYPE.fullmatch(bad), bad
    live_session.SESSION.unlink()  # the made-up start's record: start refuses while a session is there
    with pytest.raises(SystemExit, match="--gpu"):
        live_session.start(20, False, None, "a40; id")
    with pytest.raises(SystemExit, match="--gpu"):
        live_session.start(20, True, None, "a40")  # this machine has no GPU types to choose from


def test_gpu_types_come_from_the_settings_or_the_cluster(tmp_path, monkeypatch):
    listing = "gpu:nvidia_l40s:4(S:0-1),gpu:a40:2\n(null)\ngpu:nvidia_l40s:8\ngpu:2\n"
    assert live_session.gpu_types(listing) == ["a40", "nvidia_l40s"] and live_session.gpu_types("") == []
    monkeypatch.setattr(live_session, "ROOT", tmp_path)
    monkeypatch.setattr(live_session, "checked", {})
    asked = []

    def run(argv, **k):
        asked.append(argv[-1])
        return types.SimpleNamespace(returncode=0, stdout="login01\n" + listing, stderr="")

    monkeypatch.setattr(live_session.subprocess, "run", run)
    (tmp_path / "runtimes.local.json").write_text('{"cluster": {"ssh_host": "mlp", "live_tier": "free"}}')
    cluster = live_session.environments(fresh=True)[0]
    assert (
        cluster["ready"]
        and cluster["detail"] == "Logged in: login01"
        and cluster["gpu_types"] == ["a40", "nvidia_l40s"]
    )
    assert "sinfo -h -o %G -p ICF-Free" in asked[-1], asked  # the tier's partition only
    (tmp_path / "runtimes.local.json").write_text('{"cluster": {"ssh_host": "mlp", "gpu_types": ["h100", "x; id"]}}')
    assert live_session.environments()[0]["gpu_types"] == [
        "h100"
    ]  # the settings win; a name that is not one is dropped


def test_a_start_that_dies_before_submitting_ends_with_its_reason(session_dir):
    live_session.write({"mode": "cluster", "minutes": 30, "submitted": time.time(), "starter_pid": os.getpid()})
    assert live_session.status()["state"] == "starting"
    live_session.write(
        {"mode": "cluster", "minutes": 30, "submitted": time.time(), "starter_pid": 2**22 + 1}
    )  # no such process
    live_session.START_LOG.write_text("the start failed: sync on the cluster failed: Permission denied\n")
    st = live_session.status()
    assert st["state"] == "ended" and "Permission denied" in st["reason"]


def test_environments_say_what_is_ready_and_how_to_fix_it(tmp_path, monkeypatch):
    monkeypatch.setattr(live_session, "ROOT", tmp_path)
    monkeypatch.setattr(live_session, "checked", {})
    cluster, local = live_session.environments()
    assert (cluster["id"], cluster["ready"], local["id"], local["ready"]) == ("cluster", False, "local", True)
    assert "runtimes.local.json" in cluster["detail"] and cluster["fix"]
    (tmp_path / "runtimes.local.json").write_text('{"cluster": {"ssh_host": "mlp", "login": "kinit me"}}')
    monkeypatch.setattr(
        live_session.subprocess,
        "run",
        lambda *a, **k: types.SimpleNamespace(returncode=255, stdout="", stderr="Permission denied"),
    )
    cluster = live_session.environments()[0]
    assert not cluster["ready"] and "Permission denied" in cluster["detail"] and cluster["fix"] == "kinit me"


def test_methods_say_what_they_offer_and_what_is_missing(tmp_path, monkeypatch):
    listed = {m["name"]: m for m in server.list_methods()}
    assert (
        listed["test_frame"]["title"]
        and listed["test_frame"]["missing"] == []
        and listed["test_frame"]["choices"] == {}
    )
    v = listed["vjepa_compositor"]
    assert v["kind"] == "frame" and {"scene", "actor"} <= set(v["choices"]) and v["choices"]["scene"]["options"]
    import importlib.util

    spec = importlib.util.spec_from_file_location("vc", ROOT / "live/methods/vjepa_compositor.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    monkeypatch.setattr(m, "SOURCE", tmp_path)  # no weights there
    assert any("fresh_192x2_720p.pt" in f for f in m.check()) and any("vjepa2_1_vitb" in f for f in m.check())


def test_a_frame_method_gets_events_sends_its_own_jpeg_and_is_closed(tmp_path, monkeypatch):
    events, closed, pictures = [], [], [None, b"\xff\xd8 not really a jpeg", None]

    def step(t, keys):
        return (pictures.pop(0) if pictures else None), {"render_ms": 2, "meta": {"source_frame": 7}}

    fake = types.SimpleNamespace(
        KIND="frame",
        VERSION=1,
        FPS=30,
        check=lambda: [],
        open=lambda request: {"click": True},
        step=step,
        event=events.append,
        close=lambda: closed.append(True),
    )
    monkeypatch.setattr(server, "load_method", lambda name: fake)

    async def run():
        async with live_client() as client:
            async with client.ws_connect("/stream", headers={"Authorization": "Bearer token"}) as ws:
                await ws.send_json({"type": "open", "method": "fake", "request": {}})
                assert (await ws.receive_json())["click"] is True
                await ws.send_json({"type": "event", "kind": "click", "x": 0.25, "y": 0.5, "source_frame": 7})
                msg = await ws.receive()  # the one picture: the steps that returned None sent nothing
                head, _, body = msg.data.partition(b"\n")
                assert body == b"\xff\xd8 not really a jpeg"
                assert json.loads(head)["source_frame"] == 7 and json.loads(head)["timings"]["render_ms"] == 2
            for _ in range(50):  # the program closes the method once it sees the stream gone
                if closed:
                    break
                await asyncio.sleep(0.1)

    asyncio.run(run())
    assert events == [{"kind": "click", "x": 0.25, "y": 0.5, "source_frame": 7}] and closed == [True]


def test_a_method_with_something_missing_is_refused_with_what(tmp_path, monkeypatch):
    fake = types.SimpleNamespace(
        KIND="frame", VERSION=1, check=lambda: ["weights/x.pt"], open=lambda r: {}, step=lambda t, k: (None, {})
    )
    monkeypatch.setattr(server, "load_method", lambda name: fake)

    async def run():
        async with live_client() as client:
            async with client.ws_connect("/stream", headers={"Authorization": "Bearer token"}) as ws:
                await ws.send_json({"type": "open", "method": "fake", "request": {}})
                msg = await ws.receive_json()
                assert msg["type"] == "error" and "weights/x.pt" in msg["message"]

    asyncio.run(run())


def test_back_end_serves_files_and_status(session_dir, monkeypatch):
    async def run():
        async with TestClient(TestServer(serve.make_app())) as client:
            r = await client.get("/app/")
            assert r.status == 200 and '<header class="bar">' in await r.text()
            r = await client.get("/app", allow_redirects=False)
            assert r.status == 301 and r.headers["Location"] == "/app/"
            assert (await client.get("/web/main.js")).status == 200
            assert (await client.get("/nothing-here.txt")).status == 404
            assert (await client.get("/../../etc/passwd")).status in (403, 404)
            status = await (await client.get("/api/live/status")).json()
            assert status["state"] == "none" and {m["name"] for m in status["methods"]} >= {"given_mask", "test_frame"}
            assert (await client.post("/api/live/stop", headers={"Origin": "http://evil.example"})).status == 403
            session = await (await client.get("/api/session")).json()
            assert session["state"] == "none" and all(
                m["state"] in ("offline", "missing") and "title" in m for m in session["methods"]
            )
            assert {e["id"] for e in await (await client.get("/api/environments")).json()} == {"cluster", "local"}
            assert (
                await client.post("/api/session", json={"env": "local"}, headers={"Origin": "http://evil.example"})
            ).status == 403
            assert (await client.post("/api/session", json={"env": "moon"})).status == 400
            assert (await client.post("/api/session", json={"env": "local", "minutes": 500})).status == 400
            catalog = await client.get("/api/catalog")
            if catalog.status == 200:  # only what is on the disk
                for item in (await catalog.json())["backgrounds"]:
                    assert item["versions"]
            r = await client.get(
                "/api/live/stream",
                headers={
                    "Origin": "http://evil.example",
                    "Upgrade": "websocket",
                    "Connection": "Upgrade",
                    "Sec-WebSocket-Version": "13",
                    "Sec-WebSocket-Key": "dGhlIHNhbXBsZSBub25jZQ==",
                },
            )
            assert r.status == 403
            async with client.ws_connect("/api/live/stream") as ws:
                msg = await ws.receive_json()
                assert msg["type"] == "error" and "live_session.py start" in msg["message"]

    asyncio.run(run())
