"""The website's back end: the checkout's files as `python3 -m http.server` serves them, plus the API the client is
built on. The client only shows what these calls answer.

    .venv/bin/python tools/serve.py [--port 8000]          then open http://127.0.0.1:8000/app/

  GET    /api/catalog        the catalogue (tools/build_catalog.py), only what is on this machine's disk
  GET    /api/environments   where a session can run: [{"id": cluster | local, "title", "ready", "detail", "fix"}]
  GET    /api/session        {"state": none | starting | queued | running | connected | ended, "mode", "gpu",
                             "minutes_left", "reason", "log" (while starting), "methods": [{"name", "kind", "title",
                             "choices", "state": ready | loading | missing | failed | offline, "detail"}]}
  POST   /api/session        {"env": cluster | local, "minutes": 1..120, "gpu": a GPU type of the cluster, optional}
                             starts a session (tools/live_session.py start)
  DELETE /api/session        ends it (tools/live_session.py stop)
  WS     /api/live/stream    relayed both ways to the live program's /stream (live/server.py), with the session's token
  GET /api/live/status and POST /api/live/stop are the older names of GET and DELETE /api/session.
It listens on 127.0.0.1 only; only this site's own pages may start, stop or use a session.
"""

import argparse, asyncio, importlib.util, json, os, subprocess, sys
from pathlib import Path

import aiohttp
from aiohttp import web

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import live_session  # noqa: E402

spec = importlib.util.spec_from_file_location("live_server", ROOT / "live" / "server.py")
live_server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(live_server)
QUEUE_EVERY_S = 30  # how often a queued or starting session's job is looked up on the cluster (one ssh call)


async def files(request):
    path = Path(os.path.normpath(ROOT / request.match_info["path"]))  # links inside the checkout (data/) are followed
    if not path.is_relative_to(ROOT):
        raise web.HTTPForbidden()
    if path.is_dir():
        if not request.path.endswith("/"):
            raise web.HTTPMovedPermanently(request.path + "/")
        path = path / "index.html"
    if not path.is_file():
        raise web.HTTPNotFound()
    return web.FileResponse(path, headers={"Cache-Control": "no-cache"})


# Live methods the website does not list (they stay in live/methods/ for measurements; a page address can still name one).
NOT_OFFERED = {"normals_inflate"}


async def status(request):
    st = await asyncio.to_thread(live_session.status, None, QUEUE_EVERY_S)
    keep = ("state", "mode", "tier", "gpu_type", "job", "node", "gpu", "minutes", "minutes_left", "started", "reason")
    out = {k: st[k] for k in keep if k in st}
    if st["state"] in ("none", "ended") and starter is not None:  # asked for here, and no record of it yet
        log = live_session.START_LOG.read_text().strip().splitlines()[-1:]
        if starter.poll() is None:
            out = {"state": "starting"}
        elif starter.returncode and st["state"] == "none":
            out = {"state": "ended", "reason": " ".join(log) or "the start failed"}
    h = await asyncio.to_thread(live_session.health, st) if st["state"] == "connected" else None
    if h and "methods" in h:  # the program itself says what is loaded where it runs
        out["methods"] = h["methods"]
    else:  # no session: what could run, as far as this machine's files say
        out["methods"] = [
            {**m, "state": "missing" if m["missing"] else "offline", "detail": "; ".join(m.pop("missing"))}
            for m in await asyncio.to_thread(live_session.local_methods)
        ]
    out["methods"] = [m for m in out["methods"] if m["name"] not in NOT_OFFERED]
    if out["state"] in ("starting", "queued", "running") and live_session.START_LOG.exists():
        out["log"] = live_session.START_LOG.read_text().strip().splitlines()[-3:]
    return web.json_response({**out, "start": ".venv/bin/python tools/live_session.py start"})


async def environments(request):
    return web.json_response(await asyncio.to_thread(live_session.environments, "fresh" in request.query))


starter = None  # the last tools/live_session.py start begun here


async def start(request):
    """Starts tools/live_session.py start in the background; GET /api/session then follows it."""
    same_origin(request)
    body = await request.json()
    env, minutes, gpu = body.get("env"), body.get("minutes", 30), body.get("gpu") or None
    if env not in ("cluster", "local") or type(minutes) is not int or not 1 <= minutes <= 120:
        raise web.HTTPBadRequest(text="env is cluster or local, minutes 1 to 120")
    if gpu is not None and (env != "cluster" or type(gpu) is not str or not live_session.GPU_TYPE.fullmatch(gpu)):
        raise web.HTTPBadRequest(text="gpu is a GPU type of the cluster (letters, digits, _ . -), for env cluster only")
    global starter
    st = await asyncio.to_thread(live_session.status)
    if st["state"] not in ("none", "ended") or (starter is not None and starter.poll() is None):
        raise web.HTTPConflict(text="a session is already there: stop it first")
    live_session.LIVE.mkdir(parents=True, exist_ok=True)
    live_session.SESSION.unlink(missing_ok=True)
    log = live_session.START_LOG.open("w")
    starter = subprocess.Popen(
        [
            sys.executable,
            "-u",
            str(ROOT / "tools" / "live_session.py"),
            "start",
            "--env",
            env,
            "--minutes",
            str(minutes),
            *(["--gpu", gpu] if gpu else []),
        ],
        cwd=ROOT,
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=log,
        start_new_session=True,
    )
    return web.json_response({"state": "starting"})


def catalog_json():
    """data/catalog/catalog.json with only the versions whose folder is on the disk, and only the items that have one."""
    sys.path.insert(0, str(ROOT / "tools"))
    from build_catalog import folder

    c = json.loads((ROOT / "data" / "catalog" / "catalog.json").read_text())
    for shelf in ("backgrounds", "objects"):
        for item in c[shelf]:
            item["versions"] = [v for v in item["versions"] if folder(v["name"]).is_dir()]
        c[shelf] = [item for item in c[shelf] if item["versions"]]
    return c


async def catalog(request):
    try:
        return web.json_response(await asyncio.to_thread(catalog_json))
    except FileNotFoundError:
        raise web.HTTPNotFound(text="no catalogue yet: run .venv/bin/python tools/build_catalog.py")


def same_origin(request):
    """Browsers let any site open a WebSocket or POST to 127.0.0.1: only this site's own pages may use the session."""
    origin = request.headers.get("Origin")
    if origin is not None and origin != f"http://{request.host}":
        raise web.HTTPForbidden(text="another site may not use the live session")


async def stop(request):
    same_origin(request)
    if starter is not None and starter.poll() is None and not live_session.read():  # not even a record yet
        starter.terminate()
    await asyncio.to_thread(live_session.stop)
    return web.json_response(live_session.status())


async def stream(request):
    """Relays messages between the browser and the GPU program until either side closes."""
    same_origin(request)
    browser = web.WebSocketResponse()
    await browser.prepare(request)
    s = live_session.read()
    if not s or s.get("ended") or not live_session.health(s):
        await browser.send_json(
            {
                "type": "error",
                "message": "No session is connected: start one on the Connections page (or tools/live_session.py start)",
            }
        )
        await browser.close()
        return browser
    async with aiohttp.ClientSession() as http:
        async with http.ws_connect(
            f"ws://127.0.0.1:{s['local_port']}/stream",
            max_msg_size=0,
            headers={"Authorization": "Bearer " + live_session.TOKEN.read_text()},
        ) as gpu:

            async def pipe(src, dst):
                async for msg in src:
                    if msg.type == aiohttp.WSMsgType.TEXT:
                        await dst.send_str(msg.data)
                    elif msg.type == aiohttp.WSMsgType.BINARY:
                        await dst.send_bytes(msg.data)
                await dst.close()

            tasks = [asyncio.create_task(pipe(browser, gpu)), asyncio.create_task(pipe(gpu, browser))]
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for t in tasks:
                t.cancel()
    return browser


def make_app():
    app = web.Application()
    app.router.add_get("/api/live/status", status)
    app.router.add_get("/api/live/stream", stream)
    app.router.add_post("/api/live/stop", stop)
    app.router.add_get("/api/session", status)
    app.router.add_post("/api/session", start)
    app.router.add_delete("/api/session", stop)
    app.router.add_get("/api/environments", environments)
    app.router.add_get("/api/catalog", catalog)
    app.router.add_get("/{path:.*}", files)
    return app


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()
    print(f"http://127.0.0.1:{args.port}/app/", flush=True)
    web.run_app(make_app(), host="127.0.0.1", port=args.port, access_log=None, print=None)
