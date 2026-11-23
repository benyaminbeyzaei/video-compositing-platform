"""The website's server: the checkout's files as `python3 -m http.server` serves them, plus the live session's API.

    .venv/bin/python tools/serve.py [--port 8000]          then open http://127.0.0.1:8000/app/

  GET  /api/live/status   {"state": none | queued | running | connected | ended, "gpu", "minutes_left", "methods", ...}
  WS   /api/live/stream   relayed both ways to the GPU program's /stream (live/server.py), with the session's token
  POST /api/live/stop     ends the session (tools/live_session.py stop)
It listens on 127.0.0.1 only and never starts a session: that is tools/live_session.py start.
"""
import argparse, asyncio, importlib.util, sys
from pathlib import Path

import aiohttp
from aiohttp import web

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools'))
import live_session  # noqa: E402

spec = importlib.util.spec_from_file_location('live_server', ROOT / 'live' / 'server.py')
live_server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(live_server)
QUEUE_EVERY_S = 30  # how often a queued or starting session's job is looked up on the cluster (one ssh call)


async def files(request):
    path = (ROOT / request.match_info['path']).resolve()
    if not path.is_relative_to(ROOT) and not path.is_relative_to((ROOT / 'data').resolve()):
        raise web.HTTPForbidden()
    if path.is_dir():
        if not request.path.endswith('/'):
            raise web.HTTPMovedPermanently(request.path + '/')
        path = path / 'index.html'
    if not path.is_file():
        raise web.HTTPNotFound()
    return web.FileResponse(path, headers={'Cache-Control': 'no-cache'})


async def status(request):
    st = await asyncio.to_thread(live_session.status, None, QUEUE_EVERY_S)
    keep = ('state', 'mode', 'job', 'node', 'gpu', 'minutes', 'minutes_left', 'started', 'reason')
    return web.json_response({**{k: st[k] for k in keep if k in st}, 'methods': live_server.list_methods(),
                              'start': '.venv/bin/python tools/live_session.py start'})


def same_origin(request):
    """Browsers let any site open a WebSocket or POST to 127.0.0.1: only this site's own pages may use the session."""
    origin = request.headers.get('Origin')
    if origin is not None and origin != f'http://{request.host}':
        raise web.HTTPForbidden(text='another site may not use the live session')


async def stop(request):
    same_origin(request)
    await asyncio.to_thread(live_session.stop)
    return web.json_response(live_session.status())


async def stream(request):
    """Relays messages between the browser and the GPU program until either side closes."""
    same_origin(request)
    browser = web.WebSocketResponse()
    await browser.prepare(request)
    s = live_session.read()
    if not s or s.get('ended') or not live_session.health(s):
        await browser.send_json({'type': 'error', 'message': 'No GPU session is connected: start one with tools/live_session.py start'})
        await browser.close()
        return browser
    async with aiohttp.ClientSession() as http:
        async with http.ws_connect(f"ws://127.0.0.1:{s['local_port']}/stream", max_msg_size=0,
                                   headers={'Authorization': 'Bearer ' + live_session.TOKEN.read_text()}) as gpu:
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
    app.router.add_get('/api/live/status', status)
    app.router.add_get('/api/live/stream', stream)
    app.router.add_post('/api/live/stop', stop)
    app.router.add_get('/{path:.*}', files)
    return app


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--port', type=int, default=8000)
    args = p.parse_args()
    print(f'http://127.0.0.1:{args.port}/app/', flush=True)
    web.run_app(make_app(), host='127.0.0.1', port=args.port, access_log=None, print=None)
