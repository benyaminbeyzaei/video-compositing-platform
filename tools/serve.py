"""Serve the website's assets, the live session API and the private compositor relay.

    .venv/bin/python tools/serve.py [--port 8000]          then open http://127.0.0.1:8000/app/

  GET  /api/live/status   {"state": none | queued | running | connected | ended, "gpu", "minutes_left", "methods", ...}
  WS   /api/live/stream   relayed both ways to the GPU program's /stream (live/server.py), with the session's token
  POST /api/live/stop     ends the session (tools/live_session.py stop)
  WS   /api/compositor/stream   relays frames and controls to an attached compositor
It listens on 127.0.0.1 only and never starts a session: that is tools/live_session.py start.
"""
import argparse, asyncio, importlib.util, sys
from pathlib import Path

import aiohttp
from aiohttp import web

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools'))
import compositor_session  # noqa: E402
import live_session  # noqa: E402

spec = importlib.util.spec_from_file_location('live_server', ROOT / 'live' / 'server.py')
live_server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(live_server)
QUEUE_EVERY_S = 30  # how often a queued or starting session's job is looked up on the cluster (one ssh call)
ASSET_DIRS = ('app', 'web', 'data', 'configs', 'results')
CONTROL_BYTES = 8 * 1024
CAMERA_BYTES = 64 * 1024
FRAME_BYTES = 4 * 1024 * 1024


@web.middleware
async def loopback_host(request, handler):
    """Keep the private server on its local browser origins even if another name resolves to loopback."""
    port = request.transport.get_extra_info('sockname')[1]
    hosts = {f'{name}:{port}' for name in ('127.0.0.1', 'localhost')}
    if port == 80:
        hosts.update(('127.0.0.1', 'localhost'))
    if request.host not in hosts:
        raise web.HTTPForbidden()
    return await handler(request)


def asset_path(relative):
    """Allow website assets, including a shared data directory, and check the target of every symlink."""
    if not relative.parts or relative.parts[0] not in ASSET_DIRS:
        raise web.HTTPNotFound()
    if any(part.startswith('.') for part in relative.parts) or relative.parts[:2] == ('data', 'live'):
        raise web.HTTPForbidden()
    path = (ROOT / relative).resolve()
    data = (ROOT / 'data').resolve()
    if path.is_relative_to((data / 'live').resolve()):
        raise web.HTTPForbidden()
    roots = [ROOT / name for name in ASSET_DIRS if name != 'data'] + [data]
    if not any(path.is_relative_to(root) and not any(p.startswith('.') for p in path.relative_to(root).parts)
               for root in roots):
        raise web.HTTPForbidden()
    return path


async def files(request):
    relative = Path(request.match_info['path'])
    path = asset_path(relative)
    if path.is_dir():
        if not request.path.endswith('/'):
            raise web.HTTPMovedPermanently(request.path + '/')
        path = asset_path(relative / 'index.html')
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


async def watch_attachment(attached):
    """Close an active relay if the operator detaches or attaches a different worker."""
    while True:
        await asyncio.sleep(0.5)
        try:
            if await asyncio.to_thread(compositor_session.read) != attached:
                return
        except (OSError, ValueError):
            return


async def bridge_compositor(browser, worker, attached):
    async def controls():
        async for msg in browser:
            if msg.type == aiohttp.WSMsgType.TEXT:
                if len(msg.data.encode()) > CONTROL_BYTES:
                    await browser.close(code=aiohttp.WSCloseCode.MESSAGE_TOO_BIG, message=b'Compositor control exceeds 8 KiB')
                    return
                await worker.send_str(msg.data)
            elif msg.type == aiohttp.WSMsgType.BINARY:
                if len(msg.data) > CAMERA_BYTES:
                    await browser.close(code=aiohttp.WSCloseCode.MESSAGE_TOO_BIG, message=b'Camera chunk exceeds 64 KiB')
                    return
                await worker.send_bytes(msg.data)

    async def frames():
        async for msg in worker:
            if msg.type == aiohttp.WSMsgType.TEXT:
                await browser.send_str(msg.data)
            elif msg.type == aiohttp.WSMsgType.BINARY:
                await browser.send_bytes(msg.data)

    tasks = [asyncio.create_task(coro) for coro in (controls(), frames(), watch_attachment(attached))]
    try:
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def compositor_stream(request):
    if request.headers.get('Origin') != f'http://{request.host}':
        raise web.HTTPForbidden(text='the compositor is available to its local platform page')
    # aiohttp rejects a message once its size reaches max_msg_size.
    browser = web.WebSocketResponse(heartbeat=15, max_msg_size=CAMERA_BYTES + 1, compress=False)
    await browser.prepare(request)
    error = None
    try:
        attached = await asyncio.to_thread(compositor_session.read)
        if attached:
            trace = aiohttp.TraceConfig()

            async def reject_redirect(*_):
                raise aiohttp.ClientConnectionError('the attached worker redirected the connection')

            trace.on_request_redirect.append(reject_redirect)
            async with aiohttp.ClientSession(trace_configs=[trace]) as http:
                worker = await asyncio.wait_for(http.ws_connect(
                    f'ws://127.0.0.1:{attached.port}/stream', headers=attached.headers,
                    heartbeat=15, max_msg_size=FRAME_BYTES), timeout=10)
                async with worker:
                    await bridge_compositor(browser, worker, attached)
        else:
            error = 'Attach a compositor with tools/compositor_session.py before connecting.'
    except (OSError, ValueError, aiohttp.ClientError, asyncio.TimeoutError):
        error = 'Cannot reach the attached compositor. Check the job, tunnel and attachment.'
    finally:
        try:
            if error and not browser.closed:
                await browser.send_json({'type': 'error', 'message': error})
        finally:
            await browser.close()
    return browser


def make_app():
    app = web.Application(middlewares=[loopback_host])
    app.router.add_get('/api/live/status', status)
    app.router.add_get('/api/live/stream', stream)
    app.router.add_post('/api/live/stop', stop)
    app.router.add_get('/api/compositor/stream', compositor_stream)
    app.router.add_get('/{path:.*}', files)
    return app


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--port', type=int, default=8000)
    args = p.parse_args()
    print(f'http://127.0.0.1:{args.port}/app/', flush=True)
    web.run_app(make_app(), host='127.0.0.1', port=args.port, access_log=None, print=None)
