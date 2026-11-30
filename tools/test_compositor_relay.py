"""Checks for attaching and relaying a compositor without an ICF job."""

import asyncio
import io

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

import compositor_session
import serve


TOKEN = 'sample-compositor-token-for-tests'


@pytest.fixture
def state(tmp_path, monkeypatch):
    directory = tmp_path / 'private-state'
    monkeypatch.setenv(compositor_session.STATE_ENV, str(directory))
    return directory


def test_attach_and_detach_are_private_and_scoped(state, monkeypatch, capsys):
    monkeypatch.setattr(compositor_session, 'health', lambda attachment: attachment.port == 9000)
    monkeypatch.setattr('sys.stdin', io.StringIO(TOKEN + '\n'))
    assert compositor_session.main(['attach', '--port', '9000']) == 0
    first = compositor_session.read()
    assert first.port == 9000 and first.token == TOKEN
    assert state.stat().st_mode & 0o777 == 0o700
    assert (state / 'compositor.json').stat().st_mode & 0o777 == 0o600
    assert TOKEN not in repr(first) and TOKEN not in capsys.readouterr().out
    with pytest.raises(ValueError, match='did not authenticate'):
        compositor_session.attach(compositor_session.Attachment(9001, TOKEN))
    assert compositor_session.read() == first

    second = compositor_session.Attachment(9000, TOKEN)
    compositor_session.attach(second)
    compositor_session.detach(expected=first)
    assert compositor_session.read() == second
    compositor_session.detach(expected=second)
    assert compositor_session.read() is None


def test_attachment_cannot_live_in_checkout_or_shared_data(tmp_path, monkeypatch):
    checkout = tmp_path / 'checkout'
    checkout.mkdir()
    data = tmp_path / 'mounted-data'
    data.mkdir()
    (checkout / 'data').symlink_to(data, target_is_directory=True)
    monkeypatch.setattr(compositor_session, 'ROOT', checkout)
    for directory in (checkout / 'state', data / 'state'):
        monkeypatch.setenv(compositor_session.STATE_ENV, str(directory))
        with pytest.raises(ValueError, match='outside the checkout'):
            compositor_session.state_file()


def test_static_server_limits_path_to_public_assets(tmp_path, monkeypatch):
    checkout = tmp_path / 'checkout'
    app_dir = checkout / 'app'
    app_dir.mkdir(parents=True)
    (app_dir / 'index.html').write_text('Compositing studio')
    (app_dir / '.private').write_text(TOKEN)
    (checkout / 'runtimes.local.json').write_text(TOKEN)
    shared_data = tmp_path / 'data'
    (shared_data / 'live').mkdir(parents=True)
    (shared_data / 'live' / 'token').write_text(TOKEN)
    (shared_data / 'store').mkdir()
    (shared_data / 'store' / 'frame.jpg').write_bytes(b'public frame')
    (shared_data / 'runs').mkdir()
    (shared_data / 'runs' / 'scene').symlink_to(shared_data / 'store', target_is_directory=True)
    (checkout / 'data').symlink_to(shared_data, target_is_directory=True)
    (app_dir / 'alias').symlink_to(shared_data / 'live' / 'token')
    (app_dir / 'directory').mkdir()
    (app_dir / 'directory' / 'index.html').symlink_to(checkout / 'runtimes.local.json')
    monkeypatch.setattr(serve, 'ROOT', checkout)

    async def run():
        async with TestClient(TestServer(serve.make_app())) as client:
            assert (await client.get('/app/')).status == 200
            assert await (await client.get('/data/runs/scene/frame.jpg')).read() == b'public frame'
            for path in ('/data/live/token', '/runtimes.local.json', '/app/.private', '/app/alias', '/app/directory/'):
                response = await client.get(path)
                assert response.status in (403, 404) and TOKEN not in await response.text()

    asyncio.run(run())


def test_relay_requires_local_origin_and_closes_when_detached(state):
    async def run():
        seen_controls = []
        worker_closed = asyncio.Event()
        chunks = [b'\x1a\x45\xdf\xa3' + bytes(serve.CAMERA_BYTES - 4), b'next WebM chunk']

        async def health(request):
            assert request.headers['Authorization'] == f'Bearer {TOKEN}'
            return web.json_response({'state': 'ready', 'protocol': 1})

        async def stream(request):
            assert request.headers['Authorization'] == f'Bearer {TOKEN}'
            assert 'Origin' not in request.headers
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            try:
                await ws.send_json({'type': 'ready', 'presets': [{'id': 'demo', 'label': 'Demo'}]})
                seen_controls.append(await ws.receive_json())
                await ws.send_json({'type': 'camera_ready', 'camera_id': 1})
                for _ in chunks:
                    seen_controls.append(await ws.receive_bytes())
                await ws.send_json({'type': 'hello', 'preset': 'demo', 'width': 1280, 'height': 720})
                seen_controls.append(await ws.receive_json())
                await ws.send_bytes(b'{"frame":3}\nframe-bytes')
                await ws.receive()
            finally:
                worker_closed.set()
            return ws

        worker_app = web.Application()
        worker_app.router.add_get('/health', health)
        worker_app.router.add_get('/stream', stream)
        async with TestServer(worker_app) as worker, TestClient(TestServer(serve.make_app())) as platform:
            route = '/api/compositor/stream'
            origin = str(platform.make_url('/')).rstrip('/')
            for headers in ({}, {'Origin': 'https://elsewhere.example'},
                            {'Host': 'evil.example', 'Origin': 'http://evil.example'}):
                with pytest.raises(aiohttp.WSServerHandshakeError) as rejected:
                    await platform.ws_connect(route, headers=headers)
                assert rejected.value.status == 403

            async with platform.ws_connect(route, headers={'Origin': origin}) as ws:
                msg = await ws.receive_json(timeout=3)
                assert msg['type'] == 'error' and 'Attach a compositor' in msg['message']

            record = compositor_session.Attachment(worker.port, TOKEN)
            await asyncio.to_thread(compositor_session.attach, record)
            async with platform.ws_connect(route, headers={'Origin': origin}) as ws:
                assert (await ws.receive_json(timeout=3))['type'] == 'ready'
                preset = {'type': 'open', 'preset': 'demo', 'camera_id': 1}
                await ws.send_json(preset)
                assert await ws.receive_json(timeout=3) == {'type': 'camera_ready', 'camera_id': 1}
                for chunk in chunks:
                    await ws.send_bytes(chunk)
                assert (await ws.receive_json(timeout=3))['type'] == 'hello'
                control = {'type': 'keys', 'keys': ['KeyW'], 'seq': 1}
                await ws.send_json(control)
                assert await ws.receive_bytes(timeout=3) == b'{"frame":3}\nframe-bytes'
                assert seen_controls == [preset, *chunks, control]
                compositor_session.detach(expected=record)
                assert (await ws.receive(timeout=3)).type == aiohttp.WSMsgType.CLOSE
                await asyncio.wait_for(worker_closed.wait(), timeout=3)

    asyncio.run(run())


@pytest.mark.parametrize('send,payload', [('send_str', 'x' * (serve.CONTROL_BYTES + 1)),
                                          ('send_bytes', bytes(serve.CAMERA_BYTES + 1))])
def test_relay_rejects_oversize_control_and_camera_messages(state, send, payload):
    async def run():
        received = []
        worker_closed = asyncio.Event()

        async def health(request):
            return web.json_response({'state': 'ready', 'protocol': 1})

        async def stream(request):
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            try:
                await ws.send_json({'type': 'ready'})
                async for msg in ws:
                    received.append(msg)
            finally:
                worker_closed.set()
            return ws

        worker_app = web.Application()
        worker_app.router.add_get('/health', health)
        worker_app.router.add_get('/stream', stream)
        async with TestServer(worker_app) as worker, TestClient(TestServer(serve.make_app())) as platform:
            await asyncio.to_thread(compositor_session.attach, compositor_session.Attachment(worker.port, TOKEN))
            origin = str(platform.make_url('/')).rstrip('/')
            async with platform.ws_connect('/api/compositor/stream', headers={'Origin': origin}) as ws:
                assert (await ws.receive_json(timeout=3))['type'] == 'ready'
                await getattr(ws, send)(payload)
                assert (await ws.receive(timeout=3)).type == aiohttp.WSMsgType.CLOSE
                assert ws.close_code == aiohttp.WSCloseCode.MESSAGE_TOO_BIG
            await asyncio.wait_for(worker_closed.wait(), timeout=3)
            assert not received

    asyncio.run(run())
