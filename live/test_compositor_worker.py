"""Smoke tests for the worker protocol and exact tracked click projection."""

import asyncio
import io
import json
import socket
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from aiohttp import ClientSession, WSMsgType
from PIL import Image
import pytest

from compositor_runtime import Controls, KEY_TIMEOUT
from compositor_worker import check_camera_path, load_presets, remove_camera_socket

WORKER = Path(__file__).with_name('compositor_worker.py')


def test_track_click_uses_displayed_source_frame():
    controls = Controls(0)
    controls.loop = SimpleNamespace(camera_track=range(20), lock=threading.Lock(), commands=[])
    inputs = [json.dumps({'type': 'click', 'x': 0.25, 'y': 0.5, 'source_frame': 43, 'seq': 2})]
    # The pipe reader signals an EOF on exit. Poll while still connected in this unit test.
    controls.read_input(inputs)
    controls.quit.clear()
    assert controls.poll() == []
    assert controls.loop.commands == [('place', 320.0, 360.0, 3)]


def test_held_keys_expire_without_browser_renewal():
    controls = Controls(0)
    controls.requested = {'w'}
    controls.keys_at = time.perf_counter()
    assert controls.poll()[0][:2] == ('down', 'w')
    controls.keys_at -= KEY_TIMEOUT + 1
    assert controls.poll()[0][:2] == ('up', 'w')
    assert controls.poll() == []


def test_preset_paths_are_operator_relative(tmp_path):
    path = tmp_path / 'presets.json'
    preset = {'id': 'example', 'label': 'Example', 'background': 'assets/road.mp4',
              'object': 'take:example/cam1', 'camera_track': 'assets/road.json'}
    path.write_text(json.dumps({'default_preset': 'example', 'presets': [preset]}))
    presets, selected = load_presets(path)
    assert selected == 'example'
    assert presets[selected]['background'] == str(tmp_path / 'assets' / 'road.mp4')
    assert presets[selected]['camera_track'] == str(tmp_path / 'assets' / 'road.json')
    assert presets[selected]['object'] == 'take:example/cam1'
    assert presets[selected]['heads'] == ['camera', 'occlusion']
    preset['extra'] = 'invalid'
    path.write_text(json.dumps({'default_preset': 'example', 'presets': [preset]}))
    with pytest.raises(ValueError, match='documented options'):
        load_presets(path)


def test_camera_socket_removal_preserves_unrelated_files(tmp_path):
    private = tmp_path / 'camera'
    private.mkdir(mode=0o700)
    path = private / 'camera.sock'
    check_camera_path(path)
    path.write_text('keep')
    with pytest.raises(ValueError, match='occupied'):
        remove_camera_socket(path)
    assert path.read_text() == 'keep'
    path.unlink()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.bind(str(path))
        assert path.is_socket()
        remove_camera_socket(path)
        assert not path.exists()
    private.chmod(0o755)
    with pytest.raises(ValueError, match='private camera socket directory'):
        check_camera_path(path)


async def message(ws, kind):
    async with asyncio.timeout(4):
        while True:
            packet = await ws.receive()
            assert packet.type in (WSMsgType.TEXT, WSMsgType.BINARY), packet
            if packet.type == WSMsgType.TEXT and packet.json()['type'] == kind:
                return packet.json()


async def picture(ws, predicate=lambda header: True):
    async with asyncio.timeout(4):
        while True:
            packet = await ws.receive()
            assert packet.type in (WSMsgType.TEXT, WSMsgType.BINARY), packet
            if packet.type == WSMsgType.BINARY:
                line, body = packet.data.split(b'\n', 1)
                header = json.loads(line)
                if predicate(header):
                    image = Image.open(io.BytesIO(body))
                    assert image.size == (1280, 720)
                    return header, image


def dot(image, x, y):
    red, green, blue = image.getpixel((x, y))
    return red > 170 and green > 110 and blue < 145


def test_worker_websocket_controls_and_track(tmp_path):
    info_dir = tmp_path / 'worker'
    proc = subprocess.Popen(
        [sys.executable, str(WORKER), '--fake', '--info-dir', str(info_dir), '--limit', '60'],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    async def test():
        info = info_dir / 'info.json'
        async with asyncio.timeout(6):
            while not info.exists():
                assert proc.poll() is None
                await asyncio.sleep(0.025)
        token_path = info_dir / 'token'
        assert stat.S_IMODE(token_path.stat().st_mode) == 0o600
        addr = json.loads(info.read_text())
        base = f'http://127.0.0.1:{addr["port"]}'
        auth = {'Authorization': f'Bearer {token_path.read_text()}'}
        async with ClientSession() as client:
            async with client.get(base + '/health') as response:
                assert response.status == 401
            async with client.get(base + '/health', headers=auth) as response:
                assert (await response.json())['protocol'] == 1
            async with client.ws_connect(base + '/stream', headers=auth) as ws:
                ready = await message(ws, 'ready')
                assert ready['default_preset'] == 'test'
                async with client.get(base + '/stream', headers=auth) as response:
                    assert response.status == 409
                await ws.send_json({'type': 'open', 'preset': 'test'})
                assert (await message(ws, 'hello'))['width'] == 1280
                fixed, image = await picture(ws)
                assert dot(image, 640, 360)
                await ws.send_json({'type': 'keys', 'keys': ['KeyD'], 'seq': 1})
                after, image = await picture(ws, lambda frame: frame['input_seq'] == 1
                                             and frame['source_frame'] >= fixed['source_frame'] + 4)
                assert any(dot(image, x, 360) for x in range(660, 1200, 8))
                await ws.send_json({'type': 'keys', 'keys': [], 'seq': 2})
                await ws.send_json({'type': 'open', 'preset': 'test-moving'})
                assert (await message(ws, 'hello'))['preset'] == 'test-moving'
                moving, _ = await picture(ws)
                assert moving['frame'] > after['frame']
                await ws.send_json({'type': 'click', 'x': 0.25, 'y': 0.5, 'frame': fixed['frame'], 'seq': 3})
                assert 'no longer available' in (await message(ws, 'input_error'))['message']
                # Click a historical moving-camera frame after more images have been shown.
                latest, _ = await picture(ws, lambda frame: frame['source_frame'] >= moving['source_frame'] + 25)
                await ws.send_json({'type': 'click', 'x': 0.25, 'y': 0.5, 'frame': moving['frame'], 'seq': 4})
                placed, image = await picture(ws, lambda frame: frame['input_seq'] == 4
                                              and frame['source_frame'] > latest['source_frame'] + 2)
                assert dot(image, 320 + moving['source_frame'] - placed['source_frame'], 360)
                assert not dot(image, 320, 360)
            async with asyncio.timeout(6):
                while True:
                    async with client.get(base + '/health', headers=auth) as response:
                        if not (await response.json())['connected']:
                            break
                    await asyncio.sleep(0.025)
            async with client.ws_connect(base + '/stream', headers=auth) as ws:
                assert (await message(ws, 'ready'))['protocol'] == 1

    try:
        asyncio.run(test())
    finally:
        proc.terminate()
        output, _ = proc.communicate(timeout=12)
        assert proc.returncode == 0, output
    assert not (info_dir / 'token').exists()
    assert not (info_dir / 'info.json').exists()
