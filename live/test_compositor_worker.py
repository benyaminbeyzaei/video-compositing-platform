"""Smoke tests for the worker protocol and exact tracked click projection."""

import asyncio
import io
import json
import select
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, Mock, sentinel

from aiohttp import ClientSession, WSMsgType, web
from PIL import Image
import pytest

from compositor_runtime import Controls, HEIGHT, KEY_TIMEOUT, MAX_RESIZE_LEVEL, Output, WIDTH, camera_listener, compositor
from compositor_worker import CAMERA_CHUNK_LIMIT, PresetProcess, Session, Worker, check_camera_path, load_presets, remove_camera_socket

WORKER = Path(__file__).with_name('compositor_worker.py')


@pytest.mark.parametrize('frame_flags, expected', [
    ({}, (False, False)),
    ({'relit': True, 'shadowed': False}, (True, False)),
    ({'relit': True, 'shadowed': True}, (True, True)),
])
def test_frame_metadata_reports_renderer_effects(frame_flags, expected):
    stream = io.BytesIO()
    output = Output(stream, Controls())
    output.publish({'n_bg': 7, 'frame': Image.new('RGB', (WIDTH, HEIGHT)), **frame_flags})
    output.close()
    payload = stream.getvalue()
    assert int.from_bytes(payload[:4], 'big') == len(payload) - 4
    header, jpeg = payload[4:].split(b'\n', 1)
    metadata = json.loads(header)
    assert (metadata['relit'], metadata['shadowed']) == expected
    assert metadata['produced'] == 1
    assert not {'decoded', 'started', 'finished'} & metadata.keys()
    assert jpeg.startswith(b'\xff\xd8')


def test_frame_timing_uses_epoch_milliseconds_and_counts_coalesced_frames():
    stream = io.BytesIO()
    output = Output(stream, Controls())
    output.clock_offset = 1_700_000_000.0
    frame = Image.new('RGB', (WIDTH, HEIGHT))
    with output.condition:
        output.publish({'n_bg': 6, 'frame': frame})
        output.publish({
            'n_bg': 7, 'frame': frame, 't_input': 12.125, 't_arrive': 12.25,
            't_start': 12.5, 't_done': 13.0,
        })
    output.close()
    payload = stream.getvalue()
    assert int.from_bytes(payload[:4], 'big') == len(payload) - 4
    header = json.loads(payload[4:].split(b'\n', 1)[0])
    assert {name: header[name] for name in ('source_frame', 'produced', 'captured', 'decoded', 'started', 'finished')} == {
        'source_frame': 7, 'produced': 2, 'captured': 1_700_000_012_125, 'decoded': 1_700_000_012_250,
        'started': 1_700_000_012_500, 'finished': 1_700_000_013_000,
    }


def test_pong_includes_worker_clock_before_renderer_is_ready(monkeypatch):
    monkeypatch.setattr(time, 'time_ns', lambda: 1_700_000_000_123_456_789)
    ws = SimpleNamespace(send_json=AsyncMock())
    session = Session(ws, SimpleNamespace())
    asyncio.run(session.control({'type': 'ping', 't': 12.75}))
    ws.send_json.assert_awaited_once_with({'type': 'pong', 't': 12.75, 'worker_ms': 1_700_000_000_123})


def test_track_click_uses_displayed_source_frame():
    controls = Controls(0)
    controls.loop = SimpleNamespace(camera_track=range(20), lock=threading.Lock(), commands=[])
    inputs = [json.dumps({'type': 'click', 'x': 0.25, 'y': 0.5, 'source_frame': 43, 'seq': 2, 'epoch': 0})]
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


def test_switching_controllers_clears_keys_and_queued_placement():
    controls = Controls()
    controls.loop = SimpleNamespace(lock=threading.Lock(), commands=[('place', 20., 30., 1)])
    controls.held = {'a'}
    inputs = [
        {'type': 'keys', 'keys': ['KeyD'], 'seq': 1, 'epoch': 0},
        {'type': 'click', 'x': 0.2, 'y': 0.4, 'source_frame': 2, 'seq': 2, 'epoch': 0},
        {'type': 'reset', 'seq': 0, 'epoch': 1},
        {'type': 'keys', 'keys': ['KeyA'], 'seq': 3, 'epoch': 0},
    ]
    controls.read_input(map(json.dumps, inputs))
    controls.quit.clear()
    assert controls.poll()[0][:2] == ('up', 'a')
    assert controls.poll() == []
    assert controls.loop.commands == []
    assert controls.acknowledged() == (1, 0)


def test_resize_coalesces_uses_placement_commands_and_obeys_bounds():
    controls = Controls()
    controls.loop = SimpleNamespace(lock=threading.Lock(), commands=[])

    def send(step, start, stop):
        controls.read_input(json.dumps({'type': 'resize', 'step': step, 'seq': seq, 'epoch': 0})
                            for seq in range(start, stop))
        controls.quit.clear()
        controls.poll()
        controls.poll()
        assert controls.loop.commands == [('resize', 0)]
        return controls.loop.commands.pop()[1]

    applied = []
    assert controls.apply_resize(send(1, 1, 51), applied.append) == MAX_RESIZE_LEVEL
    assert applied == ['plus'] * MAX_RESIZE_LEVEL
    applied.clear()
    assert controls.apply_resize(send(1, 51, 55), applied.append) == MAX_RESIZE_LEVEL
    assert applied == []
    assert controls.apply_resize(send(-1, 55, 110), applied.append) == -MAX_RESIZE_LEVEL
    assert applied == ['minus'] * (2 * MAX_RESIZE_LEVEL)


def test_resize_ignores_old_sequence_and_controller():
    controls = Controls()
    controls.loop = SimpleNamespace(lock=threading.Lock(), commands=[('resize', 0)])
    messages = [
        {'type': 'resize', 'step': 1, 'seq': 2, 'epoch': 0},
        {'type': 'reset', 'seq': 0, 'epoch': 1},
        {'type': 'resize', 'step': 1, 'seq': 3, 'epoch': 0},
        {'type': 'resize', 'step': 1, 'seq': 1, 'epoch': 1},
        {'type': 'resize', 'step': 1, 'seq': 1, 'epoch': 1},
    ]
    controls.read_input(map(json.dumps, messages))
    controls.quit.clear()
    assert controls.loop.commands == []
    applied = []
    assert controls.apply_resize(0, applied.append) == 0
    assert applied == []
    controls.poll()
    assert controls.loop.commands == [('resize', 1)]
    assert controls.apply_resize(1, applied.append) == 1
    assert applied == ['plus']


def test_live_preset_requires_controller_and_release_stops_capture():
    async def test():
        args = SimpleNamespace(source_root=None, camera_socket=None, fake=True, device='cpu',
                               start_timeout=5, limit=30)
        preset = {'id': 'stream', 'label': 'Test network source', 'background': 'udp://127.0.0.1:5300'}
        worker = Worker(args, {'stream': preset}, 'stream', 'test')
        try:
            await worker.autostart()
            assert worker.renderer is None
            renderer = await worker.select(worker.resolve('stream'))
            async with asyncio.timeout(4):
                await renderer.first_frame.wait()
            proc = renderer.proc
            assert proc.returncode is None
            await worker.release_controller()
            assert proc.returncode == 0
            assert worker.renderer is None
            assert not worker.done.is_set()
        finally:
            await worker.stop_renderer()

    asyncio.run(test())


def test_preset_paths_are_operator_relative(tmp_path):
    path = tmp_path / 'presets.json'
    preset = {'id': 'example', 'label': 'Example', 'background': 'assets/road.mp4',
              'object': 'take:example/cam1', 'camera_track': 'assets/road.json'}
    path.write_text(json.dumps({'default_preset': 'example', 'presets': [preset]}))
    presets, selected, actors = load_presets(path)
    assert selected == 'example'
    assert actors is None
    assert presets[selected]['background'] == str(tmp_path / 'assets' / 'road.mp4')
    assert presets[selected]['camera_track'] == str(tmp_path / 'assets' / 'road.json')
    assert presets[selected]['object'] == 'take:example/cam1'
    assert presets[selected]['heads'] == ['camera', 'occlusion']
    assert presets[selected]['relight'] is False
    assert presets[selected]['pipeline'] == 'shared'
    preset['extra'] = 'invalid'
    path.write_text(json.dumps({'default_preset': 'example', 'presets': [preset]}))
    with pytest.raises(ValueError, match='documented options'):
        load_presets(path)


@pytest.mark.parametrize('pipeline', ['unknown', None, ['joint']])
def test_preset_rejects_invalid_pipeline(tmp_path, pipeline):
    path = tmp_path / 'presets.json'
    preset = {'id': 'road', 'label': 'Road', 'background': 'road.mp4', 'object': 'take:walker/cam1',
              'pipeline': pipeline}
    path.write_text(json.dumps({'default_preset': 'road', 'presets': [preset]}))
    with pytest.raises(ValueError, match='pipeline'):
        load_presets(path)


@pytest.mark.parametrize('incompatible', [
    {'relight': False}, {'heads': ['camera']}, {'heads': ['camera', 'occlusion', 'camera']},
])
def test_joint_preset_requires_relight_and_standard_heads(tmp_path, incompatible):
    path = tmp_path / 'presets.json'
    preset = {'id': 'road', 'label': 'Road', 'background': 'road.mp4', 'object': 'take:walker/cam1',
              'pipeline': 'joint', 'relight': True, **incompatible}
    path.write_text(json.dumps({'default_preset': 'road', 'presets': [preset]}))
    with pytest.raises(ValueError, match='joint'):
        load_presets(path)


@pytest.mark.parametrize('pipeline_name', [None, 'shared', 'joint'])
def test_preset_runtime_selects_pipeline_and_preserves_camera_track(tmp_path, monkeypatch, pipeline_name):
    path = tmp_path / 'presets.json'
    preset = {'id': 'road', 'label': 'Road', 'background': 'road.mp4', 'camera_track': 'track.json',
              'object': 'take:walker/cam1', 'relight': True, 'cast_shadow': False}
    if pipeline_name is not None:
        preset['pipeline'] = pipeline_name
    if pipeline_name == 'joint':
        preset['heads'] = ['occlusion', 'camera']
    path.write_text(json.dumps({'default_preset': 'road', 'presets': [preset]}))
    presets, selected, _ = load_presets(path)
    resolved = presets[selected]
    assert resolved['pipeline'] == (pipeline_name or 'shared')
    if pipeline_name is None:
        del resolved['pipeline']

    root = tmp_path / 'engine'
    monkeypatch.syspath_prepend(str(root))
    package = ModuleType('compositor')
    package.__path__ = [str(root / 'compositor')]
    monkeypatch.setitem(sys.modules, 'compositor', package)

    def install_module(name):
        module = ModuleType(f'compositor.{name}')
        module.__file__ = str(root / 'compositor' / f'{name}.py')
        monkeypatch.setitem(sys.modules, module.__name__, module)
        setattr(package, name, module)
        return module

    class Track(list):
        width, height = 1920, 1080

    track = Track([sentinel.pose])
    track.resized = Mock(return_value=sentinel.resized_track)
    stream = install_module('stream')
    stream.HEAD_ROOT = root / 'weights'
    stream.G = SimpleNamespace(CameraTrack=SimpleNamespace(load=Mock(return_value=track)))
    stream.open_sources = Mock(return_value=(SimpleNamespace(live=False, crop=None, url='road.mp4'),
                                             sentinel.object, sentinel.clean))
    stream.probe = Mock(return_value={'width': 1920, 'height': 1080, 'nb_frames': '1'})
    loop_options = Mock()

    class Loop:
        def __init__(self, bg, obj, controls, *, camera_track, pipeline, on_output, relight, cast_shadow,
                     shadow_mode, **kwargs):
            loop_options(camera_track=camera_track, pipeline=pipeline, relight=relight, cast_shadow=cast_shadow)

        run = Mock()

    stream.Loop = Loop
    shared_heads = install_module('shared_heads')
    shared_heads.Pipeline = Mock(return_value=sentinel.shared_pipeline)
    if pipeline_name == 'joint':
        joint_demo = install_module('joint_demo')
        joint_demo.build_pipeline = Mock(return_value=sentinel.joint_pipeline)
    else:
        monkeypatch.delitem(sys.modules, 'compositor.joint_demo', raising=False)

    controls = Controls()
    compositor(root, resolved, 'cpu', controls, SimpleNamespace(publish=Mock()))

    if pipeline_name == 'joint':
        joint_demo.build_pipeline.assert_called_once_with(stream.HEAD_ROOT, device='cpu')
        shared_heads.Pipeline.assert_not_called()
    else:
        shared_heads.Pipeline.assert_called_once_with(stream.HEAD_ROOT, device='cpu', enabled=['camera', 'occlusion'])
    stream.G.CameraTrack.load.assert_called_once_with(str(tmp_path / 'track.json'))
    track.resized.assert_called_once_with(WIDTH, HEIGHT, None)
    loop_options.assert_called_once_with(camera_track=sentinel.resized_track,
                                         pipeline=getattr(sentinel, f'{pipeline_name or "shared"}_pipeline'),
                                         relight=True, cast_shadow=False)
    assert isinstance(controls.loop, Loop)
    controls.loop.run.assert_called_once()


def test_modern_preset_paths_and_live_capture_belong_to_scene_or_actor(tmp_path):
    path = tmp_path / 'presets.json'
    actors = [
        {'id': 'masked', 'label': 'Masked walker', 'object': 'assets/walker.mp4', 'alpha': 'assets/alpha.mkv'},
        {'id': 'live', 'label': 'Live actor', 'object': 'udp://127.0.0.1:1234', 'object_key': [0, 255, 0]},
    ]
    scenes = [
        {'id': 'road', 'label': 'Road', 'background': 'assets/road.mp4', 'camera_track': 'assets/camera.json',
         'actor': 'masked', 'size': 0.75},
    ]
    document = {'default_preset': 'road', 'presets': scenes, 'actors': actors}
    path.write_text(json.dumps(document))
    presets, selected, actors = load_presets(path)
    assert 'object' not in presets[selected]
    args = SimpleNamespace(source_root=None, camera_socket=None, fake=True, device='cpu',
                           start_timeout=5, limit=30)
    worker = Worker(args, presets, selected, 'test', actors)
    catalog = worker.catalog()
    assert catalog['presets'] == [
        {'id': 'road', 'label': 'Road', 'requires_selection': False, 'default_actor': 'masked'}]
    assert catalog['actors'] == [
        {'id': 'masked', 'label': 'Masked walker', 'requires_selection': False},
        {'id': 'live', 'label': 'Live actor', 'requires_selection': True},
    ]
    safe, live = worker.resolve('road'), worker.resolve('road', 'live')
    assert safe['alpha'] == str(tmp_path / 'assets' / 'alpha.mkv')
    assert safe['object'] == str(tmp_path / 'assets' / 'walker.mp4')
    assert live['object'] == 'udp://127.0.0.1:1234'
    assert live['object_key'] == [0, 255, 0]
    assert 'alpha' not in live
    assert live['background'] == safe['background'] == str(tmp_path / 'assets' / 'road.mp4')
    assert live['camera_track'] == safe['camera_track'] == str(tmp_path / 'assets' / 'camera.json')
    assert live['size'] == safe['size'] == 0.75

    async def check_release():
        try:
            renderer = await worker.select(live)
            async with asyncio.timeout(4):
                await renderer.first_frame.wait()
            proc = renderer.proc
            assert proc.returncode is None
            await worker.release_controller()
            assert worker.active_preset == 'road'
            assert worker.active_actor == 'masked'
            assert worker.renderer is not renderer
            assert proc.returncode == 0
        finally:
            await worker.stop_renderer()

    asyncio.run(check_release())

    scenes[0]['actor'] = 'missing'
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match='actor must name a configured actor'):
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


def test_browser_camera_connect_error_reports_pending_id(tmp_path):
    async def run():
        ws = SimpleNamespace(send_json=AsyncMock())
        session = Session(ws, SimpleNamespace(start_timeout=0.01))
        session.camera_id = 17
        renderer = SimpleNamespace(camera=tmp_path / 'missing.sock', finished=False)
        await session.connect_camera(17, renderer)
        assert session.camera_writer is None and session.camera_id is None
        ws.send_json.assert_awaited_once_with({
            'type': 'camera_error', 'camera_id': 17, 'message': 'The browser camera could not connect to the renderer.',
        })

    asyncio.run(run())


def test_browser_camera_decoder_retains_initial_webm_keyframe():
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg or b' libvpx ' not in subprocess.check_output([ffmpeg, '-hide_banner', '-encoders']):
        pytest.skip('FFmpeg with the libvpx encoder is needed for the synthetic clip')
    encoded = subprocess.check_output([
        ffmpeg, '-nostdin', '-hide_banner', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=size=64x64:rate=30',
        '-frames:v', '7', '-c:v', 'libvpx', '-g', '120', '-deadline', 'realtime', '-f', 'webm', 'pipe:1',
    ], timeout=5)
    with tempfile.TemporaryDirectory(prefix='vc-webm.') as directory:
        path = Path(directory) / 'camera.sock'
        url = f'unix://{path}'

        def command(paced=True):
            return [ffmpeg, '-nostdin', '-hide_banner', '-v', 'error', '-fflags', 'nobuffer', '-flags', 'low_delay',
                    '-probesize', '32768', '-analyzeduration', '0', '-use_wallclock_as_timestamps', '1', '-i', url,
                    '-copyts', '-vsync', '0', '-frames:v', '1', '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-']

        source = SimpleNamespace(url=url, command=command)
        camera_listener(source)
        assert '-listen' in source.command() and 'nobuffer' in source.command() and 'vp8' not in source.command()
        source = SimpleNamespace(url=url, command=command)
        camera_listener(source, browser_camera=True)
        receiver = subprocess.Popen(source.command(), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            deadline = time.monotonic() + 3
            while not path.is_socket() and receiver.poll() is None and time.monotonic() < deadline:
                time.sleep(0.025)
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as feed:
                feed.settimeout(3)
                feed.connect(str(path))
                feed.sendall(encoded)
                # A browser continues recording. Its first frame must arrive
                # while the upload socket remains open and has sent one keyframe.
                readable, _, _ = select.select([receiver.stdout], [], [], 3)
                assert readable and len(receiver.stdout.read(64 * 64 * 3)) == 64 * 64 * 3
        finally:
            if receiver.poll() is None:
                receiver.terminate()
            receiver.communicate(timeout=5)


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


def test_browser_camera_forwarding_and_same_scene_reopens(monkeypatch):
    async def run(path):
        profiles = asyncio.Queue()
        connections = asyncio.Queue()
        accepted = []
        original_launch, original_cleanup = PresetProcess.launch, PresetProcess.cleanup

        async def launch(process, config):
            if process.camera is None:
                return await original_launch(process, config)
            process.peers = []

            def connected(reader, writer):
                accepted.append(writer)
                process.peers.append(writer)
                connections.put_nowait(reader)

            process.listener = await asyncio.start_unix_server(connected, path)
            profiles.put_nowait(config['browser_camera'])

        async def cleanup(process):
            await asyncio.gather(process.start_task, return_exceptions=True)
            if hasattr(process, 'listener'):
                process.listener.close()
                for writer in process.peers:
                    writer.close()
                await process.listener.wait_closed()
            await original_cleanup(process)

        monkeypatch.setattr(PresetProcess, 'launch', launch)
        monkeypatch.setattr(PresetProcess, 'cleanup', cleanup)
        args = SimpleNamespace(source_root=None, camera_socket=path, fake=True, device='cpu', start_timeout=5, limit=30)
        presets = {'test': {'id': 'test', 'label': 'Synthetic scene'},
                   'camera': {'id': 'camera', 'label': 'Presenter camera', 'background': 'presenter-camera'}}
        worker = Worker(args, presets, 'test', 'test-token')
        app = web.Application()
        app.router.add_get('/stream', worker.stream)
        app.on_shutdown.append(worker.shutdown)
        runner = web.AppRunner(app)
        await runner.setup()
        try:
            await web.TCPSite(runner, '127.0.0.1', 0).start()
            host, port = runner.addresses[0]
            async with asyncio.timeout(12), ClientSession() as client:
                async with client.ws_connect(f'http://{host}:{port}/stream',
                                             headers={'Authorization': 'Bearer test-token'}) as ws:
                    ready = await message(ws, 'ready')
                    assert 'browser_camera' not in ready['presets'][0]
                    assert ready['presets'][1]['browser_camera'] is True
                    for scene, camera_id in [('test', 1), ('camera', True), ('camera', 0), ('camera', 2**53)]:
                        await ws.send_json({'type': 'open', 'preset': scene, 'camera_id': camera_id})
                        await message(ws, 'input_error')
                    assert profiles.empty()

                    async def browser_open(camera_id):
                        await ws.send_json({'type': 'open', 'preset': 'camera', 'camera_id': camera_id})
                        await message(ws, 'loading')
                        assert (await message(ws, 'camera_ready'))['camera_id'] == camera_id
                        assert await profiles.get() is True
                        return await connections.get()

                    first = await browser_open(1)
                    payload = b'a' * CAMERA_CHUNK_LIMIT
                    await ws.send_bytes(payload)
                    await ws.send_bytes(b'last')
                    assert await first.readexactly(CAMERA_CHUNK_LIMIT + 4) == payload + b'last'
                    second = await browser_open(2)
                    assert await first.read() == b''
                    await ws.send_bytes(b'webm-new')
                    assert await second.readexactly(8) == b'webm-new'
                    await ws.send_json({'type': 'open', 'preset': 'camera'})
                    await message(ws, 'loading')
                    assert await profiles.get() is False
                    assert await second.read() == b''
                    _, writer = await asyncio.open_unix_connection(path)
                    peer = await connections.get()
                    writer.write(b'mpegts')
                    await writer.drain()
                    assert await peer.readexactly(6) == b'mpegts'
                    writer.close()
                    await writer.wait_closed()
                    assert await peer.read() == b''
                    third = await browser_open(3)
                    await ws.send_json({'type': 'open', 'preset': 'test'})
                    await message(ws, 'loading')
                    await message(ws, 'hello')
                    assert await third.read() == b''
                    await ws.send_bytes(b'outside-camera')
                    response = await ws.receive()
                    while response.type == WSMsgType.BINARY:
                        response = await ws.receive()
                    assert response.type == WSMsgType.CLOSE and response.data == 1008
        finally:
            for writer in accepted:
                writer.close()
            await runner.cleanup()

    with tempfile.TemporaryDirectory(prefix='vc-camera-test.') as directory:
        asyncio.run(run(Path(directory) / 'camera.sock'))


def dot(image, x, y):
    red, green, blue = image.getpixel((x, y))
    return red > 170 and green > 110 and blue < 145


def blue_dot(image, x, y):
    red, green, blue = image.getpixel((x, y))
    return blue > 220 and green > 170 and red < 180


def dot_center(image):
    points = [x for x in range(image.width) if dot(image, x, 360)]
    return (points[0] + points[-1]) / 2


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
            async def health():
                async with client.get(base + '/health', headers=auth) as response:
                    return await response.json()

            async with asyncio.timeout(6):
                while True:
                    before = await health()
                    if before['source_frame'] is not None and before['source_frame'] >= 4:
                        break
                    await asyncio.sleep(0.025)
            assert before['active_preset'] == 'test'
            assert before['renderer_pid']
            assert not before['connected']
            async with client.ws_connect(base + '/stream', headers=auth) as ws:
                ready = await message(ws, 'ready')
                assert ready['default_preset'] == 'test'
                assert ready['active_preset'] == 'test'
                assert ready['actor_resize'] is True
                assert ready['timing_sync'] is True
                assert ready['active_actor'] == 'test-actor'
                assert ready['presets'][0]['default_actor'] == 'test-actor'
                assert [actor['id'] for actor in ready['actors']] == ['test-actor', 'test-actor-alt']
                async with client.get(base + '/stream', headers=auth) as response:
                    assert response.status == 409
                await ws.send_json({'type': 'open', 'preset': 'test'})
                await message(ws, 'loading')
                hello = await message(ws, 'hello')
                assert hello['width'] == 1280 and hello['actor'] == 'test-actor'
                fixed, image = await picture(ws)
                assert fixed['source_frame'] >= before['source_frame']
                assert (await health())['renderer_pid'] == before['renderer_pid']
                assert dot(image, 640, 360)
                for invalid in ({'step': True}, {'step': 1.0}, {'step': 2}, {'step': 1, 'extra': 0}):
                    await ws.send_json({'type': 'resize', 'seq': 1, **invalid})
                    assert 'integer step' in (await message(ws, 'input_error'))['message']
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
                moving_pid = (await health())['renderer_pid']
                await ws.send_json({'type': 'keys', 'keys': ['KeyD'], 'seq': 5})
                moved, _ = await picture(ws, lambda frame: frame['input_seq'] == 5)
            async with asyncio.timeout(6):
                while True:
                    async with client.get(base + '/health', headers=auth) as response:
                        if not (await response.json())['connected']:
                            break
                    await asyncio.sleep(0.025)
            await asyncio.sleep(0.3)
            detached = await health()
            assert detached['active_preset'] == 'test-moving'
            assert detached['renderer_pid'] == moving_pid
            assert detached['source_frame'] > moved['source_frame']
            async with client.ws_connect(base + '/stream', headers=auth) as ws:
                ready = await message(ws, 'ready')
                assert ready['protocol'] == 1
                assert ready['active_preset'] == 'test-moving'
                assert ready['active_actor'] == 'test-actor'
                await ws.send_json({'type': 'open', 'preset': 'test-moving'})
                await message(ws, 'loading')
                await message(ws, 'hello')
                retained, image = await picture(ws)
                assert retained['input_seq'] == 0
                assert retained['source_frame'] >= detached['source_frame']
                assert (await health())['renderer_pid'] == moving_pid
                anchor = dot_center(image) + retained['source_frame'] % 256
                still, image = await picture(ws, lambda frame: frame['source_frame'] >= retained['source_frame'] + 5)
                assert dot_center(image) + still['source_frame'] % 256 == pytest.approx(anchor, abs=1)
                await ws.send_json({'type': 'keys', 'keys': ['KeyA'], 'seq': 1})
                await picture(ws, lambda frame: frame['input_seq'] == 1)
                # An invalid actor leaves the active scene and renderer alone.
                await ws.send_json({'type': 'open', 'preset': 'test-moving', 'actor': 'missing'})
                assert 'configured compositor actor' in (await message(ws, 'input_error'))['message']
                assert (await health())['renderer_pid'] == moving_pid
                # Change only the actor, then reopen the same pair and keep its renderer.
                await ws.send_json({'type': 'open', 'preset': 'test-moving', 'actor': 'test-actor-alt'})
                await message(ws, 'loading')
                hello = await message(ws, 'hello')
                assert hello['preset'] == 'test-moving' and hello['actor'] == 'test-actor-alt'
                switched, image = await picture(ws)
                center = 640 - switched['source_frame'] % 256
                assert blue_dot(image, center, 360)
                assert not blue_dot(image, center + 19, 360)
                state = await health()
                assert state['active_preset'] == 'test-moving' and state['active_actor'] == 'test-actor-alt'
                assert state['renderer_pid'] != moving_pid
                for seq in range(2, 6):
                    await ws.send_json({'type': 'resize', 'seq': seq, 'step': 1})
                grown, _ = await picture(ws, lambda frame: frame['input_seq'] == 5)
                grown, image = await picture(ws, lambda frame: frame['source_frame'] >= grown['source_frame'] + 2)
                assert blue_dot(image, 640 - grown['source_frame'] % 256 + 19, 360)
                for seq in range(6, 10):
                    await ws.send_json({'type': 'resize', 'seq': seq, 'step': -1})
                shrunk, _ = await picture(ws, lambda frame: frame['input_seq'] == 9)
                shrunk, image = await picture(ws, lambda frame: frame['source_frame'] >= shrunk['source_frame'] + 2)
                assert not blue_dot(image, 640 - shrunk['source_frame'] % 256 + 19, 360)
                await ws.send_json({'type': 'open', 'preset': 'test-moving', 'actor': 'test-actor-alt'})
                await message(ws, 'loading')
                assert (await message(ws, 'hello'))['actor'] == 'test-actor-alt'
                assert (await health())['renderer_pid'] == state['renderer_pid']

    try:
        asyncio.run(test())
    finally:
        proc.terminate()
        output, _ = proc.communicate(timeout=12)
        assert proc.returncode == 0, output
    assert not (info_dir / 'token').exists()
    assert not (info_dir / 'info.json').exists()


def test_worker_deadline_owns_lifetime_even_without_a_page(tmp_path):
    proc = subprocess.run(
        [sys.executable, str(WORKER), '--fake', '--info-dir', str(tmp_path / 'worker'), '--limit', '0.5'],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=8)
    assert proc.returncode == 0, proc.stdout
    assert 'Compositor worker listening' in proc.stdout
    assert not (tmp_path / 'worker' / 'info.json').exists()
