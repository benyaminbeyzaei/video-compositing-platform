"""Private WebSocket endpoint for an independently deployed compositor runtime."""

import argparse
import asyncio
import contextlib
import fcntl
import hmac
import ipaddress
import json
import logging
import math
import os
import re
import secrets
import signal
import socket
import stat
import struct
import sys
import tempfile
import time
from collections import OrderedDict
from pathlib import Path

from aiohttp import WSMsgType, web

from compositor_runtime import HEIGHT, KEYS, WIDTH, source_api

LOG = logging.getLogger(__name__)
PROTOCOL = 1
CONTROL_LIMIT = 8192
FRAME_LIMIT = 4 * 1024 * 1024
MAX_INT = 2**53 - 1  # exactly representable in the browser
SENT_FRAMES = 120
RUNTIME = Path(__file__).with_name('compositor_runtime.py').resolve()
FAKE_PRESETS = [
    {'id': 'test', 'label': 'Synthetic fixed camera'},
    {'id': 'test-moving', 'label': 'Synthetic moving camera'},
]
PRESENTER_CAMERA = 'presenter-camera'


def finite_number(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def valid_id(value):
    return isinstance(value, str) and re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,63}', value) is not None


def location(value, directory, *, media=False):
    if not isinstance(value, str) or not value or value.startswith('-'):
        raise ValueError('Preset paths and media sources must be nonempty strings')
    if media and (value == 'camera' or value.startswith(('camera:', 'take:')) or '://' in value):
        return value
    return str((directory / value).resolve())


def load_presets(path):
    document = json.loads(path.read_text())
    if type(document) is not dict or set(document) != {'default_preset', 'presets'}:
        raise ValueError('Use default_preset and presets in the preset file')
    presets = document['presets']
    if not isinstance(presets, list) or not 1 <= len(presets) <= 32:
        raise ValueError('Set between 1 and 32 presets')
    result = {}
    optional = {'alpha', 'object_key', 'camera_track', 'heads', 'relight', 'cast_shadow', 'shadow_mode',
                'rescale', 'start', 'size', 'speed', 'fov'}
    required = {'id', 'label', 'background', 'object'}
    for raw in presets:
        if type(raw) is not dict or required - raw.keys() or raw.keys() - required - optional:
            raise ValueError('Set id, label, background, and object for each preset, with documented options')
        name, label = raw['id'], raw['label']
        if not valid_id(name) or name in result or not isinstance(label, str) or not label.strip() or len(label) > 100:
            raise ValueError('Each preset must have a unique id and a label of 1 to 100 characters')
        preset = {'heads': ['camera', 'occlusion'], 'relight': False, 'cast_shadow': True, 'shadow_mode': 'fast',
                  'rescale': False, 'speed': 1.5, **raw}
        for field in ('background', 'object', 'alpha', 'camera_track'):
            if field in preset:
                if field == 'background' and preset[field] == PRESENTER_CAMERA:
                    continue
                preset[field] = location(preset[field], path.parent, media=field != 'camera_track')
        if preset['background'] == PRESENTER_CAMERA and 'camera_track' in preset:
            raise ValueError(f'Preset {name}: a live presenter camera cannot use a recorded camera track')
        heads = preset['heads']
        if not isinstance(heads, list) or len(heads) > 32 or any(not valid_id(item) for item in heads):
            raise ValueError(f'Preset {name}: heads must be an array of head names')
        if any(type(preset[field]) is not bool for field in ('relight', 'cast_shadow', 'rescale')):
            raise ValueError(f'Preset {name}: relight, cast_shadow, and rescale must be booleans')
        if preset['shadow_mode'] not in ('fast', 'hdr'):
            raise ValueError(f'Preset {name}: shadow_mode must be fast or hdr')
        for field, ceiling in (('size', 20), ('speed', 50), ('fov', 180)):
            if field in preset and (not finite_number(preset[field]) or not 0 < preset[field] < ceiling):
                raise ValueError(f'Preset {name}: {field} must be positive and less than {ceiling}')
        if 'start' in preset and (not isinstance(preset['start'], list) or len(preset['start']) != 2
                                  or any(not finite_number(value) or not 0 <= value < limit
                                         for value, limit in zip(preset['start'], (WIDTH, HEIGHT)))):
            raise ValueError(f'Preset {name}: start must be an image point in the 1280×720 raster')
        if 'object_key' in preset and (not isinstance(preset['object_key'], list) or len(preset['object_key']) != 3
                                       or any(type(value) is not int or not 0 <= value <= 255
                                              for value in preset['object_key'])):
            raise ValueError(f'Preset {name}: object_key must be three RGB bytes')
        result[name] = preset
    default = document['default_preset']
    if not valid_id(default) or default not in result:
        raise ValueError('default_preset must name a configured preset')
    return result, default


def check_source(source_root, presets):
    _, shared_heads = source_api(source_root)
    for name, preset in presets.items():
        unknown = set(preset['heads']) - set(shared_heads.HEAD_NAMES)
        if unknown:
            raise ValueError(f'Preset {name} names unavailable heads: {", ".join(sorted(unknown))}')
        for field in ('background', 'object', 'alpha', 'camera_track'):
            value = preset.get(field)
            if value and value.startswith('/') and not Path(value).exists():
                raise ValueError(f'Preset {name}: {field} does not exist at {value}')


def check_camera_path(path):
    if (not path.is_absolute() or '..' in path.parts or len(os.fsencode(path)) > 107
            or re.fullmatch(r'/[a-zA-Z0-9._/-]+', str(path)) is None):
        raise ValueError('Use an absolute camera socket path shorter than 108 bytes with simple path components')
    parent = path.parent.lstat()
    if not stat.S_ISDIR(parent.st_mode) or parent.st_uid != os.geteuid() or (parent.st_mode & 0o077):
        raise ValueError('Use a private camera socket directory owned by this user with mode 700')


def remove_camera_socket(path):
    try:
        owned = path.lstat()
    except FileNotFoundError:
        return
    if not stat.S_ISSOCK(owned.st_mode) or owned.st_uid != os.geteuid():
        raise ValueError('The configured camera socket path is occupied by another file')
    path.unlink()


async def timed(awaitable):
    return await asyncio.wait_for(awaitable, 3)


class PresetProcess:
    """One renderer subprocess per active preset, including its decoder processes."""

    def __init__(self, camera):
        self.camera = camera
        self.proc = None
        self.transport = None
        self.start_task = None
        self.stop_task = None
        self.reader_task = None
        self.latest = None
        self.finished = False
        self.updated = asyncio.Event()

    async def start(self, config):
        self.start_task = asyncio.create_task(self.launch(config))
        await asyncio.shield(self.start_task)

    async def launch(self, config):
        if self.camera is not None:
            remove_camera_socket(self.camera)
        read_fd, write_fd = os.pipe()
        stream = os.fdopen(read_fd, 'rb', buffering=0)
        try:
            reader = asyncio.StreamReader()
            self.transport, _ = await asyncio.get_running_loop().connect_read_pipe(
                lambda: asyncio.StreamReaderProtocol(reader), stream)
            self.proc = await asyncio.create_subprocess_exec(
                sys.executable, str(RUNTIME), str(write_fd), stdin=asyncio.subprocess.PIPE,
                pass_fds=(write_fd,), start_new_session=True)
        finally:
            os.close(write_fd)
            if self.transport is None:
                stream.close()
        self.reader_task = asyncio.create_task(self.read(reader))
        await self.control(config)

    async def control(self, message):
        if self.proc is None or self.finished:
            return
        self.proc.stdin.write(json.dumps(message, separators=(',', ':')).encode() + b'\n')
        await timed(self.proc.stdin.drain())

    async def read(self, reader):
        try:
            while True:
                (size,) = struct.unpack('!I', await reader.readexactly(4))
                if not 0 < size <= FRAME_LIMIT - 256:
                    raise ValueError('Renderer sent an invalid frame size')
                packet = await reader.readexactly(size)
                header, separator, jpeg = packet.partition(b'\n')
                if not separator or len(header) > 512 or not jpeg.startswith(b'\xff\xd8'):
                    raise ValueError('Renderer sent an invalid frame')
                self.latest = (json.loads(header), jpeg)
                self.updated.set()
        except asyncio.IncompleteReadError:
            pass
        except Exception:
            LOG.exception('Could not read a renderer frame')
        finally:
            self.finished = True
            self.updated.set()

    async def stop(self):
        if self.stop_task is None:
            self.stop_task = asyncio.create_task(self.cleanup())
        await asyncio.shield(self.stop_task)

    async def cleanup(self):
        if self.start_task is not None:
            await asyncio.gather(self.start_task, return_exceptions=True)
        proc, self.proc = self.proc, None
        if proc is not None:
            proc.stdin.close()
            for timeout, sig in ((2, signal.SIGTERM), (1, signal.SIGKILL)):
                try:
                    await asyncio.wait_for(proc.wait(), timeout)
                    break
                except asyncio.TimeoutError:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(proc.pid, sig)
            await proc.wait()
        if self.transport is not None:
            self.transport.close()
            self.transport = None
        if self.reader_task is not None:
            self.reader_task.cancel()
            await asyncio.gather(self.reader_task, return_exceptions=True)
            self.reader_task = None
        if self.camera is not None:
            try:
                remove_camera_socket(self.camera)
            except (OSError, ValueError):
                LOG.exception('Could not clean up the configured camera socket')


class Session:
    def __init__(self, ws, worker):
        self.ws, self.worker = ws, worker
        self.renderer = None
        self.sender = None
        self.displayed = OrderedDict()
        self.frame = 0
        self.seq = 0
        self.ready = False

    async def run(self):
        await timed(self.ws.send_json({
            'type': 'ready', 'protocol': PROTOCOL, 'default_preset': self.worker.default,
            'presets': [{'id': p['id'], 'label': p['label']} for p in self.worker.presets.values()],
        }))
        try:
            async for request in self.ws:
                if request.type != WSMsgType.TEXT:
                    await self.ws.close(code=1003, message=b'Expected JSON text inputs')
                    break
                try:
                    message = json.loads(request.data)
                    if type(message) is not dict:
                        raise ValueError('Expected a JSON object')
                    await self.control(message)
                except (ValueError, RecursionError) as error:
                    await timed(self.ws.send_json({'type': 'input_error', 'message': str(error)}))
                except (ConnectionError, asyncio.TimeoutError):
                    break
        finally:
            await self.stop()

    async def control(self, message):
        kind = message.get('type')
        if kind == 'open':
            name = message.get('preset')
            if set(message) != {'type', 'preset'} or not valid_id(name) or name not in self.worker.presets:
                raise ValueError('Select a configured compositor preset')
            await self.stop()
            await timed(self.ws.send_json({'type': 'loading', 'message': 'Starting compositor…'}))
            preset = self.worker.presets[name]
            camera = self.worker.camera_socket if preset.get('background') == PRESENTER_CAMERA else None
            self.renderer = PresetProcess(camera)
            self.sender = asyncio.create_task(self.send(name, self.renderer))
            return
        if kind == 'ping':
            t = message.get('t')
            if set(message) != {'type', 't'} or not finite_number(t) or abs(t) > MAX_INT:
                raise ValueError('Ping requires a timestamp')
            await timed(self.ws.send_json({'type': 'pong', 't': t}))
            return
        if not self.ready:
            return
        seq = message.get('seq')
        if type(seq) is not int or not 0 < seq <= MAX_INT:
            raise ValueError('Input requires a positive sequence number')
        if seq <= self.seq:
            return
        if kind == 'keys':
            keys = message.get('keys')
            if (set(message) != {'type', 'keys', 'seq'} or not isinstance(keys, list) or len(keys) > len(KEYS)
                    or any(not isinstance(key, str) or key not in KEYS for key in keys)):
                raise ValueError('Movement supports WASD or arrow keys')
        elif kind == 'click':
            x, y, frame = (message.get(key) for key in ('x', 'y', 'frame'))
            if (set(message) != {'type', 'x', 'y', 'frame', 'seq'} or type(frame) is not int
                    or not all(finite_number(value) and 0 <= value <= 1 for value in (x, y))):
                raise ValueError('Click requires normalized coordinates and a displayed frame ID')
            if frame not in self.displayed:
                raise ValueError('That frame is no longer available. Click the current picture.')
            message['source_frame'] = self.displayed[frame]
        else:
            raise ValueError('Unknown compositor input')
        await self.renderer.control(message)
        self.seq = seq

    async def send(self, name, renderer):
        preset = self.worker.presets[name]
        config = {'preset': preset, 'fake': self.worker.fake, 'seq': self.seq,
                  'source_root': self.worker.source_root, 'device': self.worker.device,
                  'camera_socket': str(renderer.camera) if renderer.camera is not None else None}
        try:
            await renderer.start(config)
            until = time.monotonic() + self.worker.start_timeout
            while True:
                await asyncio.wait_for(renderer.updated.wait(), max(0.001, until - time.monotonic()))
                renderer.updated.clear()
                if renderer.latest is None and renderer.finished:
                    raise RuntimeError('The compositor exited')
                if renderer.latest is None:
                    continue
                header, jpeg = renderer.latest
                renderer.latest = None
                if not self.ready:
                    await timed(self.ws.send_json({'type': 'hello', 'preset': name, 'width': WIDTH, 'height': HEIGHT}))
                    self.ready = True
                self.frame += 1
                self.displayed[self.frame] = header['source_frame']
                if len(self.displayed) > SENT_FRAMES:
                    self.displayed.popitem(last=False)
                header.update(frame=self.frame, sent=time.time_ns() // 1_000_000)
                packet = json.dumps(header, separators=(',', ':')).encode() + b'\n' + jpeg
                await timed(self.ws.send_bytes(packet))
                if renderer.finished:
                    raise RuntimeError('The compositor exited')
                until = time.monotonic() + self.worker.start_timeout
        except asyncio.CancelledError:
            raise
        except Exception:
            LOG.exception('Compositor preset %s ended', name)
            self.ready = False
            with contextlib.suppress(ConnectionError, asyncio.TimeoutError):
                await timed(self.ws.send_json({'type': 'error', 'message': 'The compositor stopped. See the worker log.'}))
        finally:
            self.ready = False
            self.displayed.clear()
            await renderer.stop()

    async def stop(self):
        if self.sender is not None:
            self.sender.cancel()
            await asyncio.gather(self.sender, return_exceptions=True)
            self.sender = None
        if self.renderer is not None:
            await self.renderer.stop()
            self.renderer = None
        self.ready = False
        self.displayed.clear()


class Worker:
    def __init__(self, args, presets, default, token):
        self.source_root = str(args.source_root) if args.source_root else None
        self.camera_socket = args.camera_socket
        self.fake, self.device = args.fake, args.device
        self.start_timeout = args.start_timeout
        self.presets, self.default, self.token = presets, default, token
        self.session = None
        self.idle, self.limit = args.idle, args.limit
        self.started = self.last_seen = time.monotonic()
        self.done = asyncio.Event()

    def authorize(self, request):
        auth = request.headers.get('Authorization', '').encode()
        if not hmac.compare_digest(auth, b'Bearer ' + self.token.encode()):
            raise web.HTTPUnauthorized()

    async def health(self, request):
        self.authorize(request)
        return web.json_response({'state': 'ready', 'protocol': PROTOCOL, 'connected': self.session is not None})

    async def stream(self, request):
        self.authorize(request)
        if self.session is not None:
            raise web.HTTPConflict(text='A compositor controller is already connected')
        ws = web.WebSocketResponse(heartbeat=10, max_msg_size=CONTROL_LIMIT, timeout=3)
        session = self.session = Session(ws, self)
        try:
            await ws.prepare(request)
            await session.run()
        finally:
            self.session = None
            self.last_seen = time.monotonic()
        return ws

    async def watchdog(self):
        while not self.done.is_set():
            now = time.monotonic()
            if now - self.started >= self.limit or (self.session is None and now - self.last_seen >= self.idle):
                self.done.set()
                return
            await asyncio.sleep(0.25)

    async def shutdown(self, app):
        if self.session is not None:
            self.session.ws.force_close()
            await self.session.ws.close(code=1001, message=b'Compositor worker stopped')


@contextlib.contextmanager
def private_info(path):
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or (info.st_mode & 0o077):
        raise ValueError('Use an info directory owned by this user with mode 700')
    fd = os.open(path / 'worker.lock', os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'wb') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError('A compositor worker already uses this info directory') from error
        try:
            yield
        finally:
            for name in ('token', 'info.json'):
                (path / name).unlink(missing_ok=True)


def private_write(path, content):
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as stream:
        try:
            stream.write(content)
            stream.flush()
            os.replace(stream.name, path)
        finally:
            Path(stream.name).unlink(missing_ok=True)


async def serve(args, presets, default):
    token = secrets.token_urlsafe(32)
    worker = Worker(args, presets, default, token)
    app = web.Application()
    app.router.add_get('/health', worker.health)
    app.router.add_get('/stream', worker.stream)
    app.on_shutdown.append(worker.shutdown)
    runner = web.AppRunner(app, access_log=None, shutdown_timeout=8)
    await runner.setup()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, worker.done.set)
    watchdog = asyncio.create_task(worker.watchdog())
    sock = None
    try:
        sock = socket.create_server((args.host, args.port))
        await web.SockSite(runner, sock).start()
        info = {'host': socket.gethostname(), 'bind': args.host,
                'port': sock.getsockname()[1], 'pid': os.getpid(), 'protocol': PROTOCOL}
        private_write(args.info_dir / 'token', token)
        private_write(args.info_dir / 'info.json', json.dumps(info))
        LOG.info('Compositor worker listening on %s:%d', args.host, info['port'])
        await worker.done.wait()
    finally:
        watchdog.cancel()
        await asyncio.gather(watchdog, return_exceptions=True)
        try:
            await runner.cleanup()
        finally:
            if sock is not None:
                sock.close()
            for sig in (signal.SIGINT, signal.SIGTERM):
                loop.remove_signal_handler(sig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path)
    parser.add_argument('--presets', type=Path)
    parser.add_argument('--camera-socket', type=Path, help='private Unix socket for the presenter-camera preset')
    parser.add_argument('--info-dir', type=Path)
    parser.add_argument('--fake', action='store_true', help='synthetic frames with no source or model dependencies')
    parser.add_argument('--check', action='store_true', help='validate the preset file and source entry point, then exit')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--host', default='127.0.0.1', help='loopback or an explicit private IPv4 address')
    parser.add_argument('--port', type=int, default=0)
    parser.add_argument('--idle', type=float, default=600)
    parser.add_argument('--limit', type=float, default=1800)
    parser.add_argument('--start-timeout', type=float, default=180, help='seconds allowed before a frame is available')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    try:
        address = ipaddress.IPv4Address(args.host)
        if not address.is_loopback and not any(address in ipaddress.IPv4Network(block)
                                               for block in ('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16')):
            raise ValueError('Bind the worker to loopback or to an explicit RFC 1918 address')
        if not 0 <= args.port <= 65535:
            raise ValueError('Port must be between 0 and 65535')
        if not all(finite_number(value) and value > 0 for value in (args.idle, args.limit, args.start_timeout)):
            raise ValueError('Timeouts must be finite and positive')
        if args.fake:
            if args.source_root or args.presets:
                raise ValueError('--fake uses its own synthetic sources and presets')
            presets, default = {p['id']: p for p in FAKE_PRESETS}, FAKE_PRESETS[0]['id']
        else:
            if args.source_root is None or not (args.source_root / 'compositor' / 'stream.py').is_file():
                raise ValueError('--source-root must point at the compositor source checkout')
            if not (args.source_root / 'compositor' / 'shared_heads.py').is_file():
                raise ValueError('The compositor source checkout must include the shared-head runtime')
            if args.presets is None:
                raise ValueError('Use --presets to supply the operator configured media and heads')
            args.source_root = args.source_root.resolve()
            presets, default = load_presets(args.presets.resolve())
        if args.check:
            if not args.fake:
                check_source(args.source_root, presets)
            print(f'Validated {len(presets)} compositor presets')
            return
        if any(p.get('background') == PRESENTER_CAMERA for p in presets.values()) and args.camera_socket is None:
            raise ValueError('A presenter-camera preset requires --camera-socket')
        if args.camera_socket:
            check_camera_path(args.camera_socket)
        if args.info_dir is None:
            raise ValueError('Use --info-dir to choose a private worker directory')
        with private_info(args.info_dir):
            asyncio.run(serve(args, presets, default))
    except (OSError, ValueError, ImportError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
