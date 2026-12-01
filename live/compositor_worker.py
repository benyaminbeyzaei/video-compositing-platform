"""Private WebSocket endpoint for an independently deployed compositor runtime."""

import argparse
import asyncio
import contextlib
import errno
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
CAMERA_CHUNK_LIMIT = 64 * 1024
FRAME_LIMIT = 4 * 1024 * 1024
MAX_INT = 2**53 - 1  # exactly representable in the browser
SENT_FRAMES = 120
RUNTIME = Path(__file__).with_name('compositor_runtime.py').resolve()
FAKE_PRESETS = [
    {'id': 'test', 'label': 'Synthetic fixed camera', 'actor': 'test-actor'},
    {'id': 'test-moving', 'label': 'Synthetic moving camera', 'actor': 'test-actor'},
]
FAKE_ACTORS = [
    {'id': 'test-actor', 'label': 'Amber actor'},
    {'id': 'test-actor-alt', 'label': 'Blue actor'},
]
PRESENTER_CAMERA = 'presenter-camera'
ACTOR_MEDIA = ('object', 'alpha', 'object_key')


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


def requires_controller(preset):
    for field in ('background', 'object', 'alpha'):
        value = preset.get(field, '')
        if value in ('camera', PRESENTER_CAMERA) or value.startswith(('camera:', '/dev/')) or '://' in value:
            return True
    return False


def checked_identity(record, existing, title):
    name, label = record['id'], record['label']
    if not valid_id(name) or name in existing or not isinstance(label, str) or not label.strip() or len(label) > 100:
        raise ValueError(f'Each {title} must have a unique id and a label of 1 to 100 characters')
    return name


def actor_media(record, directory, title):
    values = {}
    for field in ('object', 'alpha'):
        if field in record:
            values[field] = location(record[field], directory, media=True)
    if 'object_key' in record:
        key = record['object_key']
        if not isinstance(key, list) or len(key) != 3 or any(type(value) is not int or not 0 <= value <= 255 for value in key):
            raise ValueError(f'{title}: object_key must be three RGB bytes')
        values['object_key'] = key
    return values


def load_actors(raw_actors, directory):
    if not isinstance(raw_actors, list) or not 1 <= len(raw_actors) <= 32:
        raise ValueError('Set between 1 and 32 actors')
    actors = {}
    required = {'id', 'label', 'object'}
    allowed = required.union(ACTOR_MEDIA)
    for raw in raw_actors:
        if type(raw) is not dict or required - raw.keys() or raw.keys() - allowed:
            raise ValueError('Set id, label, and object for each actor, with optional alpha and object_key')
        name = checked_identity(raw, actors, 'actor')
        actors[name] = {'id': name, 'label': raw['label'], **actor_media(raw, directory, f'Actor {name}')}
    return actors


def load_presets(path):
    document = json.loads(path.read_text())
    required = {'default_preset', 'presets'}
    if type(document) is not dict or required - document.keys() or document.keys() - required - {'actors'}:
        raise ValueError('Use default_preset, presets, and optional actors in the preset file')
    actors = load_actors(document['actors'], path.parent) if 'actors' in document else None
    presets = document['presets']
    if not isinstance(presets, list) or not 1 <= len(presets) <= 32:
        raise ValueError('Set between 1 and 32 presets')
    result = {}
    optional = {'camera_track', 'heads', 'pipeline', 'relight', 'cast_shadow', 'shadow_mode',
                'rescale', 'start', 'size', 'speed', 'fov'}
    required = {'id', 'label', 'background', 'object' if actors is None else 'actor'}
    if actors is None:
        optional.update(('alpha', 'object_key'))
    for raw in presets:
        if type(raw) is not dict or required - raw.keys() or raw.keys() - required - optional:
            fields = 'object' if actors is None else 'actor'
            raise ValueError(f'Set id, label, background, and {fields} for each preset, with documented options')
        name = checked_identity(raw, result, 'preset')
        preset = {'heads': ['camera', 'occlusion'], 'pipeline': 'shared',
                  'relight': False, 'cast_shadow': True, 'shadow_mode': 'fast',
                  'rescale': False, 'speed': 1.5, **raw}
        if preset['background'] != PRESENTER_CAMERA:
            preset['background'] = location(preset['background'], path.parent, media=True)
        if 'camera_track' in preset:
            preset['camera_track'] = location(preset['camera_track'], path.parent)
        if preset['background'] == PRESENTER_CAMERA and 'camera_track' in preset:
            raise ValueError(f'Preset {name}: a live presenter camera cannot use a recorded camera track')
        if actors is None:
            preset.update(actor_media(raw, path.parent, f'Preset {name}'))
        elif not valid_id(raw['actor']) or raw['actor'] not in actors:
            raise ValueError(f'Preset {name}: actor must name a configured actor')
        heads = preset['heads']
        if not isinstance(heads, list) or len(heads) > 32 or any(not valid_id(item) for item in heads):
            raise ValueError(f'Preset {name}: heads must be an array of head names')
        if any(type(preset[field]) is not bool for field in ('relight', 'cast_shadow', 'rescale')):
            raise ValueError(f'Preset {name}: relight, cast_shadow, and rescale must be booleans')
        if preset['pipeline'] not in ('shared', 'joint'):
            raise ValueError(f'Preset {name}: pipeline must be shared or joint')
        if preset['pipeline'] == 'joint' and (not preset['relight'] or len(heads) != 2
                                              or set(heads) != {'camera', 'occlusion'}):
            raise ValueError(f'Preset {name}: joint pipeline requires relight and camera and occlusion heads')
        if preset['shadow_mode'] not in ('fast', 'hdr'):
            raise ValueError(f'Preset {name}: shadow_mode must be fast or hdr')
        for field, ceiling in (('size', 20), ('speed', 50), ('fov', 180)):
            if field in preset and (not finite_number(preset[field]) or not 0 < preset[field] < ceiling):
                raise ValueError(f'Preset {name}: {field} must be positive and less than {ceiling}')
        if 'start' in preset and (not isinstance(preset['start'], list) or len(preset['start']) != 2
                                  or any(not finite_number(value) or not 0 <= value < limit
                                         for value, limit in zip(preset['start'], (WIDTH, HEIGHT)))):
            raise ValueError(f'Preset {name}: start must be an image point in the 1280×720 raster')
        result[name] = preset
    default = document['default_preset']
    if not valid_id(default) or default not in result:
        raise ValueError('default_preset must name a configured preset')
    return result, default, actors


def check_source(source_root, presets, actors=None):
    _, shared_heads = source_api(source_root)
    for name, preset in presets.items():
        unknown = set(preset['heads']) - set(shared_heads.HEAD_NAMES)
        if unknown:
            raise ValueError(f'Preset {name} names unavailable heads: {", ".join(sorted(unknown))}')
        check_media(preset, ('background', 'object', 'alpha', 'camera_track'), f'Preset {name}')
    for name, actor in (actors or {}).items():
        check_media(actor, ('object', 'alpha'), f'Actor {name}')


def check_media(selection, fields, title):
    for field in fields:
        value = selection.get(field)
        if value and value.startswith('/') and not Path(value).exists():
            raise ValueError(f'{title}: {field} does not exist at {value}')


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

    def __init__(self, camera, *, browser_camera=False):
        self.camera = camera
        self.browser_camera = browser_camera
        self.proc = None
        self.transport = None
        self.start_task = None
        self.stop_task = None
        self.reader_task = None
        self.latest = None
        self.position = 0
        self.last_frame = None
        self.finished = False
        self.first_frame = asyncio.Event()
        self.updated = asyncio.Event()

    def start(self, config):
        self.start_task = asyncio.create_task(self.launch(config))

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
        await self.write(config)

    async def control(self, message):
        await asyncio.shield(self.start_task)
        await self.write(message)

    async def write(self, message):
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
                self.position += 1
                self.last_frame = time.monotonic()
                self.first_frame.set()
                self.updated.set()
        except asyncio.IncompleteReadError:
            pass
        except Exception:
            LOG.exception('Could not read a renderer frame')
        finally:
            self.finished = True
            self.first_frame.set()
            self.updated.set()

    async def after(self, position):
        while self.position <= position and not self.finished:
            self.updated.clear()
            await self.updated.wait()
        if self.position <= position:
            raise RuntimeError('The compositor exited')
        return self.position, self.latest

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
        self.finished = True
        self.first_frame.set()
        self.updated.set()


class Session:
    def __init__(self, ws, worker):
        self.ws, self.worker = ws, worker
        self.renderer = None
        self.sender = None
        self.displayed = OrderedDict()
        self.frame = 0
        self.seq = 0
        self.epoch = 0
        self.ready = False
        self.camera_id = None
        self.camera_task = None
        self.camera_writer = None

    async def run(self):
        await timed(self.ws.send_json(self.worker.catalog()))
        try:
            async for request in self.ws:
                if request.type == WSMsgType.BINARY:
                    if not await self.receive_camera(request.data):
                        break
                    continue
                if request.type != WSMsgType.TEXT:
                    break
                if len(request.data.encode('utf-8')) > CONTROL_LIMIT:
                    await self.ws.close(code=1009, message=b'Control message exceeds 8 KiB')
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
            try:
                await self.stop_transport()
            finally:
                await self.worker.release_controller()

    async def control(self, message):
        kind = message.get('type')
        if kind == 'open':
            name = message.get('preset')
            if message.keys() - {'type', 'preset', 'actor', 'camera_id'} or not valid_id(name) or name not in self.worker.presets:
                raise ValueError('Select a configured compositor preset')
            if 'actor' in message and not valid_id(message['actor']):
                raise ValueError('Select a configured compositor actor')
            preset = self.worker.resolve(name, message.get('actor'))
            camera_id = None
            if 'camera_id' in message:
                camera_id = message['camera_id']
                if type(camera_id) is not int or not 0 < camera_id <= MAX_INT:
                    raise ValueError('Browser camera requires a positive camera_id')
                if not self.worker.accepts_browser_camera(preset):
                    raise ValueError('The selected scene does not accept a browser camera')
            await self.stop_transport()
            await timed(self.ws.send_json({'type': 'loading', 'message': 'Starting compositor…'}))
            self.renderer = await self.worker.select(preset, browser_camera=camera_id is not None)
            self.epoch = await self.worker.reset_input(self.renderer, self.seq)
            if camera_id is not None:
                self.camera_id = camera_id
                self.camera_task = asyncio.create_task(self.connect_camera(camera_id, self.renderer))
            self.sender = asyncio.create_task(self.send(preset, self.renderer, camera_id))
            return
        if kind == 'ping':
            t = message.get('t')
            if set(message) != {'type', 't'} or not finite_number(t) or abs(t) > MAX_INT:
                raise ValueError('Ping requires a timestamp')
            await timed(self.ws.send_json({'type': 'pong', 't': t, 'worker_ms': time.time_ns() // 1_000_000}))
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
        elif kind == 'resize':
            step = message.get('step')
            if set(message) != {'type', 'step', 'seq'} or type(step) is not int or step not in (-1, 1):
                raise ValueError('Resize requires an integer step of -1 or 1')
        else:
            raise ValueError('Unknown compositor input')
        await self.renderer.control({**message, 'epoch': self.epoch})
        self.seq = seq

    async def connect_camera(self, camera_id, renderer):
        deadline = time.monotonic() + self.worker.start_timeout
        try:
            while not renderer.finished:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    info = renderer.camera.lstat()
                    if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.geteuid():
                        raise ValueError('Invalid compositor camera socket')
                    _, writer = await asyncio.wait_for(asyncio.open_unix_connection(renderer.camera), remaining)
                except OSError as error:
                    if error.errno not in (errno.ENOENT, errno.ECONNREFUSED):
                        raise
                    await asyncio.sleep(min(0.1, remaining))
                    continue
                if self.camera_id != camera_id or renderer.finished:
                    writer.transport.abort()
                    return
                self.camera_writer = writer
                writer.transport.set_write_buffer_limits(high=CAMERA_CHUNK_LIMIT)
                await timed(self.ws.send_json({'type': 'camera_ready', 'camera_id': camera_id}))
                return
            raise TimeoutError('Compositor camera socket did not become ready')
        except (OSError, ValueError, TimeoutError):
            LOG.exception('Could not connect browser camera')
            await self.camera_error(camera_id, 'The browser camera could not connect to the renderer.')

    async def receive_camera(self, data):
        if self.camera_id is None:
            await self.ws.close(code=1008, message=b'Browser camera input is not active')
            return False
        camera_id, writer = self.camera_id, self.camera_writer
        if not data or len(data) > CAMERA_CHUNK_LIMIT:
            await self.camera_error(camera_id, 'Camera chunks must be between 1 byte and 64 KiB.')
            return False
        if writer is None or writer.is_closing():
            await self.camera_error(camera_id, 'The browser camera is not ready for frames.')
            return False
        try:
            writer.write(data)
            await timed(writer.drain())
        except (OSError, TimeoutError):
            await self.camera_error(camera_id, 'The renderer stopped receiving browser camera frames.')
            return False
        return True

    async def camera_error(self, camera_id, message):
        if self.camera_id != camera_id:
            return
        self.camera_id = None
        self.close_camera_writer()
        with contextlib.suppress(OSError, TimeoutError):
            await timed(self.ws.send_json({'type': 'camera_error', 'camera_id': camera_id, 'message': message}))

    def close_camera_writer(self):
        writer, self.camera_writer = self.camera_writer, None
        if writer is not None:
            writer.transport.abort()

    async def stop_camera(self):
        self.camera_id = None
        self.close_camera_writer()
        task, self.camera_task = self.camera_task, None
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def stop_transport(self):
        try:
            await self.stop_sender()
        finally:
            await self.stop_camera()

    async def send(self, preset, renderer, camera_id=None):
        hello = {'type': 'hello', 'preset': preset['id'], 'width': WIDTH, 'height': HEIGHT}
        if 'actor' in preset:
            hello['actor'] = preset['actor']
        try:
            position = 0
            while True:
                position, (latest, jpeg) = await renderer.after(position)
                header = dict(latest)
                if header.pop('input_epoch') != self.epoch:
                    header['input_seq'] = 0
                if not self.ready:
                    await timed(self.ws.send_json(hello))
                    self.ready = True
                self.frame += 1
                self.displayed[self.frame] = header['source_frame']
                if len(self.displayed) > SENT_FRAMES:
                    self.displayed.popitem(last=False)
                header.update(frame=self.frame, sent=time.time_ns() // 1_000_000)
                packet = json.dumps(header, separators=(',', ':')).encode() + b'\n' + jpeg
                await timed(self.ws.send_bytes(packet))
        except asyncio.CancelledError:
            raise
        except Exception:
            LOG.exception('Compositor preset %s ended', preset['id'])
            self.ready = False
            if camera_id is not None:
                await self.camera_error(camera_id, 'The compositor stopped receiving camera video. See the worker log.')
            else:
                with contextlib.suppress(ConnectionError, asyncio.TimeoutError):
                    await timed(self.ws.send_json({'type': 'error', 'message': 'The compositor stopped. See the worker log.'}))
        finally:
            self.ready = False
            self.displayed.clear()

    async def stop_sender(self):
        if self.sender is not None:
            self.sender.cancel()
            await asyncio.gather(self.sender, return_exceptions=True)
            self.sender = None
        self.ready = False
        self.displayed.clear()


class Worker:
    def __init__(self, args, presets, default, token, actors=None):
        self.source_root = str(args.source_root) if args.source_root else None
        self.camera_socket = args.camera_socket
        self.fake, self.device = args.fake, args.device
        self.start_timeout = args.start_timeout
        self.presets, self.default, self.token = presets, default, token
        self.actors = actors
        self.session = None
        self.active = None
        self.renderer = None
        self.supervisor = None
        self.epoch = 0
        self.limit = args.limit
        self.done = asyncio.Event()

    @property
    def active_preset(self):
        return self.active['id'] if self.renderer is not None and not self.renderer.finished else None

    @property
    def active_actor(self):
        return self.active.get('actor') if self.active_preset is not None else None

    def accepts_browser_camera(self, preset):
        return self.camera_socket is not None and preset.get('background') == PRESENTER_CAMERA

    def catalog(self):
        def descriptor(record):
            return {'id': record['id'], 'label': record['label'], 'requires_selection': requires_controller(record)}

        presets = [descriptor(preset) for preset in self.presets.values()]
        for offered in presets:
            if self.accepts_browser_camera(self.presets[offered['id']]):
                offered['browser_camera'] = True
        ready = {'type': 'ready', 'protocol': PROTOCOL, 'actor_resize': True, 'timing_sync': True, 'default_preset': self.default,
                 'active_preset': self.active_preset, 'presets': presets}
        if self.actors is not None:
            for offered in presets:
                offered['default_actor'] = self.presets[offered['id']]['actor']
            ready.update(actors=[descriptor(actor) for actor in self.actors.values()], active_actor=self.active_actor)
        return ready

    def resolve(self, name, actor=None):
        preset = self.presets[name]
        if self.actors is None:
            if actor is not None:
                raise ValueError('This compositor preset has a fixed actor')
            return preset
        actor = preset['actor'] if actor is None else actor
        if actor not in self.actors:
            raise ValueError('Select a configured compositor actor')
        media = {field: self.actors[actor][field] for field in ACTOR_MEDIA if field in self.actors[actor]}
        return {**preset, **media, 'actor': actor}

    async def autostart(self):
        preset = self.resolve(self.default)
        if not requires_controller(preset):
            await self.select(preset)

    async def select(self, preset, *, browser_camera=False):
        if self.done.is_set():
            raise ConnectionError('The compositor worker is stopping')
        if ((self.active_preset, self.active_actor) == (preset['id'], preset.get('actor'))
                and not browser_camera and not self.renderer.browser_camera):
            return self.renderer
        await self.stop_renderer()
        camera = self.camera_socket if preset.get('background') == PRESENTER_CAMERA else None
        renderer = self.renderer = PresetProcess(camera, browser_camera=browser_camera)
        self.active = preset
        renderer.start({'preset': preset, 'fake': self.fake, 'source_root': self.source_root,
                        'device': self.device, 'camera_socket': str(camera) if camera is not None else None,
                        'browser_camera': browser_camera})
        self.supervisor = asyncio.create_task(self.supervise(preset['id'], renderer))
        return renderer

    async def supervise(self, name, renderer):
        try:
            await asyncio.wait_for(asyncio.shield(renderer.start_task), self.start_timeout)
            await asyncio.wait_for(renderer.first_frame.wait(), self.start_timeout)
            while not renderer.finished:
                elapsed = time.monotonic() - renderer.last_frame
                if elapsed >= self.start_timeout:
                    raise TimeoutError('No compositor frames received')
                await asyncio.sleep(min(0.5, self.start_timeout - elapsed))
            raise RuntimeError('The compositor exited')
        except asyncio.CancelledError:
            raise
        except Exception:
            LOG.exception('Compositor preset %s ended', name)
        finally:
            await renderer.stop()

    async def stop_renderer(self):
        supervisor, self.supervisor = self.supervisor, None
        if supervisor is not None:
            supervisor.cancel()
            await asyncio.gather(supervisor, return_exceptions=True)
        renderer, self.renderer = self.renderer, None
        if renderer is not None:
            await renderer.stop()
        self.active = None

    async def reset_input(self, renderer, seq=0):
        self.epoch += 1
        await timed(renderer.control({'type': 'reset', 'epoch': self.epoch, 'seq': seq}))
        return self.epoch

    async def release_controller(self):
        if self.active_preset is None:
            return
        if requires_controller(self.active):
            await self.stop_renderer()
            if not self.done.is_set():
                await self.autostart()
            return
        try:
            await self.reset_input(self.renderer)
        except (OSError, asyncio.TimeoutError):
            LOG.warning('Could not reset compositor controls; the key lease will expire')

    def authorize(self, request):
        auth = request.headers.get('Authorization', '').encode()
        if not hmac.compare_digest(auth, b'Bearer ' + self.token.encode()):
            raise web.HTTPUnauthorized()

    async def health(self, request):
        self.authorize(request)
        renderer = self.renderer if self.active_preset is not None else None
        data = {
            'state': 'ready', 'protocol': PROTOCOL, 'connected': self.session is not None,
            'active_preset': self.active_preset, 'renderer_pid': renderer.proc.pid if renderer and renderer.proc else None,
            'source_frame': renderer.latest[0]['source_frame'] if renderer and renderer.latest else None,
        }
        if self.actors is not None:
            data['active_actor'] = self.active_actor
        return web.json_response(data)

    async def stream(self, request):
        self.authorize(request)
        if self.session is not None:
            raise web.HTTPConflict(text='A compositor controller is already connected')
        ws = web.WebSocketResponse(heartbeat=10, compress=False, max_msg_size=CAMERA_CHUNK_LIMIT + 1, timeout=3)
        session = self.session = Session(ws, self)
        try:
            await ws.prepare(request)
            await session.run()
        finally:
            self.session = None
        return ws

    async def watchdog(self):
        await asyncio.sleep(self.limit)
        self.done.set()

    async def shutdown(self, app):
        if self.session is not None:
            self.session.ws.force_close()
            await self.session.ws.close(code=1001, message=b'Compositor worker stopped')
        await self.stop_renderer()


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


async def serve(args, presets, default, actors=None):
    token = secrets.token_urlsafe(32)
    worker = Worker(args, presets, default, token, actors)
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
        await worker.autostart()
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
        if not all(finite_number(value) and value > 0 for value in (args.limit, args.start_timeout)):
            raise ValueError('Timeouts must be finite and positive')
        if args.fake:
            if args.source_root or args.presets:
                raise ValueError('--fake uses its own synthetic sources and presets')
            presets, default = {p['id']: p for p in FAKE_PRESETS}, FAKE_PRESETS[0]['id']
            actors = {actor['id']: actor for actor in FAKE_ACTORS}
        else:
            if args.source_root is None or not (args.source_root / 'compositor' / 'stream.py').is_file():
                raise ValueError('--source-root must point at the compositor source checkout')
            if not (args.source_root / 'compositor' / 'shared_heads.py').is_file():
                raise ValueError('The compositor source checkout must include the shared-head runtime')
            if args.presets is None:
                raise ValueError('Use --presets to supply the operator configured media and heads')
            args.source_root = args.source_root.resolve()
            presets, default, actors = load_presets(args.presets.resolve())
        if args.check:
            if not args.fake:
                check_source(args.source_root, presets, actors)
            print(f'Validated {len(presets)} compositor presets')
            return
        if any(p.get('background') == PRESENTER_CAMERA for p in presets.values()) and args.camera_socket is None:
            raise ValueError('A presenter-camera preset requires --camera-socket')
        if args.camera_socket:
            check_camera_path(args.camera_socket)
        if args.info_dir is None:
            raise ValueError('Use --info-dir to choose a private worker directory')
        with private_info(args.info_dir):
            asyncio.run(serve(args, presets, default, actors))
    except (OSError, ValueError, ImportError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
