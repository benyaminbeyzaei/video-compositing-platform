"""Headless adapter for a trusted, independently deployed compositor checkout."""

import io
import inspect
import json
import os
import struct
import sys
import threading
import time
import traceback
from pathlib import Path

from PIL import Image, ImageDraw

WIDTH, HEIGHT = 1280, 720
KEY_TIMEOUT = 1.5
MAX_RESIZE_LEVEL = 14  # fourteen of the renderer's 5% steps give at most ~2x in either direction
KEYS = {
    'KeyW': 'w', 'ArrowUp': 'w', 'KeyA': 'a', 'ArrowLeft': 'a',
    'KeyS': 's', 'ArrowDown': 's', 'KeyD': 'd', 'ArrowRight': 'd',
}


def write_packet(stream, header, body=b''):
    packet = json.dumps(header, separators=(',', ':')).encode() + b'\n' + body
    stream.write(struct.pack('!I', len(packet)))
    stream.write(packet)
    stream.flush()


class Controls:
    """Receive browser movement, frame-aligned clicks, and size adjustments."""

    name = 'browser'

    def __init__(self, seq=0):
        self.lock = threading.Lock()
        self.quit = threading.Event()
        self.held = set()
        self.requested = set()
        self.keys_at = 0.0
        self.click = None
        self.resize_level = 0
        self.resize_pending = 0
        self.seq = seq
        self.epoch = 0
        self.loop = None

    def read_input(self, stream):
        try:
            for line in stream:
                message = json.loads(line)
                with self.lock:
                    kind, epoch, seq = (message[key] for key in ('type', 'epoch', 'seq'))
                    if kind == 'reset' and epoch > self.epoch:
                        self.epoch, self.seq = epoch, seq
                        self.requested.clear()
                        self.keys_at = 0.0
                        self.click = None
                        self.resize_pending = 0
                        if self.loop is not None:
                            with self.loop.lock:
                                self.loop.commands[:] = [item for item in self.loop.commands
                                                        if item[0] not in ('place', 'resize')]
                        continue
                    if epoch != self.epoch or seq <= self.seq:
                        continue
                    if kind == 'keys':
                        self.requested = {KEYS[key] for key in message['keys']}
                        self.keys_at = time.perf_counter()
                    elif kind == 'click':
                        self.click = message
                    elif kind == 'resize':
                        limit = 2 * MAX_RESIZE_LEVEL
                        self.resize_pending = max(-limit, min(limit, self.resize_pending + message['step']))
                    self.seq = seq
        finally:
            self.quit.set()

    def snapshot(self):
        with self.lock:
            now = time.perf_counter()
            active = self.requested if not self.quit.is_set() and now - self.keys_at < KEY_TIMEOUT else set()
            click, self.click = self.click, None
            return now, active.copy(), click

    def acknowledged(self):
        with self.lock:
            return self.epoch, self.seq

    def apply_resize(self, epoch, command=None):
        with self.lock:
            if epoch != self.epoch or self.quit.is_set():
                return self.resize_level
            target = max(-MAX_RESIZE_LEVEL, min(MAX_RESIZE_LEVEL, self.resize_level + self.resize_pending))
            self.resize_pending = 0
            if command is not None:
                steps = target - self.resize_level
                for _ in range(abs(steps)):
                    command('plus' if steps > 0 else 'minus')
            self.resize_level = target
            return target

    def poll(self):
        now, active, click = self.snapshot()
        events = [('up', key, now) for key in self.held - active]
        events.extend(('down', key, now) for key in active - self.held)
        self.held = active
        if self.quit.is_set():
            events.append(('quit',))
            return events
        with self.lock:
            self.queue_placement(click)
        return events

    def queue_placement(self, click):
        # Called with self.lock held so a new controller cannot acquire an old click.
        loop = self.loop
        click = click if click is not None and click['epoch'] == self.epoch else None
        if loop is None or (click is None and not self.resize_pending):
            return
        with loop.lock:
            if click is not None:
                command = ('place', min(WIDTH - 0.5, click['x'] * WIDTH), min(HEIGHT - 0.5, click['y'] * HEIGHT))
                if loop.camera_track is not None:
                    command += (click['source_frame'] % len(loop.camera_track),)
                loop.commands[:] = [item for item in loop.commands if item[0] != 'place']
                loop.commands.append(command)
            # The compositor thread consumes the pending steps at a frame boundary.
            resize = ('resize', self.epoch)
            if self.resize_pending and resize not in loop.commands:
                loop.commands.append(resize)

    def close(self):
        pass

    def show(self, frame):
        pass  # on_output provides the RGB frame and its source index together.

    def set_title(self, title):
        pass


class Output:
    """Encode the newest frame off the compositor's display loop."""

    def __init__(self, stream, controls):
        self.stream, self.controls = stream, controls
        self.clock_offset = time.time() - time.perf_counter()
        self.condition = threading.Condition()
        self.latest = None
        self.produced = 0
        self.closed = False
        self.thread = threading.Thread(target=self.send, daemon=True)
        self.thread.start()

    def publish(self, item):
        rendered = time.time_ns() // 1_000_000
        captured = self.epoch_ms(item['t_input']) if 't_input' in item else rendered
        epoch, seq = self.controls.acknowledged()
        with self.condition:
            self.produced += 1
            metadata = {'source_frame': item['n_bg'], 'input_seq': seq, 'input_epoch': epoch,
                        'captured': captured, 'rendered': rendered, 'produced': self.produced,
                        'placed': bool(item.get('placed', True)),
                        'relit': bool(item.get('relit', False)), 'shadowed': bool(item.get('shadowed', False))}
            for field, timestamp in (('decoded', 't_arrive'), ('started', 't_start'), ('finished', 't_done')):
                if timestamp in item:
                    metadata[field] = self.epoch_ms(item[timestamp])
            self.latest = (item['frame'], metadata)
            self.condition.notify()

    def epoch_ms(self, monotonic_seconds):
        return int((monotonic_seconds + self.clock_offset) * 1000)

    def send(self):
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: self.latest is not None or self.closed)
                    if self.latest is None:
                        return
                    payload, self.latest = self.latest, None
                frame, metadata = payload
                picture = frame if isinstance(frame, Image.Image) else Image.fromarray(frame, mode='RGB')
                if picture.size != (WIDTH, HEIGHT):
                    raise ValueError('The compositor must output 1280×720 RGB')
                with io.BytesIO() as jpeg:
                    picture.save(jpeg, 'JPEG', quality=85)
                    write_packet(self.stream, metadata, jpeg.getvalue())
        except BrokenPipeError:
            self.controls.quit.set()
        except Exception:
            traceback.print_exc()
            self.controls.quit.set()

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify()
        self.thread.join()


def source_api(source_root):
    source_root = Path(source_root).resolve()
    sys.path.insert(0, str(source_root))
    from compositor import shared_heads, stream

    if not all(Path(module.__file__).resolve().is_relative_to(source_root) for module in (stream, shared_heads)):
        raise RuntimeError('The renderer was not imported from the configured source checkout')
    required = {'camera_track', 'pipeline', 'on_output', 'relight', 'cast_shadow', 'shadow_mode'}
    if not required <= inspect.signature(stream.Loop).parameters.keys():
        raise RuntimeError('The source checkout lacks the required camera-track and shared-head stream interface')
    return stream, shared_heads


def camera_listener(source, *, browser_camera=False):
    command = source.command

    def listen(paced=True):
        args = command(paced=paced)
        index = args.index(source.url)
        if args[index - 1] != '-i':
            raise RuntimeError('The source decoder command changed its input interface')
        transport = ['-listen', '1']
        before_input = args[:index - 1]
        if browser_camera:
            transport += ['-f', 'matroska', '-c:v', 'vp8']
            # Stream probing normally buffers the initial WebM keyframe. Keep
            # it for decoding, even when MediaRecorder sends long GOPs.
            if '-fflags' in before_input:
                flag = before_input.index('-fflags')
                if before_input[flag + 1] == 'nobuffer':
                    del before_input[flag:flag + 2]
        return before_input + transport + args[index - 1:]

    source.command = listen


def compositor(source_root, preset, device, controls, output, camera_socket=None, *, browser_camera=False):
    """Run the source loop with its own weights, geometry, and input sources."""
    stream, shared_heads = source_api(source_root)
    if controls.quit.is_set():
        return
    background = f'unix://{camera_socket}' if camera_socket else preset['background']
    bg, obj, clean = stream.open_sources(background, preset['object'], preset.get('alpha'), preset.get('object_key'),
                                         background_size=(WIDTH, HEIGHT))
    if camera_socket:
        camera_listener(bg, browser_camera=browser_camera)
    factors = obj.own_size_factors()[0] if preset['rescale'] else None
    track = None
    if 'camera_track' in preset:
        if bg.live:
            raise ValueError('A frame-indexed camera track requires a prerecorded background')
        track = stream.G.CameraTrack.load(preset['camera_track'])
        source = stream.probe(bg.url, 'width,height,nb_frames')
        if (track.width, track.height) != (source['width'], source['height']):
            raise ValueError('Camera track calibration raster does not match the background')
        frames = source.get('nb_frames', '')
        if str(frames).isdigit() and len(track) != int(frames):
            raise ValueError('The camera track must cover every background frame')
        crop = stream.fitted(track.width, track.height, bg.crop) if bg.crop else None
        track = track.resized(WIDTH, HEIGHT, crop)
    if controls.quit.is_set():
        return
    if preset.get('pipeline', 'shared') == 'joint':
        from compositor import joint_demo

        if not Path(joint_demo.__file__).resolve().is_relative_to(Path(source_root).resolve()):
            raise RuntimeError('The joint renderer was not imported from the configured source checkout')
        pipeline = joint_demo.build_pipeline(stream.HEAD_ROOT, device=device)
    else:
        pipeline = shared_heads.Pipeline(stream.HEAD_ROOT, device=device, enabled=preset['heads'])

    class BrowserLoop(stream.Loop):
        def _command(self, state, command, frame=0):
            if command[0] == 'resize':
                apply = super()._command
                controls.apply_resize(command[1], lambda direction: apply(state, (direction,), frame))
            else:
                super()._command(state, command, frame)

    loop = BrowserLoop(bg, obj, controls, device=device, clean=clean, camera_track=track, pipeline=pipeline,
                       start=preset.get('start'), size=preset.get('size'), speed=preset['speed'], fov=preset.get('fov'),
                       factors=factors, relight=preset['relight'], cast_shadow=preset['cast_shadow'],
                       shadow_mode=preset['shadow_mode'], on_output=output.publish)
    controls.loop = loop
    if not controls.quit.is_set():
        loop.run()


def fake(preset, controls, output):
    """A deterministic synthetic source for testing the full transport without weights."""
    x, y = WIDTH // 2, HEIGHT // 2
    birth = time.monotonic()
    source_frame = 0
    moving = preset['id'] == 'test-moving'
    color = '#83caff' if preset.get('actor') == 'test-actor-alt' else '#fcba65'
    while not controls.quit.is_set():
        _, keys, click = controls.snapshot()
        epoch, _ = controls.acknowledged()
        radius = round(17 * 1.05 ** controls.apply_resize(epoch))
        shift = source_frame % 256 if moving else 0
        if click is not None:
            clicked_shift = click['source_frame'] % 256 if moving else 0
            x, y = int(click['x'] * WIDTH) + clicked_shift, int(click['y'] * HEIGHT)
        x = max(0, min(WIDTH + shift, x + (('d' in keys) - ('a' in keys)) * 12))
        y = max(0, min(HEIGHT, y + (('s' in keys) - ('w' in keys)) * 12))
        image = Image.new('RGB', (WIDTH, HEIGHT), '#192f3e')
        draw = ImageDraw.Draw(image)
        for start in range(-shift, WIDTH, 128):
            draw.line([(start, 0), (start, HEIGHT)], fill='#335160', width=2)
        for height in range(0, HEIGHT, 90):
            draw.line([(0, height), (WIDTH, height)], fill='#335160', width=2)
        projected_x = x - shift
        draw.ellipse((projected_x - radius, y - radius, projected_x + radius, y + radius), fill=color)
        draw.text((32, 32), f'{preset["label"]} | {source_frame}', fill='#e0eef6')
        output.publish({'frame': image, 'n_bg': source_frame})
        source_frame += 1
        controls.quit.wait(max(0, birth + source_frame / 20 - time.monotonic()))


def main(fd):
    os.umask(0o077)
    config = json.loads(sys.stdin.readline())
    controls = Controls()
    threading.Thread(target=controls.read_input, args=(sys.stdin,), daemon=True).start()
    with os.fdopen(fd, 'wb') as channel:
        output = Output(channel, controls)
        try:
            if config['fake']:
                fake(config['preset'], controls, output)
            else:
                compositor(config['source_root'], config['preset'], config['device'], controls, output,
                           config['camera_socket'], browser_camera=config.get('browser_camera', False))
        finally:
            output.close()


if __name__ == '__main__':
    main(int(sys.argv[1]))
