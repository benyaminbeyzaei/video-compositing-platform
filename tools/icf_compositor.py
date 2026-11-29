"""Connect the local platform to an existing ICF compositor job."""

import argparse
import asyncio
import base64
import errno
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path, PurePosixPath

import compositor_session

CHUNK = 12 * 1024


def ssh_options(host, control_path):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', host):
        raise ValueError('Use a configured SSH host alias')
    options = ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ControlMaster=no',
               '-o', f'ControlPath={control_path}', '-o', 'ProxyCommand=false']
    check = subprocess.run([*options, '-O', 'check', host], capture_output=True, timeout=8)
    if check.returncode:
        raise RuntimeError(f'Open your ICF SSH master for {host} before connecting')
    return [*options, host]


def worker_details(ssh, job, *, camera=False):
    # The launcher creates this job's directory with mode 0700 and writes the token inside it.
    read_worker = (
        'import json, pathlib, sys; '
        'd = pathlib.Path.home() / "vc/live-compositor" / sys.argv[1]; '
        'print((d / "camera_socket").read_text().strip() if sys.argv[2] == "camera" else '
        'json.dumps({"info": json.loads((d / "info.json").read_text()), '
        '"token": (d / "token").read_text().strip()}))'
    )
    result = subprocess.run([*ssh, shlex.join(['python3', '-I', '-c', read_worker, job, 'camera' if camera else 'relay'])],
                            capture_output=True, timeout=12)
    if result.returncode:
        raise RuntimeError(f'Compositor job {job} has no readable endpoint yet. Check its Slurm status and log.')
    if camera:
        path = result.stdout.decode().strip()
        if not re.fullmatch(r'/(?:tmp|dev/shm)/vc-camera\.[A-Za-z0-9]+/camera\.sock', path):
            raise RuntimeError('Invalid compositor camera socket record')
        return path
    try:
        details = json.loads(result.stdout)
        port, token, bind = details['info']['port'], details['token'], details['info']['bind']
    except (TypeError, KeyError, ValueError):
        raise RuntimeError('Invalid compositor job endpoint record') from None
    if type(port) is not int or not 1 <= port <= 65535 or not isinstance(token, str) or bind != '127.0.0.1':
        raise RuntimeError('Invalid compositor job endpoint record')
    return port, token


def forward_command(ssh, job, worker_root, *endpoint):
    bridge = str(worker_root / 'live' / 'compositor_forward.py')
    # An additional CPU step in the specified allocation dials the worker's loopback socket.
    # Keep stdio free of a pseudo-terminal and send complete lines through Slurm.
    return [*ssh, shlex.join(['exec', 'srun', f'--jobid={job}', '--overlap', '--exact', '--nodes=1',
                              '--ntasks=1', '--cpus-per-task=1', '--gres=none',
                              'python3', '-I', bridge, *endpoint])]


async def to_step(source, dest):
    while data := await source.read(CHUNK):
        dest.write(base64.b64encode(data) + b'\n')
        await dest.drain()
    dest.close()


async def from_step(source, dest):
    async for line in source:
        dest.write(base64.b64decode(line.removesuffix(b'\n'), validate=True))
        await dest.drain()
    if dest.can_write_eof():
        dest.write_eof()


class Forwarder:
    def __init__(self, command):
        self.command = command
        self.clients = set()

    async def connect(self, reader, writer):
        if len(self.clients) >= 3:
            writer.close()
            return
        task = asyncio.current_task()
        self.clients.add(task)
        process = None
        pipes = []
        try:
            process = await asyncio.create_subprocess_exec(*self.command, stdin=asyncio.subprocess.PIPE,
                                                           stdout=asyncio.subprocess.PIPE)
            up = asyncio.create_task(to_step(reader, process.stdin))
            down = asyncio.create_task(from_step(process.stdout, writer))
            pipes = [up, down]
            done, _ = await asyncio.wait(pipes, return_when=asyncio.FIRST_COMPLETED)
            for finished in done:
                finished.result()
            if not down.done():
                await asyncio.wait_for(down, 5)
        except ConnectionError:
            pass  # the browser or local relay closed its side
        except (OSError, TimeoutError, ValueError) as exc:
            if not isinstance(exc, OSError) or exc.errno != errno.ENOTCONN:
                print(f'ICF forward closed: {exc}', file=sys.stderr)
        finally:
            for pipe in pipes:
                pipe.cancel()
            if process and process.returncode is None:
                try:
                    process.terminate()
                except ProcessLookupError:
                    pass
                try:
                    await asyncio.wait_for(process.wait(), 2)
                except TimeoutError:
                    try:
                        process.kill()
                    except ProcessLookupError:
                        pass
                    await process.wait()
            writer.close()
            await asyncio.gather(*pipes, return_exceptions=True)
            self.clients.discard(task)

    async def close(self):
        tasks = tuple(self.clients)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def connect(args):
    ssh = await asyncio.to_thread(ssh_options, args.ssh_host, args.control_path)
    remote_port, token = await asyncio.to_thread(worker_details, ssh, args.job)
    forwarder = Forwarder(forward_command(ssh, args.job, args.worker_root, '--port', str(remote_port)))
    server = await asyncio.start_server(forwarder.connect, '127.0.0.1', 0)
    attachment = compositor_session.Attachment(server.sockets[0].getsockname()[1], token)
    attaching = asyncio.create_task(asyncio.to_thread(compositor_session.attach, attachment))
    try:
        async with server:
            await asyncio.shield(attaching)
            print(f'Connected to ICF compositor job {args.job}. Press Ctrl+C to disconnect.', flush=True)
            await server.serve_forever()
    finally:
        await forwarder.close()
        await asyncio.gather(attaching, return_exceptions=True)
        compositor_session.detach(expected=attachment)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', help='Slurm ID of the single-node compositor job')
    parser.add_argument('--worker-root', '--platform-root', required=True, type=PurePosixPath,
                        help='absolute path to the unpacked worker package on ICF')
    parser.add_argument('--ssh-host', default='cluster-eb', help='SSH alias with an open master connection')
    parser.add_argument('--control-path', default=str(Path.home() / '.ssh' / 'cm-icf-%r@%h'))
    parser.add_argument('--camera', action='store_true', help='send MPEG-TS video on stdin to the presenter camera preset')
    args = parser.parse_args()
    if not re.fullmatch(r'[1-9][0-9]{0,17}', args.job):
        parser.error('job must be a numeric Slurm job ID')
    if not args.worker_root.is_absolute():
        parser.error('--worker-root must be absolute')
    try:
        if args.camera:
            if sys.stdin.isatty():
                parser.error('--camera expects video piped to stdin')
            ssh = ssh_options(args.ssh_host, args.control_path)
            path = worker_details(ssh, args.job, camera=True)
            return subprocess.run(forward_command(ssh, args.job, args.worker_root, '--camera-socket', path),
                                  stdout=subprocess.DEVNULL).returncode
        asyncio.run(connect(args))
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    sys.exit(main())
