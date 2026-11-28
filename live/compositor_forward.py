"""Forward an SSH/Slurm step's standard I/O to this node's compositor socket."""

import argparse
import base64
import errno
import os
import socket
import stat
import sys
import threading
import time
from pathlib import Path


CHUNK = 12 * 1024


def forward(port):
    with socket.create_connection(('127.0.0.1', port), timeout=5) as worker:
        worker.settimeout(None)

        def send():
            try:
                for block in sys.stdin.buffer:
                    worker.sendall(base64.b64decode(block.removesuffix(b'\n'), validate=True))
            except (ValueError, OSError):
                pass  # the worker closed or the forwarding step is ending
            finally:
                try:
                    worker.shutdown(socket.SHUT_WR)
                except OSError:
                    pass

        threading.Thread(target=send, daemon=True).start()
        # Slurm can hold back a partial stdout line until the step exits.
        while block := worker.recv(CHUNK):
            pending = memoryview(base64.b64encode(block) + b'\n')
            while pending:
                pending = pending[os.write(sys.stdout.fileno(), pending):]


def camera_input(path):
    parent = path.parent.lstat()
    if not path.is_absolute() or not stat.S_ISDIR(parent.st_mode) or parent.st_uid != os.getuid() or parent.st_mode & 0o077:
        raise ValueError('The camera socket must be in a private job directory')
    deadline = time.monotonic() + 60
    with socket.socket(socket.AF_UNIX) as camera:
        while True:
            try:
                info = path.lstat()
                if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid():
                    raise ValueError('Invalid camera socket')
                camera.connect(str(path))
                break
            except OSError as exc:
                if exc.errno not in (errno.ENOENT, errno.ECONNREFUSED) or time.monotonic() >= deadline:
                    raise OSError('Select the presenter camera preset before sending the camera feed') from exc
                time.sleep(0.25)
        try:
            while block := os.read(sys.stdin.fileno(), 65536):
                camera.sendall(block)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the operator left the camera preset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    endpoint = parser.add_mutually_exclusive_group(required=True)
    endpoint.add_argument('--port', type=int)
    endpoint.add_argument('--camera-socket', type=Path)
    args = parser.parse_args()
    if args.port is not None and not 1 <= args.port <= 65535:
        parser.error('port must be in 1..65535')
    try:
        if args.camera_socket:
            camera_input(args.camera_socket)
        else:
            forward(args.port)
    except BrokenPipeError:
        pass  # the local relay has detached
    except (OSError, ValueError) as exc:
        parser.exit(1, f'compositor forward: {exc}\n')


if __name__ == '__main__':
    main()
