"""Connect the platform to a running compositor through a local port.

    python tools/compositor_session.py attach --port PORT [--token-file FILE]
    python tools/compositor_session.py status
    python tools/compositor_session.py detach

With no token file, attach reads the worker token from stdin. The operator
manages the worker and any SSH forwarding separately.
"""

import argparse
import fcntl
import hashlib
import http.client
import json
import os
import re
import stat
import sys
import tempfile
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATE_ENV = 'VIDEO_COMPOSITING_STATE_DIR'
TOKEN_PATTERN = re.compile(r'[A-Za-z0-9_-]{24,128}')
PROTOCOL = 1


@dataclass(frozen=True)
class Attachment:
    port: int
    token: str = field(repr=False)
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex)

    def __post_init__(self):
        if type(self.port) is not int or not 1 <= self.port <= 65535:
            raise ValueError('expected a port from 1 to 65535')
        if not isinstance(self.token, str) or not TOKEN_PATTERN.fullmatch(self.token):
            raise ValueError('invalid compositor token')
        if not isinstance(self.session_id, str) or not re.fullmatch(r'[0-9a-f]{32}', self.session_id):
            raise ValueError('invalid compositor attachment ID')

    @property
    def headers(self):
        return {'Authorization': f'Bearer {self.token}'}


def state_file():
    configured = os.environ.get(STATE_ENV)
    if configured:
        directory = Path(configured).expanduser().resolve()
    else:
        runtime = Path(os.environ.get('XDG_RUNTIME_DIR') or Path.home() / '.local' / 'state')
        suffix = hashlib.sha256(os.fsencode(ROOT)).hexdigest()[:16]
        directory = (runtime / 'video-compositing-platform' / suffix).resolve()
    if directory.is_relative_to(ROOT) or directory.is_relative_to((ROOT / 'data').resolve()):
        raise ValueError(f'{STATE_ENV} must be outside the checkout and its shared data directory')
    if directory.exists():
        info = directory.stat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError('the compositor state directory must be private to this user (mode 0700)')
    return directory / 'compositor.json'


def read_private(path, limit):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, encoding='ascii') as f:
        info = os.fstat(f.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError('compositor credential files must be private regular files owned by this user (mode 0600)')
        return f.read(limit)


def read():
    try:
        data = json.loads(read_private(state_file(), 1024))
    except FileNotFoundError:
        return None
    if not isinstance(data, dict) or data.keys() != {'port', 'token', 'session_id'}:
        raise ValueError('invalid compositor state file')
    return Attachment(**data)


def health(attachment):
    connection = http.client.HTTPConnection('127.0.0.1', attachment.port, timeout=10)
    try:
        connection.request('GET', '/health', headers=attachment.headers)
        response = connection.getresponse()
        if response.status != 200:
            return False
        info = json.loads(response.read(4096))
        return isinstance(info, dict) and info.get('protocol') == PROTOCOL and info.get('state') == 'ready'
    except (OSError, http.client.HTTPException, ValueError):
        return False
    finally:
        connection.close()


@contextmanager
def lock_state():
    path = state_file()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = state_file()
    fd = os.open(path.with_suffix('.lock'), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield path
    finally:
        os.close(fd)


def attach(attachment):
    if not health(attachment):
        raise ValueError('the compositor worker did not authenticate or is out of reach on that local port')
    with lock_state() as path:
        with tempfile.NamedTemporaryFile(mode='w', encoding='ascii', dir=path.parent, delete=False) as staged:
            try:
                json.dump({'port': attachment.port, 'token': attachment.token, 'session_id': attachment.session_id}, staged)
                staged.close()
                os.replace(staged.name, path)
            finally:
                Path(staged.name).unlink(missing_ok=True)


def detach(expected=None):
    """Remove the attachment, or only remove the one owned by this tunnel session."""
    with lock_state() as path:
        if expected is None or read() == expected:
            path.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest='command', required=True)
    connect = commands.add_parser('attach')
    connect.add_argument('--port', type=int, required=True, help='local port of the worker or SSH forward')
    connect.add_argument('--token-file', type=Path, help='private per-job token file (default: stdin)')
    commands.add_parser('status')
    commands.add_parser('detach')
    args = parser.parse_args(argv)
    try:
        if args.command == 'attach':
            token = read_private(args.token_file, 130) if args.token_file else sys.stdin.read(130)
            attach(Attachment(args.port, token.strip()))
            print(f'Compositor attached on 127.0.0.1:{args.port}')
        elif args.command == 'detach':
            detach()
            print('Compositor detached')
        else:
            session = read()
            if session and health(session):
                print(f'Compositor connected on 127.0.0.1:{session.port}')
            else:
                print('Compositor unreachable' if session else 'Compositor detached')
                return 1
    except (OSError, ValueError) as e:
        parser.exit(1, f'{e}\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
