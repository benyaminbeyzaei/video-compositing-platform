"""Local binary transport tests with the same node-side bridge used by Slurm."""

import asyncio
import os
import shlex
import subprocess
import sys
from pathlib import Path, PurePosixPath

import pytest

from icf_compositor import Forwarder, forward_command, worker_details

BRIDGE = Path(__file__).resolve().parents[1] / 'live' / 'compositor_forward.py'


def test_slurm_forward_is_one_cpu_step_with_quoted_arguments():
    command = forward_command(['ssh', 'cluster-eb'], '129', PurePosixPath('/my release'), '--port', '4567')
    assert command[:2] == ['ssh', 'cluster-eb']
    assert shlex.split(command[2]) == [
        'exec', 'srun', '--jobid=129', '--overlap', '--exact', '--nodes=1', '--ntasks=1', '--cpus-per-task=1',
        '--gres=none', 'python3', '-I', '/my release/live/compositor_forward.py', '--port', '4567',
    ]


def test_forwarder_round_trip_is_binary_safe():
    async def echo(reader, writer):
        while payload := await reader.read(65536):
            writer.write(payload)
            await writer.drain()
        writer.close()
        await writer.wait_closed()

    async def run():
        async with await asyncio.start_server(echo, '127.0.0.1', 0) as server:
            port = server.sockets[0].getsockname()[1]
            forwarder = Forwarder([sys.executable, '-I', str(BRIDGE), '--port', str(port)])
            try:
                async with await asyncio.start_server(forwarder.connect, '127.0.0.1', 0) as relay:
                    endpoint = relay.sockets[0].getsockname()[1]
                    reader, writer = await asyncio.open_connection('127.0.0.1', endpoint)
                    try:
                        payload = bytes(range(256)) * 640
                        writer.write(payload)
                        await writer.drain()
                        writer.write_eof()
                        assert await reader.read() == payload
                    finally:
                        writer.close()
                        await writer.wait_closed()
            finally:
                await forwarder.close()
            assert not forwarder.clients

    asyncio.run(asyncio.wait_for(run(), timeout=10))


def test_camera_bridge_requires_private_unix_socket(tmp_path):
    async def run():
        path = tmp_path / 'camera.sock'
        got = asyncio.get_running_loop().create_future()

        async def accept(reader, writer):
            got.set_result(await reader.read())
            writer.close()
            await writer.wait_closed()

        async with await asyncio.start_unix_server(accept, path) as server:
            argv = [sys.executable, '-I', str(BRIDGE), '--camera-socket', str(path)]
            os.chmod(tmp_path, 0o755)
            denied = await asyncio.create_subprocess_exec(*argv, stdin=asyncio.subprocess.PIPE,
                                                         stderr=asyncio.subprocess.PIPE)
            _, error = await denied.communicate(b'')
            assert denied.returncode == 1 and b'private job directory' in error
            os.chmod(tmp_path, 0o700)
            approved = await asyncio.create_subprocess_exec(*argv, stdin=asyncio.subprocess.PIPE)
            payload = bytes(range(256)) * 200
            await approved.communicate(payload)
            assert approved.returncode == 0 and await got == payload

    asyncio.run(asyncio.wait_for(run(), timeout=10))


@pytest.mark.parametrize('directory', ['/tmp', '/dev/shm', '/var/tmp'])
def test_camera_socket_record_allows_only_the_template_directories(monkeypatch, directory):
    path = f'{directory}/vc-camera.Abcd1234/camera.sock'
    monkeypatch.setattr(subprocess, 'run', lambda *args, **kwargs: subprocess.CompletedProcess(
        args[0], 0, stdout=f'{path}\n'.encode()))

    if directory == '/var/tmp':
        with pytest.raises(RuntimeError, match='Invalid compositor camera socket record'):
            worker_details(['ssh', 'cluster-eb'], '129', camera=True)
    else:
        assert worker_details(['ssh', 'cluster-eb'], '129', camera=True) == path
