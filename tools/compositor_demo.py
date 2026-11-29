"""Start the local platform and an independently managed ICF compositor job."""

import argparse
import asyncio
import re
import shlex
import socket
import subprocess
import sys
from pathlib import Path, PurePosixPath

from icf_compositor import connect, ssh_options, worker_details

ROOT = Path(__file__).resolve().parent.parent
JOB_ID = re.compile(r'[1-9][0-9]{0,17}')
TERMINAL = {'BOOT_FAIL', 'CANCELLED', 'COMPLETED', 'DEADLINE', 'FAILED', 'NODE_FAIL', 'OUT_OF_MEMORY', 'PREEMPTED', 'TIMEOUT'}


def submit_command(ssh, release, minutes):
    platform = release / 'platform'
    source = release / 'source'
    live = platform / 'live'
    command = ['env', f'VC_COMPOSITOR_PYTHONPATH={release / "python"}',
               f'VC_COMPOSITOR_BIN={source / "data/media-tools/bin"}',
               f'VC_COMPOSITOR_LIMIT_SECONDS={minutes * 60}',
               'sbatch', '--parsable', '--partition=ICF-Free', '--account=research', '--qos=research',
               '--gres=gpu:nvidia_l40s:1', f'--time={minutes}', f'--output={release / "compositor-%j.log"}',
               str(live / 'compositor.sbatch'), str(platform), str(source), str(release / 'presets.json'),
               str(live / 'compositor_apptainer.sh')]
    return [*ssh, 'umask 077; exec ' + shlex.join(command)]


def submit_worker(ssh, release, minutes):
    result = subprocess.run(submit_command(ssh, release, minutes), capture_output=True, text=True, timeout=20)
    if result.returncode:
        raise RuntimeError(f'ICF rejected the compositor submission: {result.stderr.strip()}')
    job = result.stdout.strip().split(';', 1)[0]
    if not JOB_ID.fullmatch(job):
        raise RuntimeError('ICF did not return a numeric job ID. Check squeue before submitting again.')
    print(f'ICF worker job {job} submitted for {minutes} minutes. It runs independently of the webpage.', flush=True)
    return job


def job_state(ssh, job):
    result = subprocess.run([*ssh, shlex.join(['squeue', '-h', '-j', job, '-o', '%T'])],
                            capture_output=True, text=True, timeout=12)
    if result.returncode:
        raise RuntimeError(f'Could not query ICF job {job}: {result.stderr.strip()}')
    return result.stdout.strip()


async def wait_for_worker(ssh, job):
    previous = None
    while True:
        state = await asyncio.to_thread(job_state, ssh, job)
        if not state or state in TERMINAL:
            return False
        if state != previous:
            print(f'ICF job {job}: {state.lower()}', flush=True)
            previous = state
        if state == 'RUNNING':
            try:
                await asyncio.to_thread(worker_details, ssh, job)
            except RuntimeError as exc:
                if 'no readable endpoint yet' not in str(exc):
                    raise
            else:
                return True
        await asyncio.sleep(5)


async def serve_worker(args):
    try:
        ssh = await asyncio.to_thread(ssh_options, args.ssh_host, args.control_path)
        if args.job is None:
            args.job = await asyncio.to_thread(submit_worker, ssh, args.release, args.minutes)
            args.platform_root = args.release / 'platform'
        if not await wait_for_worker(ssh, args.job):
            print(f'ICF job {args.job} ended. The local webpage is still serving.', flush=True)
            return
        relay = asyncio.create_task(connect(args))
        try:
            while True:
                finished, _ = await asyncio.wait({relay}, timeout=10)
                if finished:
                    await relay
                    return
                state = await asyncio.to_thread(job_state, ssh, args.job)
                if not state or state in TERMINAL:
                    print(f'ICF job {args.job} ended. The local webpage is still serving.', flush=True)
                    return
        finally:
            relay.cancel()
            await asyncio.gather(relay, return_exceptions=True)
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
        print(f'{exc}\nThe local webpage is still serving.', file=sys.stderr, flush=True)


async def launch(args):
    with socket.socket() as check:
        check.bind(('127.0.0.1', args.port))  # avoid submitting an ICF job when the requested port is occupied
    web = await asyncio.create_subprocess_exec(sys.executable, str(ROOT / 'tools' / 'serve.py'),
                                               '--port', str(args.port), cwd=ROOT, start_new_session=True)
    worker = None
    try:
        for _ in range(100):
            if web.returncode is not None:
                raise RuntimeError('The local platform server exited before it was ready')
            try:
                _, writer = await asyncio.open_connection('127.0.0.1', args.port)
            except OSError:
                await asyncio.sleep(0.05)
            else:
                writer.close()
                await writer.wait_closed()
                break
        else:
            raise RuntimeError('The local platform server did not become ready')
        print(f'Open http://127.0.0.1:{args.port}/app/#stage/icf to connect when the worker is ready.', flush=True)
        worker = asyncio.create_task(serve_worker(args))
        return await web.wait()
    finally:
        if worker is not None:
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
        if web.returncode is None:
            try:
                web.terminate()
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(web.wait(), 5)
            except TimeoutError:
                try:
                    web.kill()
                except ProcessLookupError:
                    pass
                await web.wait()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    worker = parser.add_mutually_exclusive_group(required=True)
    worker.add_argument('--release', type=PurePosixPath, help='absolute path to a prepared ICF release to launch')
    worker.add_argument('--job', help='attach an existing ICF worker job instead of submitting one')
    parser.add_argument('--platform-root', type=PurePosixPath, help='absolute ICF platform path for --job')
    parser.add_argument('--minutes', type=int, default=30, help='time limit for a new worker job (default: 30)')
    parser.add_argument('--port', type=int, default=8000, help='localhost port for the webpage (default: 8000)')
    parser.add_argument('--ssh-host', default='cluster-eb', help='configured SSH alias with an open master')
    parser.add_argument('--control-path', default=str(Path.home() / '.ssh/cm-icf-%r@%h'))
    args = parser.parse_args(argv)
    if args.release and (not args.release.is_absolute() or args.platform_root):
        parser.error('--release needs an absolute path and supplies its own platform root')
    if args.job and (not JOB_ID.fullmatch(args.job) or not args.platform_root or not args.platform_root.is_absolute()):
        parser.error('--job needs a numeric ID and an absolute --platform-root')
    if not 1 <= args.port <= 65535 or not 1 <= args.minutes <= 120:
        parser.error('port must be 1..65535 and minutes must be 1..120')
    try:
        return asyncio.run(launch(args))
    except KeyboardInterrupt:
        return 0
    except (OSError, RuntimeError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    sys.exit(main())
