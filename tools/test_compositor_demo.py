import asyncio
import shlex
from pathlib import PurePosixPath
from types import SimpleNamespace

import compositor_demo as demo


def test_worker_submission_has_its_own_wall_time_and_explicit_release_paths():
    cmd = demo.submit_command(['ssh', 'cluster-eb'], PurePosixPath('/home/team/a release'), 23)
    assert cmd[:2] == ['ssh', 'cluster-eb']
    invocation = shlex.split(cmd[2].removeprefix('umask 077; exec '))
    assert invocation[:5] == ['env', 'VC_COMPOSITOR_PYTHONPATH=/home/team/a release/python',
                             'VC_COMPOSITOR_BIN=/home/team/a release/source/data/media-tools/bin',
                             'VC_COMPOSITOR_LIMIT_SECONDS=1380', 'sbatch']
    assert '--time=23' in invocation
    assert '--partition=ICF-Free' in invocation
    assert invocation[-5:] == ['/home/team/a release/platform/live/compositor.sbatch',
                              '/home/team/a release/platform', '/home/team/a release/source',
                              '/home/team/a release/presets.json',
                              '/home/team/a release/platform/live/compositor_apptainer.sh']


def test_web_is_ready_before_worker_wait_and_can_outlive_it(monkeypatch):
    async def test():
        server_finished = asyncio.Event()
        worker_finished = asyncio.Event()
        actions = []

        class Web:
            returncode = None

            async def wait(self):
                await server_finished.wait()
                self.returncode = 0
                return 0

        class Response:
            async def wait_closed(self):
                pass

            def close(self):
                pass

        async def start_web(*args, **kwargs):
            actions.append('web starts')
            return Web()

        async def accept(*args):
            actions.append('web accepts connections')
            return None, Response()

        async def wait_for_icf(_):
            actions.append('worker is managed')
            worker_finished.set()

        monkeypatch.setattr(demo.asyncio, 'create_subprocess_exec', start_web)
        monkeypatch.setattr(demo.asyncio, 'open_connection', accept)
        monkeypatch.setattr(demo, 'serve_worker', wait_for_icf)
        launched = asyncio.create_task(demo.launch(SimpleNamespace(port=0)))
        await worker_finished.wait()
        assert actions == ['web starts', 'web accepts connections', 'worker is managed']
        assert not launched.done()
        server_finished.set()
        assert await launched == 0

    asyncio.run(asyncio.wait_for(test(), 5))
