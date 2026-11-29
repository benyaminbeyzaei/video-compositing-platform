"""Verify the relocatable ICF release layout without running Slurm or downloading weights."""

import json
import subprocess
import tarfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_worker_archive_contains_the_demo_runtime_and_configured_media(tmp_path):
    output = tmp_path / 'demo artifacts'
    subprocess.run(['bash', ROOT / 'tools/package_icf_worker.sh', output], cwd=tmp_path, check=True)
    assert (output / 'compositor.sbatch').read_bytes() == (ROOT / 'live/compositor.sbatch').read_bytes()

    prefix = 'compositor-worker/'
    with tarfile.open(output / 'compositor-worker.tar.gz', 'r:gz') as archive:
        names = set(archive.getnames())
        required = {
            'live/compositor_worker.py', 'live/compositor_forward.py', 'live/compositor_bootstrap.sh',
            'source/compositor/stream.py', 'source/compositor/vjepa/vj_load.py', 'source/collect/common.py',
            'source/diffuse/__init__.py', 'source/data/heads/camera/checkpoints/camera.pt',
            'source/data/heads/occlusion/checkpoints/expanded_occlusion.pt',
        }
        with archive.extractfile(prefix + 'presets.json') as file:
            presets = json.load(file)
        required.update(actor['object'] for actor in presets['actors'])
        required.update(actor['alpha'] for actor in presets['actors'] if 'alpha' in actor)
        required.update(scene['background'] for scene in presets['presets'] if scene['background'].startswith('media/'))
        required.update(scene['camera_track'] for scene in presets['presets'] if 'camera_track' in scene)
        assert required <= {name.removeprefix(prefix) for name in names}
        assert prefix + 'live/compositor.sbatch' not in names
        assert not any('/vjepa21_probe/' in name or name.endswith('/.git') for name in names)
