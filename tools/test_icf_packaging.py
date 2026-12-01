"""Verify the relocatable ICF release layout without running Slurm or downloading weights."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DINO = 'source/data/heads/shared/runs/dinov3_20261127/assets/vitb/'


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
            'source/compositor/joint_demo.py', 'source/compositor/lighting_sun.py',
            'source/diffuse/__init__.py',
        }
        with archive.extractfile(prefix + 'presets.json') as file:
            presets = json.load(file)
        assert all(scene['relight'] is True and scene['pipeline'] == 'joint' for scene in presets['presets'])
        for relative in ('camera/checkpoints/camera.pt',
                         'occlusion/checkpoints/expanded_occlusion.pt',
                         'depth_normals/checkpoints/union_8_plus_8_plus_1_720p.pt',
                         'gbuffer_bc/checkpoints/rgb_jepa_720p.pt', 'lighting/checkpoints/lighting.pt',
                         'camera/checkpoints/fresh_192x2_720p.pt',
                         'occlusion/checkpoints/single_frame_visibility_calibration_720p.pt',
                         'lighting/checkpoints/jepa_sun_hdr_720p.pt',
                         'shared/checkpoints/separate_compositor_720p_1x1_icf_e15.pt',
                         'shared/checkpoints/shared_geometry_bc_dinov3_b_feature_only_720p.pt'):
            archived = archive.getmember(prefix + 'source/data/heads/' + relative)
            assert archived.isfile()
            with archive.extractfile(archived) as file, (ROOT / 'icf_demo/assets' / Path(relative).name).open('rb') as source:
                assert hashlib.file_digest(file, 'sha256').digest() == hashlib.file_digest(source, 'sha256').digest()
        for name in ('config.json', 'model.safetensors', 'LICENSE.md'):
            archived = archive.getmember(prefix + DINO + name)
            assert archived.isfile()
            with archive.extractfile(archived) as file, (ROOT / 'icf_demo/encoders/dinov3-vitb16' / name).open('rb') as source:
                assert hashlib.file_digest(file, 'sha256').digest() == hashlib.file_digest(source, 'sha256').digest()
        required.update(actor['object'] for actor in presets['actors'])
        required.update(actor['alpha'] for actor in presets['actors'] if 'alpha' in actor)
        required.update(scene['background'] for scene in presets['presets'] if scene['background'].startswith('media/'))
        required.update(scene['camera_track'] for scene in presets['presets'] if 'camera_track' in scene)
        assert required <= {name.removeprefix(prefix) for name in names}
        assert prefix + 'live/compositor.sbatch' not in names
        assert not any('/vjepa21_probe/' in name or name.endswith('/.git') for name in names)


@pytest.mark.parametrize('with_pointer', [False, True])
def test_packager_requires_hydrated_dino_weights(tmp_path, with_pointer):
    script = tmp_path / 'tools/package_icf_worker.sh'
    script.parent.mkdir()
    shutil.copyfile(ROOT / 'tools/package_icf_worker.sh', script)
    dino = tmp_path / 'icf_demo/encoders/dinov3-vitb16'
    dino.mkdir(parents=True)
    config = b'{}'
    (dino / 'config.json').write_bytes(config)
    (tmp_path / 'icf_demo/SHA256SUMS').write_text(
        f"{hashlib.sha256(config).hexdigest()}  encoders/dinov3-vitb16/config.json\n")
    if with_pointer:
        (dino / 'model.safetensors').write_text(
            'version https://git-lfs.github.com/spec/v1\n'
            'oid sha256:9a21ac3df0c63839d62612dda6f454d816c25611cc7a52966ed5a5a94921dc8b\n'
            'size 342662192\n'
        )
    output = tmp_path / 'output'
    result = subprocess.run(['bash', script, output], capture_output=True, text=True)
    assert result.returncode != 0
    assert 'model.safetensors' in result.stderr and 'git lfs pull' in result.stderr
    assert not output.exists()


def test_bootstrap_explains_how_to_restore_missing_joint_snapshot(tmp_path):
    if any(shutil.which(command) is None for command in ('git', 'curl', 'sha256sum', 'flock', 'ffmpeg', 'ffprobe')):
        pytest.skip('The bootstrap command-line tools are required')
    worker = tmp_path / 'worker'
    for relative in (
        'live/compositor_worker.py', 'live/compositor-icf-requirements.txt',
        'source/compositor/shared_heads.py', 'source/compositor/joint_demo.py',
        'source/data/heads/camera/checkpoints/camera.pt',
        'source/data/heads/camera/checkpoints/fresh_192x2_720p.pt',
        'source/data/heads/occlusion/checkpoints/expanded_occlusion.pt',
        'source/data/heads/occlusion/checkpoints/single_frame_visibility_calibration_720p.pt',
        'source/data/heads/lighting/checkpoints/jepa_sun_hdr_720p.pt',
        'source/data/heads/shared/checkpoints/separate_compositor_720p_1x1_icf_e15.pt',
        'source/data/heads/shared/checkpoints/shared_geometry_bc_dinov3_b_feature_only_720p.pt',
    ):
        target = worker / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text('placeholder')
    (worker / 'presets.json').write_text('{"presets": [{"pipeline": "joint", "relight": true}]}')
    env = dict(os.environ, VC_COMPOSITOR_DINO_MODEL_DIR='')
    result = subprocess.run(['bash', ROOT / 'live/compositor_bootstrap.sh', worker, '--python', sys.executable],
                            env=env, capture_output=True, text=True, timeout=10)
    assert result.returncode != 0
    assert 'git lfs pull' in result.stderr and 'VC_COMPOSITOR_DINO_MODEL_DIR' in result.stderr
    assert not (worker / 'source/data/vjepa21_probe').exists()
    assert not (worker / 'python').exists()


def test_batch_exits_when_compute_node_scratch_is_full(tmp_path):
    scratch = tmp_path / 'bin'
    scratch.mkdir()
    mktemp = scratch / 'mktemp'
    mktemp.write_text('#!/bin/sh\nprintf "%s\\n" "$*" >&2\necho "No space left on device" >&2\nexit 1\n')
    mktemp.chmod(0o700)
    worker = tmp_path / 'worker'
    (worker / 'live').mkdir(parents=True)
    (worker / 'live/compositor_worker.py').touch()
    presets = worker / 'presets.json'
    presets.touch()
    env = dict(os.environ, HOME=str(tmp_path), SLURM_JOB_ID='42', PATH=f'{scratch}:{os.environ["PATH"]}')

    result = subprocess.run(['bash', ROOT / 'live/compositor.sbatch', worker, worker, presets, '/bin/true'],
                            env=env, capture_output=True, text=True)

    assert result.returncode == 1
    assert result.stderr.splitlines() == [
        '-d /tmp/vc-camera.XXXXXXXX',
        'No space left on device',
        'Cannot create the private camera directory in /tmp. Check the compute node scratch space and inodes.',
    ]
    assert not (tmp_path / 'vc/live-compositor/42').exists()
