#!/bin/bash
# Provision the unpacked demo on a Linux host with access to GitHub and the package indexes.
set -euo pipefail
umask 077

usage() {
    echo 'Usage: bash compositor_bootstrap.sh WORKER [--cpu] [--python /path/to/python3.12]' >&2
    exit 2
}

if [[ $# -lt 1 ]]; then
    usage
fi
worker=$(cd -- "$1" && pwd)
shift
python=${VC_COMPOSITOR_PYTHON:-python3.12}
wheel=cu128
while (($#)); do
    case $1 in
        --cpu) wheel=cpu; shift ;;
        --python)
            if [[ $# -lt 2 || $2 == --* ]]; then
                usage
            fi
            python=$2
            shift 2
            ;;
        *) usage ;;
    esac
done

source=$worker/source
requirements=$worker/live/compositor-icf-requirements.txt
for file in "$worker/live/compositor_worker.py" "$worker/presets.json" "$requirements" \
    "$source/compositor/shared_heads.py" "$source/data/heads/camera/checkpoints/camera.pt" \
    "$source/data/heads/occlusion/checkpoints/expanded_occlusion.pt"; do
    if [[ ! -s $file ]]; then
        echo "Missing $file. Use the unpacked demo worker archive." >&2
        exit 1
    fi
done
for command in "$python" git curl sha256sum flock ffmpeg ffprobe; do
    if ! command -v "$command" > /dev/null; then
        echo "The compositor bootstrap needs $command." >&2
        exit 1
    fi
done
if ! "$python" -c 'import sys, venv; sys.exit(sys.version_info < (3, 12))'; then
    echo 'Use Python 3.12 or later with venv support.' >&2
    exit 1
fi

use_joint=$("$python" - "$worker" <<'PY'
import json
import sys
from pathlib import Path

worker = Path(sys.argv[1])
presets = json.loads((worker / 'presets.json').read_text())['presets']
source = worker / 'source'
joint = any(preset.get('pipeline') == 'joint' for preset in presets)
required = []
if any(preset.get('relight') is True and preset.get('pipeline', 'shared') == 'shared' for preset in presets):
    required += ['data/heads/depth_normals/checkpoints/union_8_plus_8_plus_1_720p.pt',
                 'data/heads/gbuffer_bc/checkpoints/rgb_jepa_720p.pt', 'data/heads/lighting/checkpoints/lighting.pt']
if joint:
    required += [
        'compositor/joint_demo.py',
        'data/heads/camera/checkpoints/fresh_192x2_720p.pt',
        'data/heads/occlusion/checkpoints/single_frame_visibility_calibration_720p.pt',
        'data/heads/lighting/checkpoints/jepa_sun_hdr_720p.pt',
        'data/heads/shared/checkpoints/separate_compositor_720p_1x1_icf_e15.pt',
        'data/heads/shared/checkpoints/shared_geometry_bc_dinov3_b_feature_only_720p.pt',
    ]
for relative in required:
    path = source / relative
    if not path.is_file() or not path.stat().st_size:
        sys.exit(f'Missing {path}. Use the required renderer and checkpoints for the selected presets.')
print(int(joint))
PY
)

exec 9>"$worker/.bootstrap.lock"
flock 9
probe=$source/data/vjepa21_probe
mkdir -p "$probe/src" "$probe/ckpt"
stage=$(mktemp -d "$probe/.bootstrap.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT

encoder_code=$probe/src/vjepa2
encoder_rev=204698b45b3712590f06245fbfba32d3be539812
if [[ -e $encoder_code || -L $encoder_code ]]; then
    if [[ ! -d $encoder_code/.git || $(git -C "$encoder_code" rev-parse HEAD) != "$encoder_rev" \
          || -n $(git -C "$encoder_code" status --porcelain --untracked-files=no) ]]; then
        echo "Expected a clean V-JEPA checkout at $encoder_rev. Move the existing $encoder_code aside and rerun." >&2
        exit 1
    fi
else
    git init -q "$stage/vjepa2"
    git -C "$stage/vjepa2" fetch -q --depth=1 https://github.com/facebookresearch/vjepa2.git "$encoder_rev"
    git -C "$stage/vjepa2" checkout -q --detach "$encoder_rev"
    mv -- "$stage/vjepa2" "$encoder_code"
fi

encoder_file=vjepa2_1_vitb_dist_vitG_384.pt
encoder_sha=848a77c33cc9e6649ed2119c9bea1e2c569bcdab9539ff3e7c02ccc2959ddf4d
checkpoint=$probe/ckpt/$encoder_file
valid_checkpoint() {
    local digest
    [[ -s $1 ]] || return 1
    digest=$(sha256sum < "$1") || return 1
    [[ ${digest%% *} == "$encoder_sha" ]]
}
if ! valid_checkpoint "$checkpoint"; then
    if [[ -n ${VC_COMPOSITOR_ENCODER_CHECKPOINT:-} ]]; then
        cp --reflink=auto -- "$VC_COMPOSITOR_ENCODER_CHECKPOINT" "$stage/$encoder_file"
    else
        curl --fail --silent --show-error --location --retry 3 --connect-timeout 20 \
            --proto '=https' --proto-redir '=https' \
            --output "$stage/$encoder_file" "https://dl.fbaipublicfiles.com/vjepa2/$encoder_file"
    fi
    if ! valid_checkpoint "$stage/$encoder_file"; then
        echo "Encoder checkpoint SHA-256 mismatch. Expected $encoder_sha." >&2
        exit 1
    fi
    mv -T -- "$stage/$encoder_file" "$checkpoint"
fi

venv=$worker/python
"$python" -m venv "$venv"
pip=("$venv/bin/python" -m pip --isolated --disable-pip-version-check)
cache=${VC_COMPOSITOR_PIP_CACHE_DIR:-${PIP_CACHE_DIR:-}}
if [[ -n $cache ]]; then
    pip+=(--cache-dir "$cache")
fi
"${pip[@]}" install --no-compile --only-binary=:all: --index-url "https://download.pytorch.org/whl/$wheel" "torch==2.10.0+$wheel"
"${pip[@]}" install --no-compile --only-binary=:all: --index-url https://pypi.org/simple -r "$requirements"
"${pip[@]}" check

if [[ $use_joint == 1 ]]; then
    "$venv/bin/python" -P - "$source/data/heads/shared/runs/dinov3_20261127/assets/vitb" <<'PY'
import hashlib
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import GatedRepoError, LocalTokenNotFoundError

repo = 'facebook/dinov3-vitb16-pretrain-lvd1689m'
revision = '5931719e67bbdb9737e363e781fb0c67687896bc'
hashes = {
    'config.json': '3c9cc418f4622fd6d5587fd142b6f3cba0ba6a69f67ced907d8b7f26118451ec',
    'model.safetensors': '9a21ac3df0c63839d62612dda6f454d816c25611cc7a52966ed5a5a94921dc8b',
}
destination = Path(sys.argv[1])
override = os.environ.get('VC_COMPOSITOR_DINO_MODEL_DIR')


def valid(path, expected):
    if not path.is_file():
        return False
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest() == expected


missing = {name: digest for name, digest in hashes.items() if not valid(destination / name, digest)}
if missing:
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.bootstrap-', dir=destination) as temp:
        for name, digest in missing.items():
            if override:
                source = Path(override) / name
                if not source.is_file():
                    sys.exit(f'Missing {source}. Supply both DINOv3 snapshot files.')
            else:
                try:
                    source = Path(hf_hub_download(repo, name, revision=revision, token=True))
                except (GatedRepoError, LocalTokenNotFoundError):
                    sys.exit(f'DINOv3 access is required for {repo}. Use an authorized Hugging Face login '
                             'or set VC_COMPOSITOR_DINO_MODEL_DIR to the pinned local snapshot.')
            staged = Path(temp) / name
            shutil.copyfile(source, staged)
            if not valid(staged, digest):
                sys.exit(f'DINOv3 SHA-256 mismatch for {source}. Expected {digest}.')
        for name in missing:
            (Path(temp) / name).replace(destination / name)
PY
fi

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$source:$encoder_code:$source/compositor/vjepa/shims" \
    "$venv/bin/python" -P - <<'PY'
import aiohttp
import cv2
import numpy
import torch
from PIL import Image
from app.vjepa_2_1.models import vision_transformer
from compositor import shared_heads, stream
PY

printf 'Compositor ready. Python: %s\n' "$venv/bin/python"
