#!/bin/bash
# Choose --account, --partition, and --gres=gpu:<type>:1 in sbatch as needed.
# Arguments: WORKER SOURCE PRESETS PYTHON, or WORKER --fake PYTHON.
# WORKER is the unpacked worker package root. It contains live/compositor_worker.py.
# PYTHON can also be an executable wrapper that runs Python in a pinned container.
#SBATCH --job-name=vc-compositor
#SBATCH --time=00:30:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --no-requeue
set -euo pipefail
umask 077

worker_root=${1:?absolute worker package directory}
source_or_fake=${2:?absolute source release directory or --fake}
if [[ $source_or_fake == --fake ]]; then
    runner=${3:?absolute Python executable}
    mode=(--fake)
else
    presets=${3:?absolute preset JSON path}
    runner=${4:?absolute Python executable}
    if [[ $source_or_fake != /* || $presets != /* || ! -r $presets ]]; then
        echo 'Supply an absolute source release and a readable absolute preset file.' >&2
        exit 2
    fi
    mode=(--source-root "$source_or_fake" --presets "$presets" --device cuda)
fi
if [[ $worker_root != /* || ! -r $worker_root/live/compositor_worker.py || $runner != /* || ! -x $runner ]]; then
    echo 'Supply an absolute worker package and an executable Python command.' >&2
    exit 2
fi

state_root=$HOME/vc/live-compositor
mkdir -p -m 700 "$state_root"
if [[ -L $state_root || ! -O $state_root || $(stat -c %a "$state_root") != 700 ]]; then
    echo "Compositor session directory must be private and owned by you: $state_root" >&2
    exit 2
fi
info=$state_root/${SLURM_JOB_ID:?submit this script with sbatch}
mkdir -m 700 "$info"
camera_dir=
cleanup() {
    if [[ -n $camera_dir ]]; then
        rm -f -- "$camera_dir/camera.sock"
        rmdir -- "$camera_dir" || true
    fi
    rm -f -- "$info/token" "$info/info.json" "$info/info.json.tmp" "$info/camera_socket" "$info/worker.lock"
    rmdir -- "$info" || true
}
trap cleanup EXIT
if [[ $source_or_fake != --fake ]]; then
    if ! camera_dir=$(mktemp -d /tmp/vc-camera.XXXXXXXX); then
        echo 'Cannot create the private camera directory in /tmp. Check the compute node scratch space and inodes.' >&2
        exit 1
    fi
    mode+=(--camera-socket "$camera_dir/camera.sock")
    printf '%s\n' "$camera_dir/camera.sock" > "$info/camera_socket"
fi

export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
limit=${VC_COMPOSITOR_LIMIT_SECONDS:-1800}
if [[ ! $limit =~ ^[1-9][0-9]*$ ]]; then
    echo 'VC_COMPOSITOR_LIMIT_SECONDS must be a positive integer.' >&2
    exit 2
fi
cd "$worker_root"
"$runner" -u "$worker_root/live/compositor_worker.py" "${mode[@]}" --info-dir "$info" --limit "$limit" &
worker=$!
trap 'kill -TERM "$worker" 2>/dev/null || true; wait "$worker" || true; exit 143' INT TERM
wait "$worker"
