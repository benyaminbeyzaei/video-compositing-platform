#!/bin/bash
# Python command for compositor.sbatch using the team's ICF PyTorch image.
set -euo pipefail

image=${VC_COMPOSITOR_IMAGE:-$HOME/vc/assets/joint_lora/pytorch-2.10.0-cu128.sif}
if [[ ! -r $image ]]; then
    echo "Can't read the compositor container: $image" >&2
    exit 2
fi
args=()
if [[ -n ${VC_COMPOSITOR_BIND:-} ]]; then
    args+=(--bind "$VC_COMPOSITOR_BIND")
fi
if [[ -n ${VC_COMPOSITOR_PYTHONPATH:-} ]]; then
    export APPTAINERENV_PYTHONPATH=$VC_COMPOSITOR_PYTHONPATH
fi
if [[ -n ${VC_COMPOSITOR_BIN:-} ]]; then
    export APPTAINERENV_PREPEND_PATH=$VC_COMPOSITOR_BIN
fi
if [[ ${VC_COMPOSITOR_CONTAINER_GPU:-1} == 1 ]]; then
    args+=(--nv)
fi
exec apptainer exec "${args[@]}" "$image" python "$@"
