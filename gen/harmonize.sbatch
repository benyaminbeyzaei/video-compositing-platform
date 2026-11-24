#!/bin/bash
# The GPU job of the generative pass (gen/README.md): the model's small test on five frames, then every input in both
# modes, into outputs/ of the run's copy (kept by later syncs). Sent and fetched by gen/job.sh. MODEL and PY are for the dry
# run with the fake helper (identity stand-in, local python); on the cluster the model runs in the apptainer image.
#SBATCH --job-name=p033-harmonize
#SBATCH --time=01:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --output=harmonize-%j.out
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/.."
H=~/vc/envs/harmonizer
export HARMONIZER_SRC=$H/code/src
echo "node $(hostname)"; nvidia-smi -L; nvidia-smi --query-gpu=driver_version --format=csv,noheader || true
${PY:-apptainer exec --nv $H/harmonizer.sif python} gen/harmonize.py data/out/p033-inputs outputs \
    --model "${MODEL:-harmonizer}" --test 5
