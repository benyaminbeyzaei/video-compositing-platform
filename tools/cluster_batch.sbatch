#!/bin/bash
# The one GPU job of tools/cluster_batch.py (plan 034): submit with the helper from a copy made by its build command,
#   .ai/bin/cluster.sh submit <name> tools/cluster_batch.sbatch     (the helper adds partition, account, QOS, GPU type)
#SBATCH --job-name=vc-batch
#SBATCH --time=01:30:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --output=batch-%j.out
cd "$SLURM_SUBMIT_DIR/.."
source ~/vc/envs/prep/bin/activate  # keep in step with "setup" in runtimes.local.json (the per-run cluster runtime)
export HF_HOME=~/.cache/huggingface TORCH_HOME=~/.cache/torch
echo "node $(hostname)"; nvidia-smi -L
python tools/cluster_batch.py job
