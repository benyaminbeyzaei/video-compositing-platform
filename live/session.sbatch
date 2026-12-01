#!/bin/bash
# The live session's job (tools/live_session.py start submits it with the helper, which adds partition, account, QOS and
# GPU type, and --time from --minutes). live/server.py exits after 10 minutes without a browser. Never requeued: a job bumped
# on the free tier ends instead of restarting with nobody connected.
#SBATCH --job-name=vc-live
#SBATCH --time=00:30:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --no-requeue
#SBATCH --output=live-%j.out
cd "$SLURM_SUBMIT_DIR/.."
source live/env.sh  # the "setup" line of runtimes.local.json: the Python environment and the model caches
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface} TORCH_HOME=${TORCH_HOME:-$HOME/.cache/torch}
mkdir -p data && ln -sfn "$(cd ../.. && pwd)/models" data/models  # the models tools/setup.py --cluster put on the cluster
echo "node $(hostname)"; nvidia-smi -L
info="$(cd ../.. && pwd)/live/$SLURM_JOB_ID"
trap 'rm -rf "$info"' EXIT
python live/server.py --host 0.0.0.0 --info-dir "$info" --idle 600 --limit 7200 --background data/live/background  # the job's --time ends it first
