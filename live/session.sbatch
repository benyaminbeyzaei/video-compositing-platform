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
source ~/vc/envs/prep/bin/activate
export HF_HOME=~/.cache/huggingface TORCH_HOME=~/.cache/torch  # the model weights (normals_model), as tools/cluster_batch.sbatch
echo "node $(hostname)"; nvidia-smi -L
info=~/vc/live/$SLURM_JOB_ID
trap 'rm -rf "$info"' EXIT
python live/server.py --host 0.0.0.0 --info-dir "$info" --idle 600 --limit 7200 --background data/live/background  # the job's --time ends it first
