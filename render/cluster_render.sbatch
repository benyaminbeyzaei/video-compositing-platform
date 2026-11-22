#!/bin/bash
# Renders the three moving_v1.py clips on one cluster GPU (plan 038). From the laptop:
#   .ai/bin/cluster.sh sync <name>; rsync data/assets to vc/runs/<name>/data/assets
#   .ai/bin/cluster.sh submit <name> render/cluster_render.sbatch
# Needs Blender 5.3 unpacked in ~/vc/tools (the cluster's own is 4.0). A test frame of each clip first; the job stops
# if one is black or the GPU was not used. Output: outputs/<clip>.tar in the run folder.
#SBATCH --job-name=vc-render
#SBATCH --time=01:30:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --output=render-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR/.."
BL=~/vc/tools/blender-5.3.0-linux-x64/blender
export RENDER_DEVICE=OPTIX
S=/disk/scratch/$USER/$SLURM_JOB_ID
mkdir -p "$S" outputs
echo "node $(hostname)"; nvidia-smi -L
declare -A NAME=([movers]=park-movers-v1 [dolly]=park-dolly-v1 [pullback]=park-pullback-v1)

for k in movers dolly pullback; do
  log=$($BL -b -P render/moving_v1.py -- --scene $k --out "$S/test/$k" --only reference --frame-list 75 2>&1)
  echo "$log" | grep -E "render device|rendered|Error" || true
  echo "$log" | grep -q "render device:.*L40S" || { echo "TEST $k: the GPU was not used"; exit 1; }
  $BL -b --python-expr "import bpy, numpy as np, sys
rgb = np.array(bpy.data.images.load('$S/test/$k/reference/0075.png').pixels[:]).reshape(-1, 4)[:, :3]  # alpha is 1
print('TEST $k mean', round(float(rgb.mean()), 3)); sys.exit(0 if rgb.mean() > 0.1 else 1)" 2>&1 | grep TEST
done
cp -r "$S/test" outputs/test-$SLURM_JOB_ID

pids=()
for k in movers dolly pullback; do  # three Blenders share the GPU: scene updates between frames are CPU work
  $BL -b -P render/moving_v1.py -- --scene $k --out "$S/${NAME[$k]}" > "outputs/$k-$SLURM_JOB_ID.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait $p; done
for k in movers dolly pullback; do
  tar cf "outputs/${NAME[$k]}.tar" -C "$S" "${NAME[$k]}"
done
rm -rf "$S"
echo "done $(date)"
