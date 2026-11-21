#!/usr/bin/env bash
# Makes the Python environment the cluster runtime's jobs activate (prep/README.md, Runtimes), and downloads the model
# weights into the shared caches, since GPU nodes may have no internet. Run it on the cluster's head node (it has
# internet; installing and downloading are light work there), from a synced copy of this repository:
#   bash tools/cluster_env.sh [env folder, default ~/vc/envs/prep]
# Then name the env in runtimes.local.json: "setup": "source <env>/bin/activate && export HF_HOME=... TORCH_HOME=...".
set -euo pipefail
cd "$(dirname "$0")/.."
ENV="${1:-$HOME/vc/envs/prep}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" TORCH_HOME="${TORCH_HOME:-$HOME/.cache/torch}"

"${PYTHON:-/usr/bin/python3.12}" -m venv "$ENV"  # the cluster's default python3 is 3.14, newer than torch 2.8's wheels
"$ENV/bin/pip" install --upgrade pip
# prep/requirements.txt pins the CPU builds of torch from PyTorch's CPU index. Here the same versions come from PyPI,
# whose Linux wheels carry CUDA, and onnxruntime is left out for onnxruntime-gpu (prep/requirements-cluster.txt).
sed -e '/^--/d' -e 's/+cpu//' -e '/^onnxruntime==/d' prep/requirements.txt > "$ENV/requirements-gpu.txt"
"$ENV/bin/pip" install -r "$ENV/requirements-gpu.txt" -r prep/requirements-cluster.txt
"$ENV/bin/python" -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"

# Weights (sizes and licences: prep/README.md, Cluster methods). hf comes with huggingface-hub.
hf() { "$ENV/bin/hf" download "$@" > /dev/null; }
hf apple/DepthPro-hf
hf depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf
hf depth-anything/Depth-Anything-V2-Large-hf
hf depth-anything/Depth-Anything-V2-Small-hf
hf onnx-community/BiRefNet-ONNX onnx/model.onnx
hf Ruicheng/moge-2-vitl model.pt
# Depth Pro 2's presets load from Apple's CDN into $TORCH_HOME/hub/checkpoints (depth_pro_2/model.py, resolve_checkpoint),
# not from the Hub repos its model card names: the large model (1.3 GB) and the field-of-view estimator.
mkdir -p "$TORCH_HOME/hub/checkpoints"
for f in depthpro2-l-tegstu7fim.pt depthpro2-fov-ew55zg4kq7.pt; do
    [ -e "$TORCH_HOME/hub/checkpoints/$f" ] || curl -fL -o "$TORCH_HOME/hub/checkpoints/$f" \
        "https://ml-site.cdn-apple.com/models/depth-pro-2/$f"
done
# GeoCalib downloads its weights with torch.hub into $TORCH_HOME/hub/geocalib/<weights>.tar (geocalib/extractor.py)
mkdir -p "$TORCH_HOME/hub/geocalib"
[ -e "$TORCH_HOME/hub/geocalib/pinhole.tar" ] || curl -fL -o "$TORCH_HOME/hub/geocalib/pinhole.tar" \
    https://github.com/cvg/GeoCalib/releases/download/v1.0/geocalib-pinhole.tar
echo "environment $ENV ready; weights in $HF_HOME and $TORCH_HOME"
