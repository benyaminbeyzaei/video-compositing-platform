#!/bin/bash
# One-time set-up of DiffusionHarmonizer on the cluster's head node (gen/README.md): the repository at a fixed commit,
# the apptainer image, and the weights. Run there from the run's copy:  bash gen/setup_cluster.sh
# The base model nvidia/Cosmos-Predict2-0.6B-Text2Image is gated: it needs `hf auth login` once with a token whose
# account has accepted its licence on huggingface.co. Re-running skips what exists.
set -euo pipefail
H=~/vc/envs/harmonizer
HF=~/vc/envs/prep/bin/hf  # the Hugging Face CLI of plan 034's environment
mkdir -p $H
[ -d $H/code ] || git clone https://github.com/NVIDIA/harmonizer.git $H/code
git -C $H/code checkout -q 826c1998796e024bc82c9843b3ec515c50737573
if [ ! -f $H/harmonizer.sif ]; then
    export APPTAINER_TMPDIR=/tmp/$USER-apptainer APPTAINER_CACHEDIR=/tmp/$USER-apptainer/cache
    mkdir -p $APPTAINER_CACHEDIR
    cp "$(dirname "$0")/harmonizer.def" $H/
    (cd $H && apptainer build --fakeroot harmonizer.sif harmonizer.def)
    rm -rf /tmp/$USER-apptainer
fi
$HF download nvidia/Harmonizer diffusion_harmonizer.pkl --local-dir $H/code/models
$HF download nvidia/Cosmos-Predict2-0.6B-Text2Image model.pt tokenizer/tokenizer.pth \
    --local-dir $H/code/src/checkpoints/nvidia/Cosmos-Predict2-0.6B-Text2Image
du -sh $H/harmonizer.sif $H/code/models $H/code/src/checkpoints
