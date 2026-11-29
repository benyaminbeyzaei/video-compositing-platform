#!/bin/bash
# Assemble the worker archive and separate Slurm template from this checkout.
set -euo pipefail
umask 077

if [[ $# -ne 1 ]]; then
    echo 'Usage: bash tools/package_icf_worker.sh OUTPUT_DIR' >&2
    exit 2
fi

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if command -v sha256sum > /dev/null; then
    (cd "$root/icf_demo" && sha256sum -c SHA256SUMS)
else
    (cd "$root/icf_demo" && shasum -a 256 -c SHA256SUMS)
fi
mkdir -p -- "$1"
output=$(cd -- "$1" && pwd)
stage=$(mktemp -d "$output/.compositor-package.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
worker=$stage/compositor-worker

mkdir -p "$worker"/{live,source,media} \
    "$worker/source/data/heads/camera/checkpoints" \
    "$worker/source/data/heads/occlusion/checkpoints"

worker_files=(compositor_worker.py compositor_runtime.py compositor_forward.py
    compositor_apptainer.sh compositor_bootstrap.sh compositor-icf-requirements.txt
    compositor-presets.example.json)
for file in "${worker_files[@]}"; do
    cp -p -- "$root/live/$file" "$worker/live/"
done
cp -- "$root/live/compositor-presets.example.json" "$worker/presets.json"
cp -- "$root/live/compositor.sbatch" "$stage/compositor.sbatch"
cp -- "$root/icf_demo/assets/camera.pt" "$worker/source/data/heads/camera/checkpoints/camera.pt"
cp -- "$root/icf_demo/assets/expanded_occlusion.pt" \
    "$worker/source/data/heads/occlusion/checkpoints/expanded_occlusion.pt"

# Copy tracked source and media, excluding local build outputs and model caches.
git -C "$root" ls-files -z -- icf_demo/renderer/compositor icf_demo/renderer/collect icf_demo/renderer/diffuse \
    | tar -C "$root" -cf - --null -T - \
    | tar -C "$worker/source" --strip-components=2 -xf -
git -C "$root" ls-files -z -- icf_demo/media \
    | tar -C "$root" -cf - --null -T - \
    | tar -C "$worker/media" --strip-components=2 -xf -

required=(source/compositor/shared_heads.py source/compositor/stream.py source/collect/common.py
    source/diffuse/__init__.py source/data/heads/camera/checkpoints/camera.pt
    source/data/heads/occlusion/checkpoints/expanded_occlusion.pt
    media/bg_unseen_town02.mp4 media/moving-background.mp4 media/camera_track.json
    media/fg_walker.mp4 media/fg_walker_mask.mkv media/fg_bin.mp4 media/fg_bin_mask.mkv)
for file in "${required[@]}"; do
    if [[ ! -s $worker/$file ]]; then
        echo "Missing required bundle file: $file. Check that the demo assets and renderer are tracked." >&2
        exit 1
    fi
done

tar -C "$stage" -czf "$stage/compositor-worker.tar.gz" compositor-worker
mv -- "$stage/compositor-worker.tar.gz" "$stage/compositor.sbatch" "$output/"
printf '%s\n' "$output/compositor-worker.tar.gz" "$output/compositor.sbatch"
