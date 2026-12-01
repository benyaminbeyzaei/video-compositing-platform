#!/bin/bash
# Assemble the worker archive and separate Slurm template from this checkout.
set -euo pipefail
umask 077

if [[ $# -ne 1 ]]; then
    echo 'Usage: bash tools/package_icf_worker.sh OUTPUT_DIR' >&2
    exit 2
fi

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
demo=$root/icf_demo
dino_dir=encoders/dinov3-vitb16
dino_files=(config.json model.safetensors LICENSE.md)
lfs_pointer='version https://git-lfs.github.com/spec/v1'
for file in "${dino_files[@]}"; do
    relative=$dino_dir/$file
    path=$demo/$relative
    if [[ ! -f $path || ! -s $path || -L $path ]] ||
       cmp -s <(head -c "${#lfs_pointer}" "$path") <(printf '%s' "$lfs_pointer"); then
        echo "Missing or unhydrated DINOv3 file: $relative. Run git lfs pull from the platform checkout." >&2
        exit 1
    fi
    if ! awk -v name="$relative" '$2 == name && length($1) == 64 && $1 !~ /[^0-9a-f]/ { count++ }
        END { exit count != 1 }' "$demo/SHA256SUMS"; then
        echo "Missing or invalid SHA256SUMS entry for $relative." >&2
        exit 1
    fi
done
if command -v sha256sum > /dev/null; then
    (cd "$demo" && sha256sum -c SHA256SUMS)
else
    (cd "$demo" && shasum -a 256 -c SHA256SUMS)
fi
mkdir -p -- "$1"
output=$(cd -- "$1" && pwd)
stage=$(mktemp -d "$output/.compositor-package.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
worker=$stage/compositor-worker

mkdir -p "$worker"/{live,source,media}

worker_files=(compositor_worker.py compositor_runtime.py compositor_forward.py
    compositor_apptainer.sh compositor_bootstrap.sh compositor-icf-requirements.txt
    compositor-presets.example.json)
for file in "${worker_files[@]}"; do
    cp -p -- "$root/live/$file" "$worker/live/"
done
cp -- "$root/live/compositor-presets.example.json" "$worker/presets.json"
cp -- "$root/live/compositor.sbatch" "$stage/compositor.sbatch"

head_checkpoints=(camera/checkpoints/camera.pt occlusion/checkpoints/expanded_occlusion.pt
    depth_normals/checkpoints/union_8_plus_8_plus_1_720p.pt gbuffer_bc/checkpoints/rgb_jepa_720p.pt
    lighting/checkpoints/lighting.pt camera/checkpoints/fresh_192x2_720p.pt
    occlusion/checkpoints/single_frame_visibility_calibration_720p.pt
    lighting/checkpoints/jepa_sun_hdr_720p.pt shared/checkpoints/separate_compositor_720p_1x1_icf_e15.pt
    shared/checkpoints/shared_geometry_bc_dinov3_b_feature_only_720p.pt)
for checkpoint in "${head_checkpoints[@]}"; do
    target=$worker/source/data/heads/$checkpoint
    mkdir -p -- "${target%/*}"
    cp -- "$demo/assets/${checkpoint##*/}" "$target"
done
dino_target=$worker/source/data/heads/shared/runs/dinov3_20261127/assets/vitb
mkdir -p -- "$dino_target"
for file in "${dino_files[@]}"; do
    cp -- "$demo/$dino_dir/$file" "$dino_target/"
done

# Copy tracked source and media, excluding local build outputs and model caches.
git -C "$root" ls-files -z -- icf_demo/renderer/compositor icf_demo/renderer/collect icf_demo/renderer/diffuse \
    | tar -C "$root" -cf - --null -T - \
    | tar -C "$worker/source" --strip-components=2 -xf -
git -C "$root" ls-files -z -- icf_demo/media \
    | tar -C "$root" -cf - --null -T - \
    | tar -C "$worker/media" --strip-components=2 -xf -

required=(source/compositor/shared_heads.py source/compositor/joint_demo.py source/compositor/stream.py source/collect/common.py
    source/diffuse/__init__.py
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
