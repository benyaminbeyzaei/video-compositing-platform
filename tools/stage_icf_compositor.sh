#!/bin/bash
# Run on ICF against a freshly extracted source release. Link the tested heads
# in shared storage and stage host FFmpeg binaries for the PyTorch container.
set -euo pipefail
umask 077

source_root=$(realpath -e "${1:?absolute source release directory}")
if [[ ! -r $source_root/compositor/shared_heads.py || -e $source_root/data || -L $source_root/data ]]; then
    echo 'Use a fresh compositor source release with the shared-head runtime and no data directory.' >&2
    exit 2
fi

placement=$HOME/vc/experiments/temporal_icf_full_20261125/inputs/ready
encoder=$HOME/vc/experiments/geometry_union_20261124/inputs
printf '%s  %s\n' \
    24bd2af4800bdedc52c05d2295dce7ef9094d6c2eea56e376fbd044e4c00ca3e "$placement/camera.pt" \
    653607ecef9f07016bec137659de0641190db7aef98ffbcd522ba5ea5e0b87ed "$placement/occlusion.pt" \
    848a77c33cc9e6649ed2119c9bea1e2c569bcdab9539ff3e7c02ccc2959ddf4d "$encoder/encoder.pt" \
    4c80d0b7b2bf81709f0d4d7455acbaa2936eb21ebc36a032f2258d10b85c13f9 "$encoder/encoder_code.tar.gz" \
    | sha256sum --check

staging=$(mktemp -d "$source_root/.demo-data.XXXXXXXX")
trap 'rm -rf -- "$staging"' EXIT
mkdir -p "$staging"/{heads/{camera,occlusion}/checkpoints,vjepa21_probe/{src,ckpt},media-tools/{bin,exec,lib}}
ln -s "$(realpath "$placement/camera.pt")" "$staging/heads/camera/checkpoints/camera.pt"
ln -s "$(realpath "$placement/occlusion.pt")" "$staging/heads/occlusion/checkpoints/expanded_occlusion.pt"
ln -s "$(realpath "$encoder/encoder.pt")" "$staging/vjepa21_probe/ckpt/vjepa2_1_vitb_dist_vitG_384.pt"
tar -xzf "$encoder/encoder_code.tar.gz" -C "$staging/vjepa21_probe/src"

media=$staging/media-tools
executables=("$(command -v ffmpeg)" "$(command -v ffprobe)")
for executable in "${executables[@]}"; do
    cp -L -- "$executable" "$media/exec/"
done
cp -L /lib64/ld-linux-x86-64.so.2 "$media/lib/"
ldd "${executables[@]}" > "$media/libraries.txt"
if grep -F 'not found' "$media/libraries.txt"; then
    echo 'The ICF host FFmpeg tools have unresolved libraries.' >&2
    exit 2
fi
awk '$2 == "=>" && $3 ~ /^\// {print $1, $3}' "$media/libraries.txt" | sort -u | while read -r name library; do
    cp -L -- "$library" "$media/lib/$name"
done
cat > "$media/bin/ffmpeg" <<'SH'
#!/bin/sh
set -eu
root=$(CDPATH='' cd "$(dirname "$0")/.." && pwd)
exec "$root/lib/ld-linux-x86-64.so.2" --library-path "$root/lib" "$root/exec/${0##*/}" "$@"
SH
chmod 700 "$media/bin/ffmpeg"
ln -s ffmpeg "$media/bin/ffprobe"
"$media/bin/ffmpeg" -version > /dev/null
"$media/bin/ffprobe" -version > /dev/null
mv -T -- "$staging" "$source_root/data"
trap - EXIT
printf 'Staged compositor heads, encoder and media tools in %s/data\n' "$source_root"
