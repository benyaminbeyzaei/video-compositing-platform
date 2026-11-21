#!/usr/bin/env bash
# A fake cluster helper for tests (prep/README.md, Runtimes): the four commands a helper offers, on this machine.
# The "cluster" is the folder $FAKE_CLUSTER (default /tmp/fake-cluster); submit runs the job script with bash, on the CPU.
#   check | sync <name> <folder> | submit <name> <script> | fetch <name> <path> <dest folder>
set -euo pipefail
ROOT="${FAKE_CLUSTER:-/tmp/fake-cluster}"
cmd="$1"; shift
case "$cmd" in
check) echo "fake cluster at $ROOT" ;;
sync) rm -rf "$ROOT/$1"; mkdir -p "$ROOT/$1"; cp -r "$2/." "$ROOT/$1/" ;;
submit) cd "$ROOT/$1/$(dirname "$2")"; bash "$(basename "$2")" > "$(basename "${2%.sbatch}").out" 2>&1 || true; echo "fake-1" ;;
fetch) [ -e "$ROOT/$1/$2" ] || exit 1; mkdir -p "$3"; cp -r "$ROOT/$1/$2" "$3/" ;;
*) sed -n '2,4p' "$0"; exit 1 ;;
esac
