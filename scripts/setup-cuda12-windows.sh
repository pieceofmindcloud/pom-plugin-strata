#!/usr/bin/env bash
# Puts the parts of the CUDA 12.9.1 toolkit the Windows engine needs into a
# folder (Git Bash), for scripts/build-runtime.sh --cuda12 with CUDA_PATH:
# NVIDIA's own archives, each checked against its SHA-256. Installs nothing.
#
#   scripts/setup-cuda12-windows.sh <folder>
set -euo pipefail
target="${1:?usage: scripts/setup-cuda12-windows.sh <folder>}"
base=https://developer.download.nvidia.com/compute/cuda/redist
# https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.9.1.json
parts=(
  "cuda_nvcc 12.9.86 227b109663b5e57d2718bcabb24a4ba0d9d4e52d958e327dc476f7c28691be85"
  "cuda_cudart 12.9.79 179e9c43b0735ffe67207b3da556eb5a0c50f3047961882b7657d3b822d34ef8"
  "libcublas 12.9.1.4 d534d98b0b453a98914dbf3adf47d7e84b55037abf02f87466439e1dcef581ed"
  "cuda_cccl 12.9.27 17aaa7c6b8f94a417d8f3261780b7e34b9cbdfab7513bce86768623b06aa28b5"
  "cuda_nvml_dev 12.9.79 1894b70c5487a739c740929263fa3fbca80e53790647abc02b74eac024b97be8"
  "cuda_profiler_api 12.9.79 b05519f8ce4f02167bfc859358f62eb771d89ac2af3a6952a82317f2af4bc5bd"
  "cuda_nvtx 12.9.79 b9d506ce9ba056bf171b60e9dada06fb3d8bed5453a6399d0541960bf9b81659"
)
mkdir -p "$target"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
for part in "${parts[@]}"; do
  read -r name version sha256 <<<"$part"
  echo "== $name $version"
  curl -fsSL --retry 5 -o "$work/part.zip" \
    "$base/$name/windows-x86_64/$name-windows-x86_64-$version-archive.zip"
  [[ "$(sha256sum "$work/part.zip" | awk '{print $1}')" == "$sha256" ]] \
    || { echo "setup-cuda12-windows: $name does not match its SHA-256" >&2; exit 1; }
  mkdir "$work/unpacked"
  # Git Bash may have no unzip; Windows' own tar reads zip files
  "$(cygpath -u "$SYSTEMROOT")/System32/tar.exe" -xf "$(cygpath -w "$work/part.zip")" -C "$(cygpath -w "$work/unpacked")"
  # each archive holds one folder, with the toolkit's own bin/, include/, lib/
  cp -r "$work/unpacked"/*/. "$target/"
  rm -rf "$work/unpacked" "$work/part.zip"
done
"$target/bin/nvcc.exe" --version
