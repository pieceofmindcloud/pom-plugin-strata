#!/usr/bin/env bash
# Builds the Strata runtime (engine, server, pack tools and their Python
# packages) for the platform it runs on, into build/runtime/:
#   Linux x86_64   in the POM's CUDA build image - or, with --hip, for AMD
#                  cards, into build/runtime-hip/ with the ROCm libraries the
#                  engine needs: on a development machine with the host ROCm
#                  of scripts/setup-host-rocm.sh, natively with it; in CI (or
#                  with --image) in ROCm's image, tens of GB;
#                  With --cuda12, for NVIDIA drivers before 580, with the CUDA
#                  12 toolkit into build/cuda12/runtime/ (Windows too);
#   macOS aarch64  natively, the Metal engine (scripts/build-runtime-macos.sh);
#   Windows x86_64 natively under Git Bash with MSVC and the CUDA toolkit
#                  (scripts/build-runtime-windows.sh).
# With --archive it also writes the release asset
# dist-release/strata-runtime[-cuda12|-hip]-<platform>.tar.zst on Linux, .tar.gz elsewhere.
#
# The engine is the slow part: with ENGINE_KEY set (scripts/runtime-key.sh) a
# compiled engine kept in build/cache/engine/<backend> under the same key is
# reused instead of compiled, so a runtime whose engine inputs did not change
# (only the bridge, the app, the Python packages) builds in minutes.
#
# The architectures default to the development machines' cards (CUDA 86;120,
# HIP gfx1101); a release passes CUDA_ARCHITECTURES and HIP_ARCHITECTURES with
# the families it supports (.github/workflows/release.yml).
#
# A development node reads build/runtime/ straight from the mounted source
# (see docs/README.md), so nothing has to be published to try a change.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
# Large engine intermediates may live on another volume; the runtime stays at build/runtime.
cache_dir="${STRATA_BUILD_CACHE_DIR:-}"
# shellcheck disable=SC1091
source "$root/strata.lock"
archs="${CUDA_ARCHITECTURES:-86;120}"
hip_archs="${HIP_ARCHITECTURES:-gfx1101}"
cuda_version="${CUDA_VERSION:-13.4.1}"
rocm_version="${ROCM_VERSION:-7.2.4}"
hip=0
cuda12=0
native=0
image_only=0
strata_source="${STRATA_SOURCE_DIR:-}"
archive=0
worktree=0
version="${RUNTIME_VERSION:-}"

usage() {
  printf '%s\n' \
    'Usage: scripts/build-runtime.sh [--archive] [--worktree] [--version <semver>]' \
    '  --worktree builds STRATA_SOURCE_DIR as it is on disk (development; incremental, not for a release)' \
    '  --cuda12   the CUDA 12 runtime (NVIDIA drivers before 580, build/cuda12/runtime) instead of the CUDA 13 one' \
    '  --hip      the AMD runtime (ROCm image, build/runtime-hip) instead of the CUDA one' \
    '  --native   with --hip: build on this host with ROCM_PATH (e.g. AMD'"'"'s TheRock wheels), no image' \
    '             (the default outside CI when scripts/setup-host-rocm.sh installed one)' \
    '  --image    with --hip: build in ROCm'"'"'s image even when the host has a ROCm (what CI does)' \
    'Environment: CUDA_ARCHITECTURES (default "86;120", the POM default),' \
    '  CUDA12_ARCHITECTURES (default "86") and CUDA12_VERSION (default 12.9.1) with --cuda12,' \
    '  HIP_ARCHITECTURES (default "gfx1101"), ROCM_VERSION (default 7.2.4),' \
    '  CUDA_VERSION (default 13.4.1, the POM default),' \
    '  STRATA_SOURCE_DIR (a local Strata git checkout to take the branch head from),' \
    '  STRATA_BUILD_CACHE_DIR (engine build intermediates; default build/cache).'
}

while (($# > 0)); do
  case "$1" in
    --archive) archive=1; shift ;;
    --worktree) worktree=1; shift ;;
    --cuda12) cuda12=1; shift ;;
    --hip) hip=1; shift ;;
    --native) native=1; shift ;;
    --image) image_only=1; shift ;;
    --version) version="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'build-runtime: unknown option %s\n' "$1" >&2; exit 2 ;;
  esac
done

((hip == 0 || cuda12 == 0)) || { echo 'build-runtime: --cuda12 and --hip are different runtimes' >&2; exit 2; }
# where the runtime and the engine intermediates go: the two CUDA builds share neither
out_root="$root/build"
if ((cuda12)); then
  out_root="$root/build/cuda12"
  archs="${CUDA12_ARCHITECTURES:-86}"
  cuda_version="${CUDA12_VERSION:-12.9.1}"
  cache_dir="${cache_dir:-$root/build/cache/cuda12}"
fi
cache_dir="${cache_dir:-$root/build/cache}"
mkdir -p "$out_root"

# A development machine with the host ROCm of scripts/setup-host-rocm.sh
# builds the HIP runtime with it; CI keeps ROCm's image (ROCM_VERSION).
rocm_home="${STRATA_ROCM_HOME:-$HOME/.local/share/pom-strata-rocm}"
if ((hip && !native && !image_only)) && [[ "${GITHUB_ACTIONS:-}" != true && -x "$rocm_home/bin/rocm-sdk" ]]; then
  native=1
  echo "build-runtime: --hip with the host ROCm in $rocm_home (--image for ROCm's image)"
fi
if ((hip && native)) && [[ -x "$rocm_home/bin/rocm-sdk" ]]; then
  export ROCM_PATH="${ROCM_PATH:-$("$rocm_home/bin/rocm-sdk" path --root)}"
  # its ninja, patchelf and the Python (with pip) the runtime's packages are installed with
  export PATH="$rocm_home/bin:$PATH" PYTHON="${PYTHON:-$rocm_home/bin/python}"
fi

work="$root/build/runtime-src"
((hip == 0)) || work="$root/build/runtime-hip-src"
((cuda12 == 0)) || work="$out_root/runtime-src"
if ((worktree)); then
  [[ -n "$strata_source" && -f "$strata_source/engine/CMakeLists.txt" ]] \
    || { echo 'build-runtime: --worktree needs STRATA_SOURCE_DIR, a Strata checkout with engine/' >&2; exit 2; }
  ((archive == 0)) || { echo 'build-runtime: --worktree builds are not releases (no --archive)' >&2; exit 2; }
  work="$strata_source"
  STRATA_COMMIT="$(git -C "$strata_source" rev-parse HEAD)-dirty"
else
# The head of the Strata branch now (or STRATA_COMMIT, which CI resolves once for the whole run): it is recorded in
# RUNTIME.json.
STRATA_COMMIT="${STRATA_COMMIT:-$(git ls-remote "$STRATA_REPOSITORY" "refs/heads/$STRATA_BRANCH" | cut -f1)}"
[[ -n "$STRATA_COMMIT" ]] || { echo "build-runtime: branch $STRATA_BRANCH not found in $STRATA_REPOSITORY" >&2; exit 2; }
echo "build-runtime: Strata $STRATA_BRANCH at $STRATA_COMMIT"
rm -rf "$work"
mkdir -p "$work"

# The Strata source at the locked commit, never a working tree: untracked
# files of a local checkout do not reach the build.
if [[ -n "$strata_source" ]]; then
  git -C "$strata_source" cat-file -e "${STRATA_COMMIT}^{commit}"
  git -C "$strata_source" archive "$STRATA_COMMIT" | tar -x -C "$work"
else
  git clone --quiet --filter=blob:none "$STRATA_REPOSITORY" "$work/.clone"
  git -C "$work/.clone" archive "$STRATA_COMMIT" | tar -x -C "$work"
  rm -rf "$work/.clone"
fi

# The engine vendors its own ggml and gguf-py (engine/third_party): no llama.cpp checkout is needed.
[[ -f "$work/engine/CMakeLists.txt" ]] \
  || { echo "build-runtime: Strata $STRATA_COMMIT has no engine/ (an older layout this plugin no longer builds)" >&2; exit 2; }

fi

mkdir -p "$cache_dir"
case "$(uname -s)" in
  Darwin) host_os=macos ;;
  MINGW*|MSYS*|CYGWIN*) host_os=windows ;;
  *) host_os=linux ;;
esac
# On the CI runner no ubuntu.com name resolved (archive, security, even the Azure mirror; the NVIDIA repository
# did): apt stopped with exit 100. When archive.ubuntu.com does not resolve here, the Ubuntu sources of the image
# go to the first official mirror that does (UBUNTU_MIRROR overrides), and the resolved Ubuntu hosts are handed to
# the build (--add-host), whose resolver can differ from the host's.
docker_build_args=(--progress=plain)
resolves() { [[ -n "$( (getent ahostsv4 "$1" 2>/dev/null || true) | awk 'NR == 1 { print $1 }')" ]]; }
if [[ -z "${UBUNTU_MIRROR:-}" ]] && ! resolves archive.ubuntu.com; then
  for mirror in http://azure.archive.ubuntu.com/ubuntu http://mirrors.edge.kernel.org/ubuntu \
    http://mirror.math.princeton.edu/pub/ubuntu; do
    host="${mirror#http://}"
    if resolves "${host%%/*}"; then
      UBUNTU_MIRROR="$mirror"
      break
    fi
  done
fi
if [[ -n "${UBUNTU_MIRROR:-}" ]]; then
  echo "build-runtime: archive.ubuntu.com does not resolve here: Ubuntu packages from $UBUNTU_MIRROR"
  docker_build_args+=(--build-arg "UBUNTU_MIRROR=$UBUNTU_MIRROR")
fi
for apt_host in archive.ubuntu.com security.ubuntu.com; do
  # (getent exits 2 for a name it cannot resolve: not fatal here)
  apt_ip="$( (getent ahostsv4 "$apt_host" 2>/dev/null || true) | awk 'NR == 1 { print $1 }')"
  [[ -z "$apt_ip" ]] || docker_build_args+=(--add-host "$apt_host:$apt_ip")
done
if [[ "$host_os" != linux ]]; then
  ((hip == 0)) || { echo 'build-runtime: --hip builds on Linux only' >&2; exit 2; }
  runtime_dir=runtime
  if [[ "$host_os" == macos ]]; then
    ((cuda12 == 0)) || { echo 'build-runtime: --cuda12 builds on Linux and Windows only' >&2; exit 2; }
    asset_name=strata-runtime-macos-aarch64.tar.gz
  else
    asset_name=strata-runtime-windows-x86_64.tar.gz
    if ((cuda12)); then
      asset_name=strata-runtime-cuda12-windows-x86_64.tar.gz
      "${CUDA_PATH:?--cuda12 needs CUDA_PATH, a CUDA 12 toolkit (scripts/setup-cuda12-windows.sh)}/bin/nvcc.exe" --version \
        | grep -q 'release 12\.' || { echo "build-runtime: $CUDA_PATH is not a CUDA 12 toolkit" >&2; exit 2; }
    fi
  fi
  SRC_DIR="$work" OUT_DIR="$out_root/$runtime_dir" CACHE_DIR="$cache_dir" CUDA_ARCHITECTURES="$archs" \
    STRATA_COMMIT="$STRATA_COMMIT" LLAMA_CPP_COMMIT="$LLAMA_CPP_COMMIT" RUNTIME_VERSION="$version" \
    ENGINE_KEY="${ENGINE_KEY:-}" "$root/scripts/build-runtime-${host_os}.sh"
  if [[ "$host_os" == windows ]]; then
    # a Windows that refuses CreatePipe in the plugin's sandbox: every Python of the runtime gets the substitutes
    site="$out_root/$runtime_dir/python/Lib/site-packages"
    cp "$root/runtime/pom_winpipe.py" "$site/pom_winpipe.py"
    printf 'import pom_winpipe\n\npom_winpipe.install()\n' > "$site/sitecustomize.py"
    "$out_root/$runtime_dir/python/python.exe" -c \
      'import _winapi, pom_winpipe, sys; sys.exit(_winapi.CreatePipe is not pom_winpipe.create_pipe)' \
      || { echo 'build-runtime: the pipe substitutes are not installed in the runtime Python' >&2; exit 1; }
    # Strata's own start of an engine, with the bridge's way to let it run
    (cd "$out_root/$runtime_dir" && python/python.exe -c \
      'import os, sys; sys.path.insert(0, os.getcwd()); import pom_strata_server as b; b.resume_in_sandbox(); from serve import winjob; sys.exit(winjob.start_contained([sys.executable, "-c", "pass"]).wait(60))') \
      || { echo 'build-runtime: the runtime does not start a contained process' >&2; exit 1; }
  fi
elif ((hip && native)); then
  [[ -n "${ROCM_PATH:-}" && -x "$ROCM_PATH/llvm/bin/clang++" ]] \
    || { echo 'build-runtime: --native needs ROCM_PATH with llvm/bin/clang++ (a ROCm with the HIP development files)' >&2; exit 2; }
  # its own work dir: the image's CMake cache records the container's paths (/src, /work)
  mkdir -p "$cache_dir/native"
  SRC_DIR="$work" PLUGIN_DIR="$root" WORK_DIR="$cache_dir/native" OUT_DIR="$root/build" \
    HIP_ARCHITECTURES="$hip_archs" STRATA_COMMIT="$STRATA_COMMIT" LLAMA_CPP_COMMIT="$LLAMA_CPP_COMMIT" \
    RUNTIME_VERSION="$version" "$root/docker/build-runtime-hip-in-container.sh"
  runtime_dir=runtime-hip
  asset_name=strata-runtime-hip-linux-x86_64.tar.zst
elif ((hip)); then
  image="pom-plugin-strata-runtime:rocm${rocm_version}"
  docker build "${docker_build_args[@]}" --build-arg ROCM_VERSION="$rocm_version" \
    -f "$root/docker/runtime-hip.Dockerfile" -t "$image" "$root"
  runtime_dir=runtime-hip
  asset_name=strata-runtime-hip-linux-x86_64.tar.zst
  arch_env=(-e HIP_ARCHITECTURES="$hip_archs")
else
  image="pom-plugin-strata-runtime:cuda${cuda_version}"
  docker build "${docker_build_args[@]}" --build-arg CUDA_VERSION="$cuda_version" \
    -f "$root/docker/runtime.Dockerfile" -t "$image" "$root"
  runtime_dir=runtime
  asset_name=strata-runtime-linux-x86_64.tar.zst
  ((cuda12 == 0)) || asset_name=strata-runtime-cuda12-linux-x86_64.tar.zst
  arch_env=(-e CUDA_ARCHITECTURES="$archs")
fi

[[ "$host_os" != linux ]] || ((hip && native)) || docker run --rm \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  "${arch_env[@]}" \
  -e STRATA_COMMIT="$STRATA_COMMIT" \
  -e LLAMA_CPP_COMMIT="$LLAMA_CPP_COMMIT" \
  -e RUNTIME_VERSION="$version" \
  -e ENGINE_KEY="${ENGINE_KEY:-}" \
  -e CCACHE_MAXSIZE="${CCACHE_MAXSIZE:-4G}" \
  -e BUILD_JOBS="${BUILD_JOBS:-4}" \
  -v "$work:/src:ro" \
  -v "$root:/plugin:ro" \
  -v "$cache_dir:/work" \
  -v "$out_root:/out" \
  "$image"

# Strata's app (web shell, host server and the Node.js it runs on), next to the engine and server
"$root/scripts/build-app.sh" "$work" "$out_root/$runtime_dir"

if ((archive)); then
  mkdir -p "$root/dist-release"
  asset="$root/dist-release/$asset_name"
  # the archive unpacks as runtime/ whatever the backend (runtime::install)
  # (macOS's tar has no --transform; its runtime is already runtime/)
  transform=()
  [[ "$runtime_dir" == runtime ]] || transform=(--transform "s,^${runtime_dir},runtime,")
  if [[ "$asset" == *.zst ]]; then
    # The engines repeat each other's cuBLAS, a gigabyte apart: the long window stores it once, which halves the
    # archive. A release asset must stay under 2 GiB. src/runtime.rs reads it back with the same window.
    tar -C "$out_root" -cf - "${transform[@]}" "$runtime_dir" | zstd -9 --long=31 -T4 -q -f -o "$asset"
  else
    tar -C "$out_root" -czf "$asset" "${transform[@]}" "$runtime_dir"
  fi
  sha256="$("$root/scripts/sha256.sh" "$asset")"
  size="$(wc -c < "$asset" | tr -d '[:space:]')"
  ((size < 2147483648)) || { echo "build-runtime: $asset_name has $size bytes: GitHub takes no release asset of 2 GiB or more" >&2; exit 1; }
  printf 'runtime_asset=%s\nruntime_sha256=%s\nruntime_size=%s\n' "$asset" "$sha256" "$size"
fi
