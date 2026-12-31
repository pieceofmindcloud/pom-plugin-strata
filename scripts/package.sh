#!/usr/bin/env bash
# Builds an installable release: the Strata runtime archive (a release asset
# the node downloads and verifies), the plugin library pinned to that archive,
# and the per-platform manifest of POM's "Add from GitHub" flow.
#
# One platform per run, on that platform (the library is native):
# linux-x86_64 (CUDA 13, CUDA 12 for older drivers, and HIP for AMD cards),
# macos-aarch64 (Metal) and windows-x86_64 (CUDA 13 and 12). Upload every file it prints to the GitHub release
# v<version> of this repository: the library, pom-plugin-<platform>.json and
# the runtime archives.
#
# STRATA_RUNTIME_ARCHIVE / STRATA_RUNTIME_CUDA12_ARCHIVE /
# STRATA_RUNTIME_HIP_ARCHIVE: runtime archives built
# beforehand (scripts/build-runtime.sh --archive [--cuda12|--hip], as the runtime
# workflow builds them on their own runners); without them they are built here.
# STRATA_PACKAGE_HIP=0 leaves the HIP runtime out (only Linux has one),
# STRATA_PACKAGE_CUDA12=0 the CUDA 12 one (macOS has none).
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
version=""
platform="linux-x86_64"
output="${root}/dist-release"
repository="${STRATA_PLUGIN_REPOSITORY:-pieceofmindcloud/pom-plugin-strata}"

die() {
  printf 'package: %s\n' "$1" >&2
  exit 2
}

while (($# > 0)); do
  case "$1" in
    --platform) platform="$2"; shift 2 ;;
    --version) version="$2"; shift 2 ;;
    --output) output="$2"; shift 2 ;;
    --repository) repository="$2"; shift 2 ;;
    -h|--help) printf 'Usage: scripts/package.sh --version <semver> [--repository owner/name]\n'; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
done
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+([-+][0-9A-Za-z.-]+)?$ ]] || die 'version must be a semantic version without the v prefix'
case "$platform" in
  linux-x86_64) os="linux"; arch="x86_64" ;;
  macos-aarch64) os="macos"; arch="aarch64"; STRATA_PACKAGE_HIP=0; STRATA_PACKAGE_CUDA12=0 ;;
  windows-x86_64) os="windows"; arch="x86_64"; STRATA_PACKAGE_HIP=0 ;;
  *) die "unsupported platform: $platform" ;;
esac
command -v jq >/dev/null 2>&1 || die 'jq is required'
[[ "$(jq -er '.plugin_code' "$root/ui/manifest.json")" == "$(jq -er '.plugin_code' "$root/release/manifest.json")" ]] \
  || die 'release manifest plugin code does not match the UI manifest'

# archive=, sha256 and size of a runtime archive: the one given, or built now
runtime_pin() {
  local given="$1"; shift
  if [[ -n "$given" ]]; then
    [[ -f "$given" ]] || die "no runtime archive at $given"
    printf 'runtime_asset=%s\nruntime_sha256=%s\nruntime_size=%s\n' "$given" \
      "$("$root/scripts/sha256.sh" "$given")" "$(wc -c < "$given" | tr -d '[:space:]')"
  else
    RUNTIME_VERSION="$version" "$root/scripts/build-runtime.sh" --archive --version "$version" "$@"
  fi
}
field() { printf '%s\n' "$1" | sed -n "s/^$2=//p"; }

runtime_output="$(runtime_pin "${STRATA_RUNTIME_ARCHIVE:-}")"
runtime_asset="$(field "$runtime_output" runtime_asset)"
export STRATA_RUNTIME_SHA256="$(field "$runtime_output" runtime_sha256)"
export STRATA_RUNTIME_SIZE="$(field "$runtime_output" runtime_size)"
export STRATA_RUNTIME_URL="https://github.com/${repository}/releases/download/v${version}/$(basename "$runtime_asset")"
cuda12_asset=""
if [[ "${STRATA_PACKAGE_CUDA12:-1}" != 0 ]]; then
  cuda12_output="$(runtime_pin "${STRATA_RUNTIME_CUDA12_ARCHIVE:-}" --cuda12)"
  cuda12_asset="$(field "$cuda12_output" runtime_asset)"
  export STRATA_RUNTIME_CUDA12_SHA256="$(field "$cuda12_output" runtime_sha256)"
  export STRATA_RUNTIME_CUDA12_SIZE="$(field "$cuda12_output" runtime_size)"
  export STRATA_RUNTIME_CUDA12_URL="https://github.com/${repository}/releases/download/v${version}/$(basename "$cuda12_asset")"
fi
hip_asset=""
if [[ "${STRATA_PACKAGE_HIP:-1}" != 0 ]]; then
  hip_output="$(runtime_pin "${STRATA_RUNTIME_HIP_ARCHIVE:-}" --hip)"
  hip_asset="$(field "$hip_output" runtime_asset)"
  export STRATA_RUNTIME_HIP_SHA256="$(field "$hip_output" runtime_sha256)"
  export STRATA_RUNTIME_HIP_SIZE="$(field "$hip_output" runtime_size)"
  export STRATA_RUNTIME_HIP_URL="https://github.com/${repository}/releases/download/v${version}/$(basename "$hip_asset")"
fi

build_output="$("$root/scripts/build.sh" --platform "$platform" --output "$output")"
artifact="$(printf '%s\n' "$build_output" | sed -n 's/^artifact=//p')"
sha256="$(printf '%s\n' "$build_output" | sed -n 's/^sha256=//p')"
size="$(printf '%s\n' "$build_output" | sed -n 's/^size=//p')"
public_manifest="${output}/pom-plugin-${platform}.json"
jq -n \
  --slurpfile contract "$root/release/manifest.json" \
  --arg release_id "v${version}" \
  --arg version "$version" \
  --arg asset "$(basename "$artifact")" \
  --arg sha256 "$sha256" \
  --argjson size "$size" \
  --arg os "$os" --arg arch "$arch" \
  '($contract[0]) + {release_id: $release_id, version: $version, os: $os, arch: $arch,
     asset: $asset, sha256: $sha256, size: $size}' > "$public_manifest"

printf 'artifact=%s\npublic_manifest=%s\nruntime_asset=%s\nruntime_url=%s\ncuda12_runtime_asset=%s\nhip_runtime_asset=%s\nsha256=%s\nsize=%s\nversion=%s\n' \
  "$artifact" "$public_manifest" "$runtime_asset" "$STRATA_RUNTIME_URL" "$cuda12_asset" "$hip_asset" "$sha256" "$size" "$version"
