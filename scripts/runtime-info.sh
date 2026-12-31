#!/usr/bin/env bash
# Prints the RUNTIME.json of a runtime archive.
#
#   scripts/runtime-info.sh <strata-runtime-*.tar.zst|.tar.gz>
set -euo pipefail
archive="${1:?usage: scripts/runtime-info.sh <runtime archive>}"
case "$archive" in
  # tar's own zstd refuses the long window build-runtime.sh compresses with
  *.zst) zstd -dc --long=31 "$archive" | tar -xOf - runtime/RUNTIME.json ;;
  *) tar -xzOf "$archive" runtime/RUNTIME.json ;;
esac
