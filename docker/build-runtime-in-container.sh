#!/usr/bin/env bash
# Runs inside docker/runtime.Dockerfile. Inputs: /src (the Strata source at the
# locked commit: engine/ and terminal/), /plugin (this repository, read
# only). Output: /out/runtime, the directory the plugin runs Strata from.
set -euo pipefail

archs="${CUDA_ARCHITECTURES:?CUDA_ARCHITECTURES is required}"
jobs="${BUILD_JOBS:-$(nproc)}"
build=/work/build-engine   # the engine/ layout: a cache of its own (the old /work/build was configured from the source root)
out=/out/runtime

# ccache, kept in the mounted work cache (CI restores it between runs): a rebuild compiles only what changed.
# The source is unpacked fresh every build, so files are compared by content, not by time.
launcher=()
if command -v ccache >/dev/null 2>&1; then
  export CCACHE_DIR="${CCACHE_DIR:-/work/ccache}" CCACHE_BASEDIR="/src" CCACHE_NOHASHDIR=1 CCACHE_COMPILERCHECK=content \
    CCACHE_SLOPPINESS=include_file_mtime,include_file_ctime,time_macros,pch_defines CCACHE_MAXSIZE="${CCACHE_MAXSIZE:-4G}"
  launcher=(-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache
            -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache -DCMAKE_HIP_COMPILER_LAUNCHER=ccache)
  ccache --zero-stats >/dev/null
fi

rm -rf "$out.tmp"
mkdir -p "$out.tmp/engine" "$out.tmp/strata" "$build"

# A compiled engine kept under the same ENGINE_KEY (scripts/runtime-key.sh: the Strata and llama.cpp commits, the
# architectures and these build files) is taken as it is: only the runtime around it is assembled again.
engine_cache=/work/engine/cuda
if [[ -n "${ENGINE_KEY:-}" && -f "$engine_cache/ENGINE.key" && "$(cat "$engine_cache/ENGINE.key")" == "$ENGINE_KEY" ]]; then
  echo "== engine: reused ($ENGINE_KEY)"
  cp -a "$engine_cache/engine/." "$out.tmp/engine/"
else
  echo "== engine: CUDA $(nvcc --version | sed -n 's/.*release \([0-9.]*\).*/\1/p'), archs $archs"
  common=(-DCMAKE_BUILD_TYPE=Release
    -DSTRATA_ENABLE_CUDA=ON
    -DSTRATA_BUILD_TESTS=OFF
    -DSTRATA_PORTABLE=ON
    -DSTRATA_Q6K_EXPERTS=ON
    -DCMAKE_CUDA_ARCHITECTURES="$archs"
    -DCMAKE_CUDA_RUNTIME_LIBRARY=Static
    -DCMAKE_PROJECT_INCLUDE=/plugin/cmake/pom-static-cuda.cmake)
  # The default geometry: Qwen3.8-Flash-Next (and Qwen3.6-35B-A3B, which the same program runs), and
  # strata-inkling, Inkling-2-Mini's own program.
  cmake -G Ninja "${launcher[@]}" -S /src/engine -B "$build" "${common[@]}" -DSTRATA_BUILD_INKLING=ON
  cmake --build "$build" --target strata strata-inkling -j "$jobs"
  install -m 0755 "$build/strata" "$out.tmp/engine/strata"
  inkling="$(find "$build" -type f -name strata-inkling -perm -u+x | head -n 1)"
  [[ -n "$inkling" ]] || { echo "strata-inkling was not built" >&2; exit 1; }
  install -m 0755 "$inkling" "$out.tmp/engine/strata-inkling"
  # Qwen4-35B-A3B: the same program compiled for the q4_lite shape (Strata names it strata-q4-lite).
  cmake -G Ninja "${launcher[@]}" -S /src/engine -B "$build-q4lite" "${common[@]}" \
    -DSTRATA_GEOMETRY=q4_lite -DSTRATA_BUILD_INKLING=OFF
  cmake --build "$build-q4lite" --target strata -j "$jobs"
  install -m 0755 "$build-q4lite/strata" "$out.tmp/engine/strata-q4-lite"

  engines=("$out.tmp/engine/strata" "$out.tmp/engine/strata-inkling" "$out.tmp/engine/strata-q4-lite")
  # The engine may need the driver and the C/C++ runtime, and nothing of CUDA:
  # a POM node image has no CUDA shared library to give it.
  if ldd "${engines[@]}" | grep -E 'libcu(dart|blas|blasLt)' ; then
    echo "the engine links a CUDA shared library; it must use the static ones" >&2
    exit 1
  fi
  if ldd "${engines[@]}" | grep 'not found' | grep -v 'libcuda.so.1' ; then
    echo "the engine has unresolved libraries" >&2
    exit 1
  fi

  # The vision encoder (Strata's own tower) runs on the CPU: the plugin reads images there, so the model keeps the
  # whole card (engine.rs, the config's vision section). Portable: AVX2 baseline, no OpenMP.
  echo "== vision encoder"
  cmake -G Ninja "${launcher[@]}" -S /src/terminal/tools/vision -B /work/build-vision-own \
    -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_PORTABLE=ON \
    -DSTRATA_VISION_CUDA=OFF
  cmake --build /work/build-vision-own --target strata-vision -j "$jobs"
  vision="$(find /work/build-vision-own -type f -name strata-vision -perm -u+x | head -n 1)"
  install -m 0755 "$vision" "$out.tmp/engine/strata-vision"
  if ldd "$out.tmp/engine/strata-vision" | grep 'not found' ; then
    echo "the vision encoder has unresolved libraries" >&2
    exit 1
  fi
  if [[ -n "${ENGINE_KEY:-}" ]]; then
    rm -rf "$engine_cache" && mkdir -p "$engine_cache"
    cp -a "$out.tmp/engine" "$engine_cache/engine"
    printf '%s' "$ENGINE_KEY" > "$engine_cache/ENGINE.key"
  fi
fi

echo "== server and tools"
# Strata's terminal (serve, tools, data and the packages the server imports) is the runtime's strata/ folder;
# the tools find the vendored gguf-py in strata/third_party (tools/_paths.py).
cp -a /src/terminal/serve /src/terminal/tools /src/terminal/data /src/LICENSE "$out.tmp/strata/"
for pkg in strata_control strata_cli; do [[ ! -d /src/terminal/$pkg ]] || cp -a /src/terminal/$pkg "$out.tmp/strata/"; done
mkdir -p "$out.tmp/strata/third_party"
cp -a /src/engine/third_party/strata-gguf-py "$out.tmp/strata/third_party/"
find "$out.tmp/strata" -name '__pycache__' -prune -exec rm -rf {} +
find "$out.tmp/strata/serve" "$out.tmp/strata/strata_control" "$out.tmp/strata/strata_cli" -name 'test_*.py' -delete 2>/dev/null || true
install -m 0644 /plugin/runtime/pom_strata_server.py "$out.tmp/pom_strata_server.py"
install -m 0644 /plugin/runtime/pom_sessions.py "$out.tmp/pom_sessions.py"

echo "== python packages (for $(python3 --version))"
grep -vE '^\s*(#|$)|^(cmake|ninja)==' /src/terminal/requirements.txt > /work/requirements.txt
python3 -m pip install --quiet --no-cache-dir --break-system-packages \
  --only-binary=:all: --target "$out.tmp/pylib" -r /work/requirements.txt

python3 - "$out.tmp" <<'PY'
import json, os, subprocess, sys
root = sys.argv[1]
meta = {
    "strata_commit": os.environ.get("STRATA_COMMIT", ""),
    "llama_cpp_commit": os.environ.get("LLAMA_CPP_COMMIT", ""),
    "backend": "cuda",
    "cuda": subprocess.run(["nvcc", "--version"], capture_output=True, text=True).stdout.split("release ")[-1].split(",")[0],
    "cuda_architectures": os.environ["CUDA_ARCHITECTURES"].split(";"),
    "python": "%d.%d" % sys.version_info[:2],
    "runtime_version": os.environ.get("RUNTIME_VERSION", ""),
    "engine_key": os.environ.get("ENGINE_KEY", ""),
}
with open(os.path.join(root, "RUNTIME.json"), "w") as f:
    json.dump(meta, f, indent=1)
print(json.dumps(meta))
PY

rm -rf "$out"
mv "$out.tmp" "$out"
[[ ${#launcher[@]} -eq 0 ]] || ccache --show-stats | sed -n '1,12p'
echo "== runtime ready: $out"
