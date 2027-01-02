# pom-plugin-strata

POM plugin that serves **Qwen3.8-Flash-Next** (`qwen4exp`),
**Qwen4-35B-A3B** (`qwen4exp`, the q4_lite shape), **Qwen3.6-35B-A3B**
(`qwen35moe`) and **Inkling-2-Mini** (`inkling2_loop`) with the [Strata](https://github.com/Niko1221/Strata) engine (the fork in
`strata.lock`, which adds the stage split) instead of llama.cpp. A machine
with the plugin publishes the `inference` service "Strata"; a deployment that
picks that service runs the model on that machine's NVIDIA or AMD cards,
and the POM pipeline sends each prompt to Strata, which streams the tokens back.
The plugin screen embeds Strata's own web app with its live GPU, speed and
cache monitor.

How the POM uses it is in [docs/README.md](docs/README.md) (also shown in the
POM documentation screen). The runtime carries three engine programs:
`engine/strata` (Flash-Next and Qwen3.6), `engine/strata-q4-lite` (the same
program compiled for Qwen4-35B-A3B's shape) and `engine/strata-inkling`
(Inkling-2-Mini's own engine).

## Layout

| Path | What it is |
|---|---|
| `src/lib.rs` | plugin ABI v1 entry point (`pom_strata_plugin_v1`) and the `query` operations |
| `src/engine.rs` | manager thread: prepares the model (Strata's pack tool, or `src/prepare.py` for Qwen4-35B-A3B and Inkling-2-Mini), starts and stops Strata's server, follows its readiness |
| `src/runtime.rs` | where the Strata runtime lives: `STRATA_RUNTIME_DIR`, `build/runtime` of the source, or the pinned release asset; one per backend |
| `src/cuda.rs` | the CUDA the NVIDIA driver supports, which picks the CUDA 13 or the CUDA 12 runtime |
| `src/gguf.rs` | GGUF header reader: architecture, layer count, shards, the n-gram table's shard |
| `src/proxy.rs` | loopback server behind the POM plugin proxy: Strata's web app and monitor with the API key added |
| `runtime/pom_strata_server.py` | Strata's own server plus `POST /pom/generate` and the experimental `POST /pom/route/turn` engine route |
| `runtime/pom_winpipe.py` | Windows only: pipes and the start of the engine when the sandbox refuses `CreatePipe` or the engine's thread |
| `cmake/pom-static-cuda.cmake` | links Strata with the static cudart/cuBLAS/cuBLASLt, as the POM links llama.cpp |
| `docker/` | the runtime build image (the POM's `nvidia/cuda:13.4.1-devel-ubuntu24.04`) and its script |
| `strata.lock` | the Strata repository and branch (the engine vendors its own ggml and gguf-py) |
| `ui/`, `i18n/`, `docs/` | `pom-plugin-ui/v1` manifest, the Strata screen (status, and Strata's app while a model is served), catalogs and the guide |
| `scripts/` | runtime build, UI build, library build and release packaging |

## Operations

| Operation | Who | What |
|---|---|---|
| `host.services` | POM | the `inference` service, its state, `architectures: ["qwen4exp", "qwen35moe", "inkling2_loop"]` and the engine `settings` (`src/settings.rs`) |
| `engine.load` | the local POM node | loads a model: `model_path`, `model_label`, `n_ctx`, `max_sessions`, `kv`, `gpus`, `settings` (applied with Strata's `serve/runconfig.py` rules by the bridge) |
| `engine.unload` | the local POM node | stops Strata and gives the GPU back |
| `engine.status` | the local POM node | `idle`, `installing`, `preparing`, `loading`, `ready`, `stopping` or `error`, with `detail` and `n_ctx` |
| `engine.upstream` | the local POM node | port and token of Strata's server on loopback, while ready |
| `ui.upstream` | POM | port and token of the interface server, for the plugin proxy |
| `rpc.status` | any profile | the engine state; the log tail for the administrator |
| `ui.manifest`, `ui.asset` | POM | the embedded screens, catalogs and guide |

`engine.*` are neither `peer.*` nor `rpc.*`: no other machine and no browser
reaches them. The POM calls them from the runtime of a deployment
(`crates/node/src/inference/plugin_engine.rs` in the POM repository).

The inference service also declares the experimental `turn` engine route. A
client calls it as `POST /v1/engines/strata/turn` (the node forwards it to
`POST /pom/route/turn`) with `{model, messages}` or `{model, prompt}`. It
generates greedily with thinking disabled and up to 20 first-token alternatives;
when `listen_threshold` is supplied and a reply starts with `listen_prefix`
below that probability, it retries once with those candidate tokens banned.
The response includes `text`, `listen`, `p_listen`, `attempts`, first-position
`top` alternatives, token usage and timings. Retry requires an engine that
supports both logprobs and `logit_bias`; unsupported builds return an explicit
error. `max_tokens` defaults to 16 (maximum 256). Strata does not expose a
request-level session selector: append-only messages benefit from its native
longest-prefix prompt cache; `session_id` is accepted for client compatibility
but does not pin a batch slot.

## Build

The plugin library is a small Rust `cdylib`. The Strata runtime is built
separately, in the same CUDA image the POM is compiled in, and links the same
static CUDA libraries the POM does; the POM node image needs no CUDA library
for it (only the driver), and the Python packages the server needs are built
for the node image's Python 3.12 and kept in the runtime's `pylib/`.

```bash
STRATA_SOURCE_DIR=../Strata scripts/build-runtime.sh   # build/runtime (Docker, ~15 min)
scripts/build-ui.sh                                     # ui/dist
cargo test
cargo fmt --check
cargo clippy --all-targets -- -D warnings
scripts/package.sh --version 0.1.0                      # release files in dist-release/
```

`CUDA_ARCHITECTURES` (default `86;120`) and `CUDA_VERSION` (default `13.4.1`)
follow the POM's defaults. Without `STRATA_SOURCE_DIR` the script clones
`STRATA_REPOSITORY` from `strata.lock`.

**Development on a POM node.** The POM's local rebuild (Plugins screen,
`POM_DESENV=1`) compiles the mounted source with Cargo only. Run
`scripts/build-runtime.sh` and `scripts/build-ui.sh` on the host first: the
library finds `build/runtime` through the source mount, so nothing has to be
downloaded.

**NVIDIA drivers before 580** cannot run CUDA 13: those nodes get the CUDA 12
runtime (driver 528 or newer on Windows, 525 on Linux), built by the same
script with `--cuda12` into `build/cuda12/runtime` (`CUDA12_ARCHITECTURES`,
default `86`, and `CUDA12_VERSION`, default `12.9.1`). On Windows `CUDA_PATH`
must be a CUDA 12 toolkit: `scripts/setup-cuda12-windows.sh <folder>` puts one
together from NVIDIA's archives. The plugin asks the driver once, when it
starts (`src/cuda.rs`); `STRATA_CUDA=12` or `13` in the node's environment
overrides it.

**AMD cards** run the HIP runtime: `scripts/build-runtime.sh --hip` builds it
into `build/runtime-hip`, carrying the ROCm libraries the engine needs. CI
builds it in ROCm's image (tens of GB). On a development machine, run
`scripts/setup-host-rocm.sh` once: it installs AMD's TheRock ROCm SDK for one
GPU family (`ROCM_GPU_FAMILY`, default `gfx110X-all`) into
`~/.local/share/pom-strata-rocm`, and `--hip` then builds natively with it, no
image (`--image` forces the image; `--native` with `ROCM_PATH` takes another
host ROCm). Keep `HIP_ARCHITECTURES` within that family.

**macOS (Apple Silicon) and Windows** build their runtime natively with the
same command: `scripts/build-runtime.sh` runs `scripts/build-runtime-macos.sh`
(the Metal engine; Command Line Tools, cmake, ninja) or, under Git Bash in the
MSVC environment with `CUDA_PATH`, `scripts/build-runtime-windows.sh` (CUDA,
with cuBLAS's DLLs beside the engine, and cudart's with CUDA 12). Both carry a standalone CPython 3.12 in
`python/`, since those nodes have no Python of the POM image. The Windows one
loads `runtime/pom_winpipe.py` at every start (`sitecustomize.py`).

**Runtimes** are built by the `Build Strata runtime` workflow
(`.github/workflows/runtime.yml`): one per backend - Linux CUDA 13, CUDA 12 and HIP,
macOS Metal, Windows CUDA 13 and CUDA 12 - each on its own runner, from the head of the Strata
branch `strata.lock` names, published to the release `strata-runtime` (its
`RUNTIME.txt` names their Strata commit). Nothing is compiled twice
(`scripts/runtime-key.sh`): a runtime whose key (Strata commit, build files,
bridge) matches the `<asset>.key` already in `strata-runtime` is skipped
(`force` rebuilds it); an engine whose key matches one in the Actions cache is
reused, so a change to the bridge only reassembles the runtime around it; and
otherwise ccache compiles only what changed in Strata. On Windows nvcc also goes
through ccache. `strata_commits` (e.g. `cuda=<sha>,cuda-windows=<sha>`) keeps a
backend on a Strata commit whose engine is cached, when a new Strata commit
only matters to another backend.

**Releases** are made by the `Publish release` workflow
(`.github/workflows/release.yml`, a few minutes): for each selected platform
(Linux x86_64, macOS aarch64, Windows x86_64) it builds the library on that
platform's runner, pinned to that platform's runtimes from `strata-runtime`
(with `build_runtime`, it first brings them up to date through the runtime
workflow, which builds only what changed). The release `v<version>` gets, per
platform, the library (`pom-plugin-strata-<platform>.so|dylib|dll`),
`pom-plugin-<platform>.json` and the runtime archives
(`strata-runtime-<platform>.tar.gz` and, for CUDA 12, `strata-runtime-cuda12-<platform>.tar.gz`;
on Linux `.tar.zst`, with `strata-runtime-hip-linux-x86_64.tar.zst` too, compressed with zstd's 2 GiB window
because GitHub takes no asset of 2 GiB or more: unpacking takes about 2 GB of
memory for a few seconds), whose URLs, sizes and SHA-256 the library pins; a node downloads and
verifies the runtime its GPUs need on first use.

## Known limits

- A whole model on one machine, or layer slices on several machines (the
  stage link of the Strata fork pinned in `strata.lock`, carried by the POM
  with its pieces in flight and hidden-state precision); a machine's slice
  runs on all its GPUs of one vendor.
- **Inkling-2-Mini** runs as a whole model on one machine (no slices, no
  prefill/decode split, no saved sessions). **Qwen4-35B-A3B** runs whole or
  split across machines as ranges of the whole model (each machine keeps both
  files and cuts its layers from the 40-layer trunk view; no slice files, no
  prefill/decode split, the Loop adapter only on a whole model).
  Qwen4-35B-A3B drafts by lookup only (Strata's MTP drafter for it is built
  from the Qwen repository by Strata's setup, which this plugin does not run);
  Inkling-2-Mini runs without its DFlash 2 drafter and without images.
- The AMD (HIP) runtime carries `strata` and `strata-q4-lite` but no
  `strata-inkling` (its HIP objects do not link into the program; Strata's own
  Linux HIP packages leave it out too): Inkling-2-Mini runs on NVIDIA cards.
- DeepSeek-V4.1-Flash is no longer served: Strata removed its engine.
- Linux x86_64 with NVIDIA cards of compute capability 7.5 or newer (CUDA) or
  wave32 AMD cards (HIP); Windows x86_64 with NVIDIA cards (CUDA); an Apple
  Silicon Mac (M1 or newer, macOS 15 or newer, Metal). The macOS and Windows
  builds are new and not yet validated on a node: the layer-slice stage link
  on Metal and AMD cards on Windows are untested or absent.
- The CUDA 12 runtime is built for the cards up to sm_90; an RTX 50 on a
  driver before 580 runs the code the driver compiles from it, slower to start
  than with CUDA 13. Updating the driver to 580 or newer is the better way.
- The model is prepared once per file into `<POM database dir>/strata/packs/`
  (about 1.5 GB for the IQ3_XXS file). The MTP draft layer is used only when a
  prepared one is found (see the guide).
- Images and typed decisions are not served through Strata.
