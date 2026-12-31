# Strata in POM

This plugin lets a machine serve a whole **Qwen3.8-Flash-Next** model
(GGUF architecture `qwen4exp`, including its Coder and Unsloth files) with the
[Strata](https://github.com/Niko1221/Strata) engine instead of llama.cpp.
Strata keeps the dense part of the model and the most used experts on the GPU
and the rest of the experts in system RAM, so a model of about 80 GB runs on a
machine with one or more consumer cards and enough RAM.

It also runs **Qwen3.6-35B-A3B** (GGUF architecture `qwen35moe`, Unsloth's
files with the MTP block) on Strata's own path for it, as Strata's setup does:
the GGUF as it is (only its tokenizer is extracted, no pack), the experts that
fit in VRAM and the rest on the CPU, two drafts per step from the file's MTP
block. One file on one card: no layer slices, no split files, no prefill/decode
split.

It also runs **Qwen4-35B-A3B** (GGUF architecture `qwen4exp`, Unsloth's two
files: the second holds the PLE table) on the engine compiled for its shape,
and **Inkling-2-Mini** (GGUF architecture `inkling2_loop`, one file) on its own
engine. Inkling-2-Mini runs as a whole model on one machine; Qwen4-35B-A3B runs
whole or split across machines as ranges of the whole model: every machine keeps
both files, cuts its layers from the 40-layer trunk view, and the last stage
carries the file's MTP block. The first load of Qwen4-35B-A3B
writes its 40-layer trunk view and pack in the plugin directory (about as large
as the first file, a few minutes); Inkling-2-Mini only needs its tokenizer.
Qwen4-35B-A3B drafts by lookup; when Strata's Loop adapter
(`Qwen4-35B-A3B-Loop.safetensors`) lies beside the model it is used, unless the
deployment's **Qwen4 Loop adapter** setting is off. Inkling-2-Mini runs without
its DFlash 2 drafter and without images.

## How a deployment uses it

1. Install the plugin on every machine that should be able to run Strata. The
   machine then shows the **Strata** inference service on the dashboard.
2. Open **Deploy**, choose the model, and in **Inference service** pick
   **Strata**. Only `qwen4exp`, `qwen35moe` and `inkling2_loop` models and only
   machines with this plugin are offered. The deployment is a whole model on one machine, or the two layer
   slices of a model on two machines (see "A model split across two
   machines").
3. The settings of the deployment apply: the context size, the GPUs of the
   machine (one or more: Strata splits the layers between them), the
   concurrent requests and the KV cache type.
4. Deploy. The POM does not start llama.cpp on that machine: it asks this
   plugin to load the model. The first time a model is used the plugin
   prepares it for Strata (a few seconds, about 1.5 GB written in the plugin
   directory). Then Strata reads the weights, which takes a minute or two.
5. The model is served like any other: the Chat, `/v1/chat/completions`,
   `/v1/messages`, the request logs and retrieval all work, because the POM
   gateway renders the prompt as it does for a llama.cpp pipeline and sends it
   to Strata, which streams the tokens back.
6. **Undeploy** stops Strata and gives the GPU and the RAM back.

### Experimental micro-turn engine route

The Strata inference service declares `turn` for experimental low-latency
voice loops. The POM's engine-route API is
`POST /v1/engines/strata/turn`; the node forwards the JSON to the bridge at
`POST /pom/route/turn`. Supply the served `model` and either `messages` or a
raw `prompt` (wrapped as one user message). Optional fields are `max_tokens`
(default 16, maximum 256), `stop`, `session_id`, `listen_threshold` and
`listen_prefix` (default `<`).

The route always samples greedily, requests 20 top alternatives for the first
generated token, and disables thinking. It reports the text, whether the final
text begins with the prefix, the prefix probability in the original first-token
distribution, attempts, top alternatives, token usage and timing. If the first
reply begins with the prefix and its summed probability is below the supplied
threshold, the bridge tokenizes those prefix-matching candidates and makes one
retry with a -100 `logit_bias`. An engine lacking logprobs or bias support
returns a clear error; the route never claims a retry happened when no ban was
applied. The route needs logprobs only for the first generated position, which
Strata's batch-slot path emits for the admission token; later token logprobs are
not part of this response.

Strata does not expose a request-level `session_id` slot selector. The full,
append-only history lets its native prompt cache reuse the common token prefix;
`session_id` is accepted for API compatibility but does not pin a batch slot.
To measure a running route, set `STRATA_TURN_TOKEN` to the loopback bridge
credential and run `scripts/bench-turn.py --base-url http://127.0.0.1:PORT
--model <served-model-id>` from a network namespace that can reach that port.
The stdlib-only script sends 60 ticks by default and prints latency, cache,
retry and token totals.

The **Strata** screen, for the administrator, shows the engine state and
Strata's log. While a model is served it has two tabs: **Strata**, Strata's
own web app with its live GPU, speed and cache monitor, and **Status**.

## Speculative decoding (MTP)

Strata writes about twice as fast with its MTP draft layer. The plugin uses
one when it finds a prepared draft layer (`mtp/rt/experts.bin`, the layout
Strata's own setup writes) in the plugin directory or up to three folders
above the model file. Without one Strata runs without speculation.

## A model split across machines

Choose **Slices** with the Strata service to run a model that one machine
cannot hold on several: each machine loads its POM slice in Strata. Every
slice before the last runs as a stage server: for every prompt piece and every
draft window it answers with the hidden state of its last layer instead of
tokens; a middle slice first asks the slice before it for its own. The last
slice (to the last layer) serves the requests, with the head, the sampling and
the MTP draft layer, and asks the slice before it for those hidden states.

A machine with several GPUs runs its slice on all of them: Strata places the
slice's layers across the cards (`--layer-split auto`) and the first and last
card meet the machines before and after it.

A node whose GPUs are AMD runs the HIP runtime (ROCm, its libraries carried
in the runtime); a node with NVIDIA cards runs the CUDA one: CUDA 13 with driver
580 or newer, CUDA 12 with an older one (528 or newer on Windows, 525 on
Linux), chosen by the plugin when it starts. `STRATA_CUDA=12` or `13` in the
node's environment overrides the choice. One Strata
process runs one backend, so a machine with both kinds takes two POM nodes
(one per kind) and two slices, and the hidden state crosses between them like
between machines. The AMD node's container needs `/dev/kfd` and `/dev/dri`. The POM carries them between the machines, signed, over
the route it already uses between its nodes: neither Strata listens beyond
loopback. Slices made by the POM's slicer load as they are.

The POM's own settings for a split model apply here as for llama.cpp, in the
same section of the deploy inspector:

- **Prompt pieces in flight** (`prefill_max_inflight_chunks`): the second
  machine asks the first for that many prompt pieces ahead, so both read the
  prompt at once.
- **Hidden-state precision**: the hidden states cross between the machines in
  that precision (f16 by default; f32, f8, int4) and reach Strata as f32.

The prompt cache works across the two machines: the first keeps its own
checkpoints where the second keeps them, and a request continues on both from
the same tokens. The `reused` count of a request is then real; each machine's
Strata log says where it continued from ("continues after N tokens"). When
the first machine holds no state for those tokens, the request reads the
prompt from the start on both.

## Prefill on one machine, decode on another

Deploy the whole model on two machines and set **Inference role** in the POM
settings card of each: **Prefill only** on the machine that reads prompts,
**Decode only** (or both) on the one that answers. The POM never sends a
request to the prefill machine to answer. Before a conversation's turn runs on
the decode machine, the POM has the prefill machine read the prompt into a
batch slot and keep the conversation's session; the decode machine fetches
that session, restores it and reads only the rest, then writes the answer.

- A role keeps the sessions on (as **Save the KV cache** does) and the batch
  slots on (at least 2 concurrent requests), whatever those settings say.
- A turn goes through the prefill machine only when the part of its prompt the
  decode machine does not already hold has at least 4096 tokens (the POM
  setting **Prefill machine from (tokens)** of the deployment, or
  `POM_STRATA_PREFILL_MIN_TOKENS` in the prefill node's environment; 0 sends
  every turn with anything new). A shorter one, such as the next turn of a long
  conversation the decode machine just answered, is read by the decode
  machine itself: sending the session costs about 118 MB whatever the prompt.
- What crosses is one session file per turn: about 118 MB of recurrent state
  plus the K/V of the attention layers (about 7.5 KB per token in q4_0). Both
  machines need the same model and KV type; anything that fails leaves the
  decode machine to read the prompt itself.
- Turns with images or a typed decision skip the split.

## Strata's app (agent)

The plugin screen's **Agent** tab is Strata's own app (`app/host` of the
Strata source): chats, tasks, workspaces, skills, file previews and the
DeepSeek Harness agent, which reads and writes files and runs commands in the
workspace.

- Its requests never go to Strata directly: its model connection, "POM", is
  the POM's OpenAI endpoint with the key the POM hands to the plugin
  (`host.configure`), so they reach any model the network serves, Strata's or
  not, as any client's do. The tab works on a machine without a Strata engine.
- The runtime carries the app and the portable Node.js it runs on
  (`scripts/build-app.sh`, versions in `strata.lock`). The agent is installed
  from npm on the node the first time the app starts (`@deepseek-ai/dsh` at
  `DSH_VERSION`, about 850 MB), so neither the plugin library nor the runtime
  carries it. The app downloads no engine and no model: the POM owns both.
- The agent works in the POM's common workspace (`workspace_root`), as the
  DeepSeek Harness plugin does: it is the app's first workspace (kept so at
  every start, next to any folder the person adds) and the folder new chats
  work in; without one, `<POM database dir>/strata/app/workspace`. Folders are
  chosen in the page (the node has no folder dialog). It asks before it changes a file
  or runs a command unless the chat's mode says otherwise. Anyone with the
  plugin screen (an admin of this POM) can use it.

## Where things live on a node

- `<POM database dir>/strata/packs/<model>` - the model prepared for Strata.
- `<POM database dir>/strata/run/strata-server.log` - Strata's server log.
- `<POM database dir>/strata/runtime/` - the downloaded Strata runtime of a
  release build.
- `<POM database dir>/strata/app/` - the app's data (`home/`), the agent
  (`harness/<version>`) and its default workspace; its log is
  `run/strata-app.log`.

## Limits

- One Strata process runs one GPU backend: CUDA for NVIDIA cards of compute
  capability 7.5 or newer, HIP for the wave32 AMD families (RDNA2 to RDNA4,
  Strix Halo). A release carries the runtimes for those families; a
  development build only the architectures of `CUDA_ARCHITECTURES` /
  `HIP_ARCHITECTURES` (default sm_86 and sm_120, and gfx1101).
- Images are not sent to Strata.

## Tuning for this machine

Besides Strata's own settings, the deployment's engine card offers these engine options:

- **Experts in RAM (GB)** and **Experts from the SSD**: how much RAM holds the experts that do not fit the cards, and reading the rest from the SSD, so a machine with little RAM still runs the model (slower).
- **Parked conversations on disk (MiB)** and **Keep parked conversations across restarts**: the conversations the RAM cannot keep go to disk instead of being dropped, and can survive an engine restart (Qwen engines).
- **Deterministic answers**: the same prompt and settings give the same answer (Qwen engines).
- **Prompt piece beside running answers (tokens)**: with several requests at once, a long prompt is read in pieces of this size and every running answer writes a token between two pieces (`--prefill-yield-tokens`, Qwen engines).
- **Qwen4 Loop adapter**: off keeps Qwen4-35B-A3B from using the Loop file beside it.
- **Inkling slot cache (MiB)** and **Inkling conversation cache (GB)**: Inkling-2-Mini's caches for conversations its slots would overwrite.

The Strata screen's **Tuning** tab calibrates the loaded model on this machine: Strata measures the settings that depend on the PC (the PCIe share of missed experts, the CPU expert threads, how the VRAM expert cache follows the conversation and the draft confidence) and keeps a value only when it beats the default by more than 3%. The model is out of service while it runs (15 to 40 minutes, the engine restarts several times) and loads again with the result.

A calibration is kept per machine, cards, model, context and images setting, on this machine only; the deployment carries nothing. When a whole Qwen3.8-Flash-Next model loads with a matching entry, its values go on the engine's command line; with none, Strata's defaults apply. Each value can also be edited by hand in the tab (empty means the default); an edit takes effect on the next load. Another model, context or set of cards needs its own calibration.
