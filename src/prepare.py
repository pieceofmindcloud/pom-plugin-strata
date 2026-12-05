"""Prepares a model for Strata the way Strata's own setup does, for the families whose preparation is more than one
tool: the plugin writes this file next to its run folder and starts it with the runtime's Python.

    pom_strata_prepare.py qwen4 <runtime> <shard 1> <pack>
        Qwen4-35B-A3B (setup.py, qwen4_gguf_prepare): the 40-block trunk view of the first shard
        (tools/qwen4_split_gguf.py) into <pack>/trunk40.gguf, the pack of that view (tools/iq_pack.py --compat-bf16)
        and the uniform 40 x 256 expert profile (strata_control/qwen4_family.write_uniform_profile).
    pom_strata_prepare.py inkling <runtime> <model> <pack>
        Inkling-2-Mini (setup.py, inkling_tokenizer_dir): the tokenizer the engine exports from the GGUF
        (strata-inkling --export-tokenizer), converted for Strata's server (tools/inkling_tokenizer.py) into
        <pack>/tokenizer.

Each step is skipped when its output is already there, so a preparation that stopped is resumed.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

TRUNK = "trunk40.gguf"
PROFILE = "expert-profile-40x256.bin"


def run(cmd: list[str], **kw) -> None:
    print("[pom] " + " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def qwen4(runtime: Path, shard1: Path, pack: Path) -> None:
    strata = runtime / "strata"
    pack.mkdir(parents=True, exist_ok=True)
    trunk = pack / TRUNK
    if not (trunk.is_file() and trunk.stat().st_size > 0 and trunk.stat().st_mtime >= shard1.stat().st_mtime):
        print("[pom] writing the trunk view of the model (a few minutes, one time)", flush=True)
        part = trunk.with_name(trunk.name + ".part")
        run([sys.executable, strata / "tools/qwen4_split_gguf.py", "--gguf", shard1, "--out", part])
        part.replace(trunk)
    if not (pack / "native_experts.txt").is_file() or not (pack / "tokenizer/vocab.json").is_file():
        run([sys.executable, strata / "tools/iq_pack.py", "--gguf", trunk, "--out", pack, "--compat-bf16"])
    profile = pack / PROFILE
    if not profile.is_file():
        sys.path.insert(0, str(strata))
        from strata_control import qwen4_family
        qwen4_family.write_uniform_profile(profile)


def inkling(runtime: Path, model: Path, pack: Path) -> None:
    strata = runtime / "strata"
    out = pack / "tokenizer"
    if (out / "vocab.json").is_file() and (out / "chat_template.jinja").is_file():
        return
    raw = pack / "tokenizer-export"
    raw.mkdir(parents=True, exist_ok=True)
    engine = runtime / "engine" / ("strata-inkling.exe" if os.name == "nt" else "strata-inkling")
    run([engine, "--export-tokenizer", model, raw], cwd=str(engine.parent))
    tok = raw / "tokenizer.hf.json"
    if not tok.is_file():
        tok = raw / "tokenizer.json"
    template = raw / "chat_template.jinja"
    if not (tok.is_file() and template.is_file()):
        sys.exit(f"strata-inkling exported no tokenizer and chat template from {model} into {raw}")
    sys.path.insert(0, str(strata / "tools"))
    import inkling_tokenizer
    inkling_tokenizer.convert_files(tok, template, out)


def main(argv: list[str]) -> int:
    if len(argv) != 5 or argv[1] not in ("qwen4", "inkling"):
        print(__doc__, file=sys.stderr)
        return 2
    kind, runtime, model, pack = argv[1], Path(argv[2]), Path(argv[3]), Path(argv[4])
    (qwen4 if kind == "qwen4" else inkling)(runtime, model, pack)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
