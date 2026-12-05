#!/usr/bin/env python3
"""Strata's community benchmark, through the POM's OpenAI API.

The same requests as Strata's unchanged community benchmark.py
(bench/results/2026-09-30-community-rtx-5090/benchmark.py): a warm-up, then for
each target prompt size a few fresh prompts (a nonce before the filler, so no
earlier prompt can be reused), counted with the model's own tokenizer and chat
template. They go to the POM gateway's /v1/chat/completions instead of
Strata's server, and the timings come from the answer's x_pom.timings instead
of Strata's /metrics. The rest of the arithmetic is the original's, so a
summary.json from each can be read side by side (--compare).

    python3 scripts/pom_benchmark.py --url http://127.0.0.1:8080 \\
        --admin-password admin --pack <strata pack> --out <dir>

--root is a Strata source or runtime folder (the one with serve/ and
tools/strata_tokenizer.py); --pack is the model's Strata pack, whose
tokenizer/ counts the prompt tokens.
"""
import argparse
import hashlib
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "build" / "runtime" / "strata"


def http(url, body=None, headers=None, timeout=30):
    data = None if body is None else json.dumps(body).encode()
    wire = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(wire, timeout=timeout) as response:
        return json.load(response)


def api_key(args):
    """The key the POM's own chat uses: an active key minted by that node."""
    if args.api_key:
        return args.api_key
    if os.environ.get("POM_API_KEY"):
        return os.environ["POM_API_KEY"]
    if not args.admin_password:
        raise SystemExit("give --api-key, POM_API_KEY or --admin-password (to ask the node for its chat key)")
    issued = http(args.url + "/api/ui/chat-key", {}, {"X-POM-Access-Token": args.admin_password})
    if not isinstance(issued.get("key"), str):
        raise SystemExit(f"the node gave no chat key: {issued}")
    return issued["key"]


def rate(tokens, ms):
    return tokens / (ms / 1000) if tokens and ms else None


def stats(values):
    values = [v for v in values if v is not None]
    if not values:
        return {"median": None, "min": None, "max": None}
    return {"median": statistics.median(values), "min": min(values), "max": max(values)}


def fmt(value, digits=1):
    return "-" if value is None else f"{value:,.{digits}f}"


def print_table(groups, compare=None):
    rows = [("prompt tok/s", "prefill_tok_s"), ("decode tok/s", "decode_tok_s"), ("TTFT s (client)", "client_ttft_s"),
            ("elapsed s (client)", "client_elapsed_s"), ("output tokens", "output_tokens")]
    for target, values in groups.items():
        print(f"\n== {int(target):,} prompt tokens (median, min-max)")
        other = (compare or {}).get(target)
        head = f"{'':22}{'POM':>26}" + (f"{'Strata direct':>26}" if other else "")
        print(head)
        for label, key in rows:
            mine = values.get(key, {})
            line = f"{label:22}{fmt(mine.get('median')):>12} ({fmt(mine.get('min'))}-{fmt(mine.get('max'))})"
            if other and key in other:
                theirs = other[key]
                line += f"{fmt(theirs.get('median')):>12} ({fmt(theirs.get('min'))}-{fmt(theirs.get('max'))})"
            print(line)
        accepted = values.get("mtp_acceptance", {}).get("median")
        if accepted is not None:
            print(f"{'MTP drafts accepted':22}{fmt(100 * accepted):>12} %")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8080", help="the POM gateway")
    parser.add_argument("--api-key")
    parser.add_argument("--admin-password", help="asks the node for its chat key with this access password")
    parser.add_argument("--model", help="the model id the POM serves (default: the first of /v1/models)")
    parser.add_argument("--out", type=Path, default=Path("pom-bench-results"))
    parser.add_argument("--targets", default="4096,32768,128000")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--strict", action="store_true",
                        help="stop when the POM counts other prompt tokens than the tokenizer (the original always stops)")
    parser.add_argument("--compare", type=Path, help="a summary.json of Strata's own benchmark.py, printed beside")
    parser.add_argument("--dry-run", action="store_true", help="build and count the prompts, send nothing")
    args = parser.parse_args()
    args.url = args.url.rstrip("/")
    args.out.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(args.root), str(args.root / "tools")]
    from strata_tokenizer import Tokenizer
    from serve.frontend import ChatTemplate, openai_to_messages
    directory = args.pack / "tokenizer"
    vocab = json.loads((directory / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for token, number in vocab.items():
        tokens[number] = token
    tokenizer = Tokenizer(tokens, (directory / "merges.txt").read_text(encoding="utf-8").splitlines(),
                          json.loads((directory / "token_type.json").read_text(encoding="utf-8")))
    template = ChatTemplate(directory / "chat_template.jinja")

    headers = {}
    model = args.model or "strata"
    if not args.dry_run:
        headers = {"Authorization": "Bearer " + api_key(args)}
        if not args.model:
            served = http(args.url + "/v1/models", headers=headers).get("data", [])
            if not served:
                raise SystemExit("the POM serves no model: deploy one first")
            model = served[0]["id"]
        (args.out / "initial-models.json").write_text(
            json.dumps(http(args.url + "/v1/models", headers=headers), indent=2) + "\n")
    print("model", model, flush=True)
    rows = []

    def request(content, maximum=256):
        return {"model": model, "messages": [{"role": "user", "content": content}],
                "temperature": 0, "reasoning_effort": "none", "max_tokens": maximum,
                "stream": True, "stream_options": {"include_usage": True}}

    def count(req):
        messages, tools, kwargs = openai_to_messages(req)
        return len(tokenizer.encode(template.render(messages, tools, **kwargs), parse_special=True))

    def perform(label, req, expected=None):
        body = json.dumps(req).encode()
        (args.out / (label + "-request.json")).write_bytes(body + b"\n")
        print("start", label, "tokens", expected, flush=True)
        if args.dry_run:
            return None
        chunks, texts, first, finish = [], [], None, None
        started = time.perf_counter()
        wire = urllib.request.Request(args.url + "/v1/chat/completions", data=body,
                                      headers={"Content-Type": "application/json", **headers})
        try:
            with urllib.request.urlopen(wire, timeout=1800) as response:
                for line in response:
                    if not line.startswith(b"data: "):
                        continue
                    payload = line[6:].strip()
                    if payload == b"[DONE]":
                        break
                    chunk = json.loads(payload)
                    chunks.append(chunk)
                    for choice in chunk.get("choices", []):
                        delta = choice.get("delta", {})
                        text = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                        if text:
                            first = first if first is not None else time.perf_counter() - started
                            texts.append(text)
                        finish = choice.get("finish_reason") or finish
        except urllib.error.HTTPError as error:
            raise RuntimeError(f"{label}: HTTP {error.code}: {error.read()[:400]!r}") from None
        elapsed = time.perf_counter() - started
        usage = next((chunk["usage"] for chunk in reversed(chunks) if chunk.get("usage")), {})
        pom = next((chunk["x_pom"] for chunk in reversed(chunks) if chunk.get("x_pom")), {})
        timings = pom.get("timings") or {}
        trace = pom.get("trace") or {}
        prompt_tokens = usage.get("prompt_tokens")
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        # Strata's /metrics fields, from the POM's own measurement of the same request
        engine = {
            "prompt_tokens": prompt_tokens,
            "reused": cached,
            "engine_generated": usage.get("completion_tokens"),
            "prompt_ms": timings.get("prefill_ms"),
            "prefill_tokens": timings.get("prefill_tokens"),
            "decode_ms": timings.get("generation_ms"),
            "decode_tokens": timings.get("generation_tokens"),
            "server_ttft_ms": timings.get("server_ttft_ms"),
            "mtp_acceptance_rate": trace.get("mtp_acceptance_rate"),
        }
        row = {"label": label, "expected_prompt_tokens": expected,
               "request_sha256": hashlib.sha256(body).hexdigest(),
               "client_ttft_s": first, "client_elapsed_s": elapsed, "finish_reason": finish,
               "usage": usage, "engine": engine, "x_pom": pom, "text": "".join(texts)}
        if expected is not None and prompt_tokens != expected:
            message = f"token count mismatch: {expected} vs {prompt_tokens}"
            if args.strict:
                raise RuntimeError(message)
            print("warning", label, message, flush=True)
            row["count_mismatch"] = message
        if not texts:
            raise RuntimeError(f"no text received for {label}")
        if pom.get("partial"):
            print("warning", label, "the POM marked the answer partial:", pom.get("error"), flush=True)
        (args.out / (label + "-raw.json")).write_text(json.dumps({"chunks": chunks, "row": row}, indent=2) + "\n")
        rows.append(row)
        (args.out / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
        print("done", label, json.dumps({"ttft_s": first, "elapsed_s": elapsed, "engine": engine}), flush=True)
        return row

    perform("warmup", request("Reply with exactly the word READY.", 16))
    # Each nonce occurs before the filler so previous long prompts cannot be reused.
    filler = "\n".join(f"def task_{i:05d}(value: int) -> int: return (value * {(i % 97) + 1} + {i}) % 100003"
                       for i in range(12000))
    ending = ("\n\nWrite a detailed explanation of the code above. Discuss deterministic integer transforms, "
              "modulo arithmetic, testing, naming, complexity, and maintainability. Write at least 600 words.")
    for target in map(int, args.targets.split(",")):
        for run in range(1, args.runs + 1):
            prefix = f"Benchmark nonce: series-{target}-trial-{run}.\nReview this synthetic Python module:\n"
            lo, hi = 0, len(filler)
            while lo < hi:
                middle = (lo + hi + 1) // 2
                if count(request(prefix + filler[:middle] + ending)) <= target:
                    lo = middle
                else:
                    hi = middle - 1
            req = request(prefix + filler[:lo] + ending)
            actual = count(req)
            if actual < target - 20 or actual > target:
                raise RuntimeError(f"could not construct target {target}: {actual}")
            perform(f"tokens-{target}-run-{run}", req, actual)
    if args.dry_run:
        print("dry run: requests written to", args.out, flush=True)
        return
    measured = [row for row in rows if row["label"] != "warmup"]
    groups = {}
    for target in map(int, args.targets.split(",")):
        subset = [r for r in measured if r["label"].startswith(f"tokens-{target}-")]
        values = {
            "prompt_tokens": [r["engine"]["prompt_tokens"] for r in subset],
            "cached_tokens": [r["engine"].get("reused", 0) for r in subset],
            "output_tokens": [r["engine"]["engine_generated"] for r in subset],
            "client_ttft_s": [r["client_ttft_s"] for r in subset],
            "client_elapsed_s": [r["client_elapsed_s"] for r in subset],
            # (the original divides the tokens the engine read by its prompt time; the POM reports the tokens it read)
            "prefill_tok_s": [rate(r["engine"]["prefill_tokens"]
                                   or (r["engine"]["prompt_tokens"] or 0) - (r["engine"].get("reused") or 0),
                                   r["engine"]["prompt_ms"]) for r in subset],
            "decode_tok_s": [rate(r["engine"]["decode_tokens"] or r["engine"]["engine_generated"],
                                  r["engine"]["decode_ms"]) for r in subset],
            "mtp_acceptance": [r["engine"].get("mtp_acceptance_rate") for r in subset],
        }
        groups[str(target)] = {key: stats(v) for key, v in values.items()}
    (args.out / "summary.json").write_text(json.dumps(groups, indent=2) + "\n")
    print("summary", json.dumps(groups), flush=True)
    compare = json.loads(args.compare.read_text()) if args.compare else None
    print_table(groups, compare)


if __name__ == "__main__":
    main()
