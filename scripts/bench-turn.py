#!/usr/bin/env python3
"""Measure 60 append-only micro-turns against a running Strata bridge.

Run from the node/container that can reach the bridge's loopback port. Set the
bridge token in STRATA_TURN_TOKEN (do not pass credentials on the command line):

  STRATA_TURN_TOKEN=... python3 scripts/bench-turn.py \\
    --base-url http://127.0.0.1:PORT --model qwen3.8-flash-next

The script uses only Python's standard library and reports end-to-end route
latency, cached tokens, route-reported timings, retries and token usage.
"""

import argparse
import json
import math
import os
import statistics
import sys
import time
import urllib.error
import urllib.request


SYSTEM = (
    "You are in an experimental micro-turn conversation. Every 0.6 seconds, "
    "you get the latest speech slice or <no voice>. Reply with at most three "
    "words to say now, or exactly <listen> when you should keep listening. "
    "Do not explain."
)


def post_turn(base_url, token, body, timeout):
    request = urllib.request.Request(
        base_url.rstrip("/") + "/pom/route/turn",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        details = error.read().decode("utf-8", "replace")
        raise RuntimeError(f"turn route returned HTTP {error.code}: {details[:500]}") from error


def percentile(values, fraction):
    ordered = sorted(values)
    rank = max(1, math.ceil(fraction * len(ordered)))
    return ordered[rank - 1]


def run(args):
    token = os.environ.get(args.token_env, "")
    if not token:
        raise RuntimeError(f"set the bridge credential in ${args.token_env}")
    if args.ticks < 1 or args.max_tokens < 1:
        raise ValueError("--ticks and --max-tokens must be positive")

    messages = [{"role": "system", "content": SYSTEM}]
    latencies, cached_tokens = [], []
    prompt_ms = decode_ms = total_prompt = total_completion = retries = 0
    for tick in range(args.ticks):
        heard = ("I'm thinking about what to do next." if tick % 4 == 0 else
                 "<no voice>" if tick % 4 == 1 else
                 "Should I keep going?" if tick % 4 == 2 else "<no voice>")
        messages.append({"role": "user", "content": heard})
        body = {
            "model": args.model,
            "messages": messages,
            "max_tokens": args.max_tokens,
            "temperature": 0,
            "listen_threshold": args.listen_threshold,
            "listen_prefix": args.listen_prefix,
            "session_id": args.session_id,
        }
        started = time.perf_counter()
        answer = post_turn(args.base_url, token, body, args.timeout)
        latencies.append((time.perf_counter() - started) * 1000)
        if not isinstance(answer.get("text"), str):
            raise RuntimeError(f"tick {tick}: route returned no text")
        cached_tokens.append(answer.get("cached_tokens", 0))
        total_prompt += answer.get("prompt_tokens", 0)
        total_completion += answer.get("completion_tokens", 0)
        timings = answer.get("timings") or {}
        prompt_ms += timings.get("prompt_ms", 0)
        decode_ms += timings.get("decode_ms", 0)
        retries += max(0, answer.get("attempts", 1) - 1)
        messages.append({"role": "assistant", "content": answer["text"]})
        if (tick + 1) % 10 == 0:
            print(f"completed {tick + 1}/{args.ticks} ticks", file=sys.stderr, flush=True)

    print(json.dumps({
        "model": args.model,
        "session_id": args.session_id,
        "ticks": args.ticks,
        "max_tokens": args.max_tokens,
        "top_logprobs": 20,
        "listen_threshold": args.listen_threshold,
        "retry_ticks": retries,
        "retry_rate": retries / args.ticks,
        "median_total_ms": round(statistics.median(latencies), 1),
        "p90_total_ms": round(percentile(latencies, 0.90), 1),
        "median_cached_tokens_per_tick": statistics.median(cached_tokens),
        "total_cached_tokens": sum(cached_tokens),
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_completion,
        "reported_prompt_ms_all_ticks": round(prompt_ms, 1),
        "reported_decode_ms_all_ticks": round(decode_ms, 1),
    }, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True, help="loopback URL of the Strata bridge")
    parser.add_argument("--model", required=True, help="the served model id")
    parser.add_argument("--ticks", type=int, default=60)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--listen-threshold", type=float, default=0.3)
    parser.add_argument("--listen-prefix", default="<")
    parser.add_argument("--session-id", default="strata-turn-bench")
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--token-env", default="STRATA_TURN_TOKEN",
                        help="environment variable holding the loopback bridge token")
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as error:
        parser.exit(1, f"bench-turn: {error}\n")


if __name__ == "__main__":
    main()
