#!/usr/bin/env python3
"""Sustained load on one model, with a repeatability check.

Sends a fixed set of prompts in turn until the time is up. With temperature 0
and a fixed seed the same prompt must give the same text every time; a
different text counts as a mismatch (a sign of computation or memory errors,
if the backend is repeatable at all: establish that with a short run first).

The server keeps evaluated prompts in a cache and may restore a prompt from
it, fully or from a checkpoint. An answer that continues from restored state
may differ from one after a fresh evaluation without any error, so the two
cases are compared separately ("cached" in the log). A warm-up request with
a prompt that cannot be in the cache measures the speed of a fresh
evaluation first. The log holds the start of each answer's SHA-256.

    python3 soak.py MODEL --minutes 10 [--url URL] [--log FILE.jsonl]

Exit codes: 0 ok, 1 request failed, 3 mismatches. SIGTERM or Ctrl-C closes
the connection, which stops the generation on the server, and prints the
summary.
"""

import argparse
import hashlib
import json
import signal
import statistics
import sys
import time

import common


class Stop(Exception):
    pass


def _stop(signum, frame):
    raise Stop


def from_cache(r, fresh_ns_per_token):
    """True if the server restored this prompt from its cache, fully or from
    a checkpoint: it reports the full token count, but needed less than half
    the time per token of a fresh evaluation."""
    count = r.get("prompt_eval_count") or 0
    if not count or not fresh_ns_per_token:
        return False
    return r.get("prompt_eval_duration", 0) / count < 0.5 * fresh_ns_per_token


def prompts(count, tokens):
    """Prompts that differ from the first character on, so that the server's
    prompt cache never shortens the evaluation."""
    body = common.filler_prompt(tokens)
    return [
        f"Text {i + 1}. {body}\n\nWrite a detailed essay about the town described "
        f"above, in {i + 3} sections."
        for i in range(count)
    ]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("model")
    p.add_argument("--minutes", type=float, required=True)
    p.add_argument("--url", default=common.DEFAULT_URL)
    p.add_argument("--num-ctx", type=int, default=16384)
    p.add_argument("--num-predict", type=int, default=512)
    p.add_argument("--prompts", type=int, default=8)
    p.add_argument("--prompt-tokens", type=int, default=2000)
    p.add_argument("--log", help="one JSON line per request")
    args = p.parse_args(argv)

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    options = common.SAMPLING | {"num_ctx": args.num_ctx, "num_predict": args.num_predict}
    todo = prompts(args.prompts, args.prompt_tokens)
    reference, speeds = {}, []
    requests = mismatches = 0
    ended, error, gpu = "time", None, None
    log = open(args.log, "a", encoding="utf-8") if args.log else None
    start = time.monotonic()
    try:
        common.load_model(args.url, args.model, args.num_ctx)
        gpu = common.require_full_gpu(args.url, args.model)
        print(f"{args.model}: {gpu['vram_gib']} GiB in VRAM, context {args.num_ctx}",
              flush=True)
        # Never seen before, so certainly evaluated afresh; not part of the count
        warm = common.stream_generate(args.url, {
            "model": args.model, "think": False,
            "prompt": f"Warm-up {time.time_ns()}. {common.filler_prompt(args.prompt_tokens)}",
            "options": options | {"num_predict": 16}})
        fresh = warm.get("prompt_eval_duration", 0) / max(warm.get("prompt_eval_count") or 1, 1)
        while time.monotonic() - start < args.minutes * 60:
            index = requests % len(todo)
            r = common.stream_generate(args.url, {
                "model": args.model, "prompt": todo[index], "think": False,
                "options": options})
            digest = hashlib.sha256(r["text"].encode()).hexdigest()
            cached = from_cache(r, fresh)
            match = reference.setdefault((index, cached), digest) == digest
            requests += 1
            mismatches += not match
            rate = common.rates(r)
            if rate["gen_tps"]:
                speeds.append(rate["gen_tps"])
            entry = {"t": round(time.monotonic() - start, 1), "prompt": index,
                     "cached": cached, "match": match, "sha": digest[:12]} | rate
            line = json.dumps(entry)
            print(line, flush=True)
            if log:
                log.write(line + "\n")
                log.flush()
    except Stop:
        ended = "signal"
    except Exception as exc:  # any failed request ends the run
        ended, error = "error", repr(exc)
    finally:
        if log:
            log.close()

    summary = {
        "model": args.model, "ended": ended, "error": error,
        "minutes": round((time.monotonic() - start) / 60, 1),
        "requests": requests, "mismatches": mismatches,
        "gen_tps_min": min(speeds, default=None),
        "gen_tps_median": statistics.median(speeds) if speeds else None,
        "gen_tps_max": max(speeds, default=None),
    } | (gpu or {})
    print(json.dumps(summary, indent=1), flush=True)
    if error:
        return 1
    return 3 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
