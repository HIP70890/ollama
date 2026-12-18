#!/usr/bin/env python3
"""Read and write speed of one model at several context sizes.

Per context size: a prompt that fills about 80 % of the context, 256 tokens
of output, several runs. The first run includes loading and does not count;
the result is the median of the others. Every run starts with a different
first line, so the server's prompt cache does not shorten the reading.

    python3 bench.py MODEL [--url URL] [--ctx 4096,16384,32768] [--parallel 1]

With --parallel N, N connections send at the same time; the server must run
with OLLAMA_NUM_PARALLEL >= N for that to mean anything.
"""

import argparse
import json
import statistics
import sys
import threading
import time

import common

FILL = 0.8
NUM_PREDICT = 256


def median(values):
    values = [v for v in values if v is not None]
    return round(statistics.median(values), 1) if values else None


def one_run(url, model, ctx, parallel, run):
    body = common.filler_prompt(int(ctx * FILL))
    results, errors = [None] * parallel, []

    def work(slot):
        try:
            results[slot] = common.rates(common.stream_generate(url, {
                "model": model, "think": False,
                "prompt": f"Run {run}, connection {slot}. {body}\n\nSummarise the text above.",
                "options": common.SAMPLING | {"num_ctx": ctx, "num_predict": NUM_PREDICT},
            }))
        except Exception as exc:
            errors.append(repr(exc))

    threads = [threading.Thread(target=work, args=(i,)) for i in range(parallel)]
    start = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise RuntimeError("; ".join(errors))
    return results, time.monotonic() - start


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("model")
    p.add_argument("--url", default=common.DEFAULT_URL)
    p.add_argument("--ctx", default="4096,16384,32768")
    p.add_argument("--parallel", type=int, default=1)
    p.add_argument("--runs", type=int, default=3)
    args = p.parse_args(argv)
    if args.runs < 2:
        p.error("--runs must be at least 2 (the first run does not count)")

    out = {"model": args.model, "parallel": args.parallel, "contexts": []}
    for ctx in (int(c) for c in args.ctx.split(",")):
        common.load_model(args.url, args.model, ctx)
        entry = {"num_ctx": ctx} | common.require_full_gpu(args.url, args.model)
        counted, walls = [], []
        for run in range(args.runs):
            results, wall = one_run(args.url, args.model, ctx, args.parallel, run)
            if run:
                counted.append(results)
                walls.append(wall)
        flat = [r for results in counted for r in results]
        entry |= {
            "prompt_tok": median(r["prompt_tok"] for r in flat),
            "prompt_tps": median(r["prompt_tps"] for r in flat),
            "gen_tps": median(r["gen_tps"] for r in flat),
            "ttft_s": median(r["ttft_s"] for r in flat),
            "wall_s": median(walls),
        }
        if args.parallel > 1:
            entry["gen_tps_sum"] = median(
                sum(r["gen_tps"] or 0 for r in results) for results in counted)
        out["contexts"].append(entry)
        print(json.dumps(entry), file=sys.stderr, flush=True)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
