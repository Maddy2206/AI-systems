"""Benchmark one mode of the mini engine. Exits with code 3 if its CORE code is missing."""
import argparse
import sys

import torch

from bench.log_result import log_result
from bench.measure import repeat, summarize
from bench.workloads import MAX_LEN, WORKLOADS, describe_lengths, make_requests
from mini_engine.engine import MODES, run_mode
from mini_engine.loader import DEFAULT_MODEL, DTYPES, load_model

EXIT_NOT_IMPLEMENTED = 3


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", required=True, choices=MODES)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--dtype", default="fp16", choices=DTYPES)
    p.add_argument("--workload", default="mixed", choices=WORKLOADS)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-requests", type=int, default=64)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--block-size", type=int, default=16)
    p.add_argument("--kv-token-budget", type=int, default=None,
                   help="paged pool size in tokens (default: batch size * max_len)")
    args = p.parse_args()
    batch_size = 1 if args.mode in ("no_cache", "kv_cache") else args.batch_size
    model = load_model(args.model, args.dtype)

    def run_once():
        requests = make_requests(args.workload, args.num_requests)
        stats = run_mode(args.mode, model, requests, batch_size=batch_size, max_len=MAX_LEN,
                         kv_token_budget=args.kv_token_budget, block_size=args.block_size)
        frag, sizes = stats.fragmentation, stats.decode_batch_sizes
        return {
            **summarize(requests, stats.wall_time),
            "kv_internal_fragmentation_mean": sum(frag) / len(frag) if frag else None,
            "decode_batch_size_mean": sum(sizes) / len(sizes) if sizes else None,
            "preemptions": sum(r.num_preemptions for r in requests),
        }

    try:
        metrics = repeat(run_once, args.repeats)
    except NotImplementedError as e:
        print(f"SKIPPED {args.mode}: {e}")
        sys.exit(EXIT_NOT_IMPLEMENTED)

    budget = None
    if args.mode != "no_cache":
        budget = batch_size * MAX_LEN
        if args.mode == "paged" and args.kv_token_budget:
            budget = args.kv_token_budget
    path = log_result(
        experiment="throughput", model=args.model, dtype=args.dtype, batch_size=batch_size,
        sequence_lengths=describe_lengths(make_requests(args.workload, args.num_requests)),
        engine="mini-engine", engine_version=args.mode, metrics=metrics,
        config={"mode": args.mode, "workload": args.workload, "num_requests": args.num_requests,
                "kv_token_budget": budget, "block_size": args.block_size if args.mode == "paged" else None,
                "torch": torch.__version__})
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
