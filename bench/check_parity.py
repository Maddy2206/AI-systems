"""Correctness gate: is the greedy output identical to Hugging Face, token by token?

Use fp32 for the strict check. In fp16, padding and batching can flip a near-tie, so
mismatches there are logged rather than treated as errors.
"""
import argparse
import sys

from bench.bench_hf import hf_greedy, load_hf
from bench.log_result import log_result
from bench.workloads import PARITY_PROMPTS
from mini_engine.engine import MODES, run_mode
from mini_engine.loader import DEFAULT_MODEL, DTYPES, load_model, load_tokenizer
from mini_engine.request import Request


def compare(mode, model, prompts, reference, max_new_tokens, batch_size=4) -> list[int | None]:
    """First differing token index per prompt; None means identical."""
    # Different output lengths, so that scheduling actually has something to do.
    requests = [Request(id=i, prompt=p, max_new_tokens=max(1, max_new_tokens - 7 * i))
                for i, p in enumerate(prompts)]
    run_mode(mode, model, requests, batch_size=batch_size, max_len=256, block_size=8)
    result = []
    for r, ref in zip(requests, reference):
        expected = ref[:r.max_new_tokens]
        if len(r.output) != len(expected):
            raise AssertionError(f"{mode}: request {r.id} gave {len(r.output)} tokens, not {len(expected)}")
        result.append(next((i for i, (a, b) in enumerate(zip(r.output, expected)) if a != b), None))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--dtype", default="fp32", choices=DTYPES)
    p.add_argument("--max-new-tokens", type=int, default=64)
    args = p.parse_args()

    tokenizer = load_tokenizer(args.model)
    prompts = [tokenizer(text)["input_ids"] for text in PARITY_PROMPTS]
    hf = load_hf(args.model, args.dtype)
    reference = [hf_greedy(hf, [ids], args.max_new_tokens)[0] for ids in prompts]
    del hf
    model = load_model(args.model, args.dtype)

    failed = False
    for mode in MODES:
        try:
            first_diff = compare(mode, model, prompts, reference, args.max_new_tokens)
        except NotImplementedError as e:
            print(f"SKIPPED {mode}: {e}")
            continue
        matches = sum(d is None for d in first_diff)
        print(f"{mode}: {matches}/{len(prompts)} identical, first differences: {first_diff}")
        failed |= matches < len(prompts)
        lengths = [len(ids) for ids in prompts]
        log_result(
            experiment="parity", model=args.model, dtype=args.dtype,
            batch_size=1 if mode in ("no_cache", "kv_cache") else 4,
            sequence_lengths={"prompt": {"min": min(lengths), "max": max(lengths)},
                              "output": {"max": args.max_new_tokens}},
            engine="mini-engine", engine_version=mode, config={"mode": mode},
            metrics={"prompts": len(prompts), "exact_matches": matches, "first_diff_index": first_diff})
    if failed and args.dtype == "fp32":
        sys.exit("fp32 output differs from Hugging Face. Find the bug before benchmarking.")


if __name__ == "__main__":
    main()
