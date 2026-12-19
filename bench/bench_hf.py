"""Baseline: Hugging Face generate() with static, left-padded batches."""
import argparse
import time

import torch
import transformers
from transformers import AutoModelForCausalLM, GenerationConfig, StoppingCriteria, StoppingCriteriaList

from bench.log_result import log_result
from bench.measure import repeat, summarize
from bench.workloads import WORKLOADS, describe_lengths, make_requests
from mini_engine.loader import DEFAULT_MODEL, DTYPES, default_device

PAD_ID = 0  # masked out, so the value does not matter


def load_hf(name: str, dtype: str):
    # Pass the dtype while loading. Calling .to(fp16) later would also convert the RoPE
    # frequency buffer and lose precision.
    try:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=DTYPES[dtype])
    except TypeError:  # older transformers versions
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=DTYPES[dtype])
    return model.to(default_device()).eval()


class FirstTokenClock(StoppingCriteria):
    """Never stops anything; records when the first new token exists."""

    def __init__(self):
        self.time = None

    def __call__(self, input_ids, scores, **kwargs):
        if self.time is None:
            if input_ids.is_cuda:
                torch.cuda.synchronize()
            self.time = time.perf_counter()
        return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)


@torch.inference_mode()
def hf_greedy(model, prompts: list[list[int]], max_new_tokens: int, clock=None) -> list[list[int]]:
    """Plain greedy decoding of exactly max_new_tokens tokens per prompt."""
    width = max(len(p) for p in prompts)
    ids = torch.tensor([[PAD_ID] * (width - len(p)) + p for p in prompts], device=model.device)
    mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device=model.device)
    # Qwen ships a default repetition penalty and sampling settings. Replace them, or this
    # is not greedy decoding. eos_token_id=None keeps output lengths fixed.
    cfg = GenerationConfig(do_sample=False, max_new_tokens=max_new_tokens, repetition_penalty=1.0,
                           eos_token_id=None, pad_token_id=PAD_ID, use_cache=True)
    model.generation_config = cfg
    criteria = StoppingCriteriaList([clock] if clock else [])
    out = model.generate(ids, attention_mask=mask, generation_config=cfg, stopping_criteria=criteria)
    return out[:, width:].tolist()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--dtype", default="fp16", choices=DTYPES)
    p.add_argument("--workload", default="mixed", choices=WORKLOADS)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-requests", type=int, default=64)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    model = load_hf(args.model, args.dtype)

    def run_once():
        requests = make_requests(args.workload, args.num_requests)
        start = time.perf_counter()
        for i in range(0, len(requests), args.batch_size):
            batch = requests[i:i + args.batch_size]
            clock = FirstTokenClock()
            # A static batch runs until its longest request is done.
            hf_greedy(model, [r.prompt for r in batch], max(r.max_new_tokens for r in batch), clock)
            end = time.perf_counter()
            for r in batch:
                r.arrival_time, r.first_token_time, r.finish_time = start, clock.time, end
        return summarize(requests, time.perf_counter() - start)

    metrics = repeat(run_once, args.repeats)
    path = log_result(
        experiment="throughput", model=args.model, dtype=args.dtype, batch_size=args.batch_size,
        sequence_lengths=describe_lengths(make_requests(args.workload, args.num_requests)),
        engine="hf-generate", engine_version=transformers.__version__, metrics=metrics,
        config={"mode": "hf_static", "workload": args.workload, "num_requests": args.num_requests,
                "torch": torch.__version__})
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
