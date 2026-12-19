"""Request generators, seeded so that every engine sees identical work."""
import random

from mini_engine.request import Request

# name -> ((min, max) prompt tokens, (min, max) output tokens)
WORKLOADS = {
    "uniform": ((128, 128), (128, 128)),
    "mixed": ((16, 512), (16, 256)),
}
MAX_LEN = 768  # longest possible "mixed" request

PARITY_PROMPTS = [
    "The capital of France is",
    "Write a Python function that returns the n-th Fibonacci number.",
    "Explain in one paragraph why the sky is blue.",
    "List three differences between a process and a thread, with a short example of each.",
    "Once upon a time, in a village by the sea,",
    "Translate to Spanish: Where is the train station?",
]


def make_requests(workload: str, num_requests: int, seed: int = 0) -> list[Request]:
    """Random token ids. Fine for timing, because speed depends on lengths and not on
    content. Correctness is checked separately with real prompts."""
    prompt_range, output_range = WORKLOADS[workload]
    rng = random.Random(seed)
    return [
        Request(id=i, prompt=[rng.randrange(1000, 50000) for _ in range(rng.randint(*prompt_range))],
                max_new_tokens=rng.randint(*output_range))
        for i in range(num_requests)
    ]


def describe_lengths(requests: list[Request]) -> dict:
    def summary(values):
        return {"min": min(values), "max": max(values), "mean": sum(values) / len(values)}
    return {"prompt": summary([len(r.prompt) for r in requests]),
            "output": summary([r.max_new_tokens for r in requests])}
