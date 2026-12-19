"""Shared measuring code, so both engines are timed in exactly the same way."""
import statistics

import numpy as np
import torch

from bench.gpu_monitor import GpuMonitor


def summarize(requests, wall_time: float) -> dict:
    """Only requested output tokens count; padding and overshoot do not."""
    ttft = [r.first_token_time - r.arrival_time for r in requests]
    latency = [r.finish_time - r.arrival_time for r in requests]
    return {
        "throughput_tok_s": sum(r.max_new_tokens for r in requests) / wall_time,
        "wall_time_s": wall_time,
        "ttft_p50_s": float(np.percentile(ttft, 50)),
        "ttft_p99_s": float(np.percentile(ttft, 99)),
        "latency_p50_s": float(np.percentile(latency, 50)),
        "latency_p99_s": float(np.percentile(latency, 99)),
    }


def repeat(run_once, repeats: int) -> dict:
    """Run one discarded warm-up, then `repeats` measured runs.

    run_once() returns a flat metrics dict. The result holds the median of every metric,
    plus all individual runs so that the spread stays visible.
    """
    run_once()
    cuda = torch.cuda.is_available()
    runs = []
    for _ in range(repeats):
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        with GpuMonitor() as monitor:
            metrics = run_once()
        metrics["gpu_util_mean_pct"] = monitor.mean_util
        metrics["peak_memory_mb"] = torch.cuda.max_memory_allocated() / 2**20 if cuda else None
        runs.append(metrics)
    median = {key: None if any(r[key] is None for r in runs) else statistics.median(r[key] for r in runs)
              for key in runs[0]}
    return {**median, "runs": runs}
