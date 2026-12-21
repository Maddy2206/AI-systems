"""Runs the model around your cache and scheduler (PLUMBING).

Modes, each adding one idea to the previous:
    no_cache    recompute the whole sequence for every token     (works today)
    kv_cache    one request at a time, contiguous cache          (Part 4)
    static      batches that run until every member is done      (Part 5)
    continuous  finished requests are replaced immediately       (Part 5)
    paged       continuous batching on the paged cache           (Part 6)
"""
import time
from dataclasses import dataclass, field

import torch

from .block_allocator import PagedKVCache
from .kv_cache import ContiguousKVCache
from .request import Request
from .scheduler import Scheduler

MODES = ("no_cache", "kv_cache", "static", "continuous", "paged")


@dataclass
class RunStats:
    wall_time: float = 0.0
    decode_batch_sizes: list[int] = field(default_factory=list)
    fragmentation: list[float] = field(default_factory=list)


def build_mask(lengths: list[int], num_new: int, device):
    """positions [B, T] and mask [B, 1, T, S] for rows with different cached lengths.

    Query t of row i sits at position len_i + t and may see keys 0..len_i + t. That one
    rule gives causality and also hides the unused tail of shorter rows.
    """
    start = torch.tensor(lengths, device=device)[:, None]
    positions = start + torch.arange(num_new, device=device)[None]
    keys = torch.arange(max(lengths) + num_new, device=device)
    return positions, (keys[None, None] <= positions[..., None])[:, None]


@torch.inference_mode()
def forward_cached(model, cache, seq_ids: list[int], tokens: list[list[int]]) -> list[int]:
    """Feed the same number of new tokens per sequence; return the greedy next tokens."""
    num_new = len(tokens[0])
    positions, mask = build_mask([cache.length(s) for s in seq_ids], num_new, model.device)
    ids = torch.tensor(tokens, device=model.device)
    logits = model(ids, positions, mask, cache, seq_ids)
    cache.advance(seq_ids, num_new)
    return logits.argmax(-1).tolist()  # .tolist() waits for the GPU, so timings are real


@torch.inference_mode()
def run_no_cache(model, requests: list[Request], stats: RunStats) -> None:
    for r in requests:
        while not r.done:
            positions, mask = build_mask([0], r.num_tokens, model.device)
            ids = torch.tensor([r.tokens], device=model.device)
            token = model(ids, positions, mask).argmax(-1).item()
            r.record_token(token, time.perf_counter())
            stats.decode_batch_sizes.append(1)


def run_sequential(model, cache, requests: list[Request], stats: RunStats) -> None:
    """One request at a time. Needs your cache but not your scheduler."""
    for r in requests:
        feed = r.tokens
        while not r.done:
            cache.reserve(r.id, r.num_tokens)
            [token] = forward_cached(model, cache, [r.id], [feed])
            r.record_token(token, time.perf_counter())
            feed = [token]
            stats.decode_batch_sizes.append(1)
            stats.fragmentation.append(cache.stats().internal_fragmentation)
        cache.release(r.id)


def run_scheduled(model, cache, scheduler: Scheduler, requests: list[Request], stats: RunStats) -> None:
    for r in requests:
        scheduler.add(r)
    while scheduler.has_work():
        plan = scheduler.schedule()
        if not plan.requests:
            raise RuntimeError("the scheduler returned an empty plan while work remains")
        if plan.kind == "prefill":
            # One at a time, because prompts differ in length. A known simplification.
            for r in plan.requests:
                [token] = forward_cached(model, cache, [r.id], [r.tokens])
                r.record_token(token, time.perf_counter())
        else:
            batch = plan.requests
            tokens = forward_cached(model, cache, [r.id for r in batch], [[r.output[-1]] for r in batch])
            now = time.perf_counter()
            for r, token in zip(batch, tokens):
                r.record_token(token, now)
            stats.decode_batch_sizes.append(len(batch))
        stats.fragmentation.append(cache.stats().internal_fragmentation)
        for r in list(plan.requests):
            if r.done:
                scheduler.finish(r)


def run_mode(mode: str, model, requests: list[Request], *, batch_size: int = 8, max_len: int = 1024,
             kv_token_budget: int | None = None, block_size: int = 16) -> RunStats:
    """Run all requests to completion. Every request arrives at time zero.

    kv_token_budget sizes the paged pool. It defaults to batch_size * max_len, the same
    memory that the contiguous cache uses.
    """
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}, choose from {MODES}")
    longest = max(len(r.prompt) + r.max_new_tokens for r in requests)
    if longest > max_len:
        raise ValueError(f"a request needs {longest} tokens but max_len is {max_len}")

    cfg = model.cfg
    common = dict(num_layers=cfg.num_hidden_layers, num_kv_heads=cfg.num_key_value_heads,
                  head_dim=cfg.head_dim, dtype=model.dtype, device=model.device)
    cache = None
    if mode == "paged":
        budget = kv_token_budget or batch_size * max_len
        cache = PagedKVCache(num_blocks=budget // block_size, block_size=block_size, **common)
    elif mode != "no_cache":
        slots = 1 if mode == "kv_cache" else batch_size
        cache = ContiguousKVCache(num_slots=slots, max_len=max_len, **common)

    stats = RunStats()
    start = time.perf_counter()
    for r in requests:
        r.arrival_time = start
    if mode == "no_cache":
        run_no_cache(model, requests, stats)
    elif mode == "kv_cache":
        run_sequential(model, cache, requests, stats)
    else:
        policy = "static" if mode == "static" else "continuous"
        run_scheduled(model, cache, Scheduler(cache, batch_size, policy), requests, stats)
    stats.wall_time = time.perf_counter() - start
    return stats
