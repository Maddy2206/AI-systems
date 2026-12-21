"""CORE (Part 5): decides what the GPU does on each step.

Static batching:      fill a batch, run it until EVERY request is done, then refill.
Continuous batching:  refill a place as soon as ONE request finishes.

With mixed output lengths, static batching leaves finished places idle.
"""
from collections import deque
from dataclasses import dataclass, field
from typing import Literal

from .cache_api import KVCache, OutOfCacheSpace  # noqa: F401  (you will need it)
from .request import Request, State  # noqa: F401  (you will need State)


@dataclass
class StepPlan:
    """prefill: the engine runs each request's full .tokens, one request at a time.
    decode:  the engine runs one token for all requests, as a single batch."""
    kind: Literal["prefill", "decode"]
    requests: list[Request] = field(default_factory=list)


class Scheduler:
    def __init__(self, cache: KVCache, max_batch_size: int,
                 policy: Literal["static", "continuous"] = "continuous"):
        self.cache = cache
        self.max_batch_size = max_batch_size
        self.policy = policy
        self.waiting: deque[Request] = deque()  # state WAITING, next to admit on the left
        self.running: list[Request] = []        # state RUNNING, oldest admission first

    def add(self, request: Request) -> None:
        self.waiting.append(request)

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def schedule(self) -> StepPlan:
        """Choose the next step. Called only when has_work() is True.

        You must guarantee:
          - Space is reserved for every request in the plan:
            cache.reserve(r.id, r.num_tokens). The same expression is right for both
            prefill and decode; see Request.num_tokens.
          - len(self.running) never exceeds max_batch_size.
          - Admission is first come, first served.
          - Admitted requests become RUNNING and are returned in a "prefill" plan.
          - A "decode" plan contains every running request.
          - "static" admits only when nothing is running.
          - The plan is never empty.

        When a running request can't get space for its next token, preempt another:
        release its cache, set it to WAITING, add 1 to num_preemptions, and put it at the
        FRONT of the queue. Its output is kept, so a later prefill rebuilds its cache.
        If one request is alone and still doesn't fit, raise OutOfCacheSpace.
        """
        # TODO(human)
        # Hints:
        #  - Decide first: admit (prefill) before decoding, or the other way round?
        #    One helps TTFT, the other helps requests that are already streaming.
        #  - Which victim loses the least work: the oldest or the newest?
        #  - Don't modify self.running while looping over it.
        #  - Trap: preempt X, then immediately re-admit X into the space you just freed.
        #    What would happen on the next step?
        raise NotImplementedError("TODO(human): Scheduler.schedule")

    def finish(self, request: Request) -> None:
        """Called by the engine when a running request is done: release its cache,
        mark it FINISHED and drop it from running."""
        # TODO(human)
        raise NotImplementedError("TODO(human): Scheduler.finish")
