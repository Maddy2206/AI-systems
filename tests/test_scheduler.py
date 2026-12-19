import pytest

from mini_engine.cache_api import OutOfCacheSpace
from mini_engine.request import Request, State
from mini_engine.scheduler import Scheduler


class FakeCache:
    """Counts tokens only, so scheduler logic is tested without a model."""

    def __init__(self, capacity):
        self.capacity, self.held = capacity, {}

    def can_reserve(self, seq_id, total):
        others = sum(n for s, n in self.held.items() if s != seq_id)
        return others + max(total, self.held.get(seq_id, 0)) <= self.capacity

    def reserve(self, seq_id, total):
        if not self.can_reserve(seq_id, total):
            raise OutOfCacheSpace
        self.held[seq_id] = max(total, self.held.get(seq_id, 0))

    def release(self, seq_id):
        del self.held[seq_id]


def drive(policy, outputs, batch=2, capacity=10_000, prompt_len=4):
    """Play the engine's part. Returns the requests and a log of (kind, ids) steps."""
    cache = FakeCache(capacity)
    scheduler = Scheduler(cache, batch, policy)
    requests = [Request(id=i, prompt=[1] * prompt_len, max_new_tokens=n) for i, n in enumerate(outputs)]
    for r in requests:
        scheduler.add(r)
    log = []
    while scheduler.has_work():
        assert len(log) < 2000, "no progress: is it preempting and re-admitting forever?"
        plan = scheduler.schedule()
        assert plan.kind in ("prefill", "decode") and plan.requests
        assert len(scheduler.running) <= batch
        if plan.kind == "decode":
            assert {r.id for r in plan.requests} == {r.id for r in scheduler.running}
        for r in plan.requests:
            assert r.state is State.RUNNING
            assert cache.held.get(r.id, 0) >= r.num_tokens, "space was not reserved"
        log.append((plan.kind, [r.id for r in plan.requests]))
        for r in list(plan.requests):
            r.record_token(0, now=float(len(log)))
            if r.done:
                scheduler.finish(r)
    assert all(r.done and r.state is State.FINISHED for r in requests)
    assert not cache.held, "finished requests must release their cache"
    return requests, log


def first_prefill(log, request_id):
    return next(i for i, (kind, ids) in enumerate(log) if kind == "prefill" and request_id in ids)


@pytest.mark.parametrize("policy", ["static", "continuous"])
def test_everything_finishes_in_fcfs_order(policy):
    requests, log = drive(policy, [5, 1, 3, 8, 2])
    starts = [first_prefill(log, r.id) for r in requests]
    assert starts == sorted(starts)


def test_static_waits_for_the_whole_batch():
    requests, log = drive("static", [10, 2, 2])
    assert first_prefill(log, 2) >= requests[0].finish_time


def test_continuous_refills_early():
    requests, log = drive("continuous", [10, 2, 2])
    assert first_prefill(log, 2) < requests[0].finish_time


def test_continuous_needs_fewer_steps_on_mixed_lengths():
    outputs = [20, 2, 2, 2, 20, 2, 2, 2]
    assert len(drive("continuous", outputs)[1]) < len(drive("static", outputs)[1])


def test_preempts_under_memory_pressure_and_still_finishes():
    # Both prompts fit, but both full sequences (2 * 14 tokens) do not.
    requests, _ = drive("continuous", [10, 10], capacity=20)
    assert sum(r.num_preemptions for r in requests) >= 1


def test_request_that_can_never_fit_raises():
    with pytest.raises(OutOfCacheSpace):
        drive("continuous", [50], capacity=10)
