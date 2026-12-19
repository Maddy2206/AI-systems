import random

import pytest

pytest.importorskip("torch")
from mini_engine.block_allocator import BlockAllocator
from mini_engine.cache_api import OutOfCacheSpace


def test_blocks_needed_rounds_up():
    a = BlockAllocator(num_blocks=8, block_size=4)
    assert [a.blocks_needed(n) for n in (0, 1, 4, 5, 8, 9)] == [0, 1, 1, 2, 2, 3]


def test_growing_keeps_existing_blocks_in_order():
    a = BlockAllocator(8, 4)
    a.ensure(0, 5)
    before = list(a.table(0))
    a.ensure(0, 8)  # still fits in two blocks
    assert a.table(0) == before
    a.ensure(0, 9)
    assert a.table(0)[:2] == before and len(a.table(0)) == 3
    a.ensure(0, 1)  # never shrinks
    assert len(a.table(0)) == 3


def test_failed_ensure_changes_nothing():
    a = BlockAllocator(3, 4)
    a.ensure(0, 4)
    assert not a.can_ensure(1, 12)
    with pytest.raises(OutOfCacheSpace):
        a.ensure(1, 12)
    assert a.num_free == 2
    assert a.can_ensure(1, 8)


def test_free_returns_blocks_and_rejects_double_free():
    a = BlockAllocator(4, 4)
    a.ensure(0, 16)
    assert a.num_free == 0
    a.free(0)
    assert a.num_free == 4
    with pytest.raises(KeyError):
        a.free(0)


def test_random_operations_never_share_or_leak_blocks():
    a, rng, sizes = BlockAllocator(32, 4), random.Random(0), {}
    for _ in range(2000):
        seq = rng.randrange(10)
        if seq in sizes and rng.random() < 0.4:
            a.free(seq)
            del sizes[seq]
        else:
            want = sizes.get(seq, 0) + rng.randint(1, 12)
            if a.can_ensure(seq, want):
                a.ensure(seq, want)
                sizes[seq] = want
        owned = [b for s in sizes for b in a.table(s)]
        assert len(owned) == len(set(owned))
        assert len(owned) + a.num_free == 32
        assert all(0 <= b < 32 for b in owned)
