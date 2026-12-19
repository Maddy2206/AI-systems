"""Both caches must behave the same, so they share these tests."""
import pytest

torch = pytest.importorskip("torch")
from mini_engine.block_allocator import PagedKVCache
from mini_engine.cache_api import OutOfCacheSpace
from mini_engine.kv_cache import ContiguousKVCache

LAYERS, HEADS, DIM = 2, 2, 3


def make(kind):
    common = dict(num_layers=LAYERS, num_kv_heads=HEADS, head_dim=DIM, dtype=torch.float32, device="cpu")
    if kind == "contiguous":
        return ContiguousKVCache(num_slots=3, max_len=16, **common)
    return PagedKVCache(num_blocks=12, block_size=4, **common)


both = pytest.mark.parametrize("kind", ["contiguous", "paged"])


def step(cache, reference, seq_ids, num_new):
    """One engine step with random data, compared against plain concatenation."""
    for s in seq_ids:
        reference.setdefault(s, [(torch.zeros(HEADS, 0, DIM),) * 2 for _ in range(LAYERS)])
        cache.reserve(s, reference[s][0][0].shape[1] + num_new)
    for layer in range(LAYERS):
        k = torch.randn(len(seq_ids), HEADS, num_new, DIM)
        v = torch.randn(len(seq_ids), HEADS, num_new, DIM)
        K, V = cache.update(layer, seq_ids, k, v)
        for row, s in enumerate(seq_ids):
            old_k, old_v = reference[s][layer]
            reference[s][layer] = (torch.cat([old_k, k[row]], 1), torch.cat([old_v, v[row]], 1))
        longest = max(reference[s][layer][0].shape[1] for s in seq_ids)
        assert K.shape == V.shape == (len(seq_ids), HEADS, longest, DIM)
        for row, s in enumerate(seq_ids):
            want_k, want_v = reference[s][layer]
            n = want_k.shape[1]
            assert torch.equal(K[row, :, :n], want_k), f"keys differ: seq {s}, layer {layer}"
            assert torch.equal(V[row, :, :n], want_v), f"values differ: seq {s}, layer {layer}"
    cache.advance(seq_ids, num_new)
    for s in seq_ids:
        assert cache.length(s) == reference[s][0][0].shape[1]


@both
def test_prefill_then_batched_decode_with_different_lengths(kind):
    cache, ref = make(kind), {}
    step(cache, ref, [10], 3)
    step(cache, ref, [11], 6)  # crosses a block boundary
    for _ in range(5):
        step(cache, ref, [10, 11], 1)
    step(cache, ref, [11, 10], 1)  # batch order is not admission order


@both
def test_released_space_is_reused_without_stale_data(kind):
    cache, ref = make(kind), {}
    for s in (0, 1, 2):
        step(cache, ref, [s], 5)
    cache.release(1)
    del ref[1]
    step(cache, ref, [3], 4)
    step(cache, ref, [0, 2, 3], 1)
    with pytest.raises(KeyError):
        cache.release(1)


@both
def test_full_cache_refuses_and_stays_usable(kind):
    cache, ref = make(kind), {}
    for s in (0, 1, 2):
        step(cache, ref, [s], 16)  # fills either cache completely
    assert not cache.can_reserve(3, 1)
    with pytest.raises(OutOfCacheSpace):
        cache.reserve(3, 1)
    assert not cache.can_reserve(0, 17)
    cache.release(0)
    del ref[0]
    step(cache, ref, [3], 2)


def test_contiguous_stats():
    cache = make("contiguous")
    step(cache, {}, [0], 4)
    assert (cache.stats().reserved_tokens, cache.stats().used_tokens) == (16, 4)


def test_paged_stats():
    cache = make("paged")
    step(cache, {}, [0], 5)
    assert (cache.stats().reserved_tokens, cache.stats().used_tokens) == (8, 5)
