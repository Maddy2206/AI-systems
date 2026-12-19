"""The contract between model, scheduler and caches (PLUMBING).

Lifecycle of one step, for a batch of seq_ids that each add T tokens:
    1. scheduler: cache.reserve(seq_id, total_tokens)     space exists
    2. model, per layer: K, V = cache.update(layer, seq_ids, k, v)
    3. engine: cache.advance(seq_ids, T)                  lengths grow once
"""
from dataclasses import dataclass
from typing import Protocol


class OutOfCacheSpace(RuntimeError):
    """reserve() could not find room. The cache must be left unchanged."""


@dataclass(frozen=True)
class CacheStats:
    reserved_tokens: int  # token positions set aside for live sequences
    used_tokens: int      # token positions that hold real data

    @property
    def internal_fragmentation(self) -> float:
        """Share of reserved space that holds nothing."""
        if self.reserved_tokens == 0:
            return 0.0
        return 1.0 - self.used_tokens / self.reserved_tokens


class KVCache(Protocol):
    def can_reserve(self, seq_id: int, total_tokens: int) -> bool: ...
    def reserve(self, seq_id: int, total_tokens: int) -> None: ...
    def release(self, seq_id: int) -> None: ...
    def length(self, seq_id: int) -> int: ...
    def update(self, layer: int, seq_ids: list[int], k, v): ...
    def advance(self, seq_ids: list[int], num_new: int) -> None: ...
    def stats(self) -> CacheStats: ...
