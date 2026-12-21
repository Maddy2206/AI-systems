"""CORE (Part 4): contiguous KV cache.

Each live sequence owns one fixed "slot" that is max_len tokens long:

    self.k[layer]: [num_slots, num_kv_heads, max_len, head_dim]

    slot 0  | A A A A A . . . . . |   length 5
    slot 1  | B B . . . . . . . . |   length 2, the dots are wasted space

This is simple and fast to read, but short sequences waste most of their slot.
That waste is what the paged cache fixes later.
"""
import torch

from .cache_api import CacheStats, OutOfCacheSpace  # noqa: F401  (you will need both)


class ContiguousKVCache:
    def __init__(self, num_layers, num_slots, num_kv_heads, max_len, head_dim, dtype, device):
        self.num_slots = num_slots
        self.max_len = max_len
        shape = (num_slots, num_kv_heads, max_len, head_dim)
        self.k = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(num_layers)]
        self.v = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(num_layers)]
        # TODO(human): add the bookkeeping you need. You must be able to answer:
        #   which slot does seq_id own?  how many tokens has it cached?  which slots are free?

    def can_reserve(self, seq_id: int, total_tokens: int) -> bool:
        """True if reserve(seq_id, total_tokens) would succeed. Changes nothing."""
        # TODO(human): two separate things can make this False. What are they?
        # Hint: a sequence that already owns a slot does not need a new one.
        raise NotImplementedError("TODO(human): ContiguousKVCache.can_reserve")

    def reserve(self, seq_id: int, total_tokens: int) -> None:
        """Make sure seq_id has room for total_tokens (a total, not an increment).

        A new seq_id gets a slot and starts at length 0. An existing one keeps its
        slot and length. Raises OutOfCacheSpace, changing nothing, if it can't fit.
        """
        # TODO(human)
        raise NotImplementedError("TODO(human): ContiguousKVCache.reserve")

    def release(self, seq_id: int) -> None:
        """Forget seq_id and make its slot reusable. Unknown seq_id -> KeyError."""
        # TODO(human)
        # Think about: do you need to zero the old tensors? Why or why not?
        raise NotImplementedError("TODO(human): ContiguousKVCache.release")

    def length(self, seq_id: int) -> int:
        """Number of tokens cached for seq_id."""
        # TODO(human)
        raise NotImplementedError("TODO(human): ContiguousKVCache.length")

    def update(self, layer: int, seq_ids: list[int], k: torch.Tensor, v: torch.Tensor):
        """Write the new keys/values for one layer, then return everything to attend to.

        Inputs:  k, v   [B, num_kv_heads, T, head_dim], row i belongs to seq_ids[i]
        Returns: K, V   [B, num_kv_heads, S, head_dim], S = max(length(s) for s in seq_ids) + T

        Row i of K holds: old tokens at 0..len_i, new tokens at len_i..len_i+T, then
        anything at all up to S (the engine's attention mask hides that part).

        Do NOT change lengths here. Every layer of the same step must see the same ones.
        """
        # TODO(human)
        # Hints:
        #  - Rows can have different lengths, so each row writes at its own offset.
        #    Start with a Python loop over rows. Make it correct, then make it fast.
        #  - seq_ids are not slot numbers. Reading needs the slots in seq_ids order.
        #  - K[[2, 0]] copies, K[0:2] is a view. When could you return a view?
        raise NotImplementedError("TODO(human): ContiguousKVCache.update")

    def advance(self, seq_ids: list[int], num_new: int) -> None:
        """Called once per step, after all layers: add num_new to each length."""
        # TODO(human)
        raise NotImplementedError("TODO(human): ContiguousKVCache.advance")

    def stats(self) -> CacheStats:
        """reserved = positions in slots owned by live sequences; used = cached tokens."""
        # TODO(human)
        raise NotImplementedError("TODO(human): ContiguousKVCache.stats")
