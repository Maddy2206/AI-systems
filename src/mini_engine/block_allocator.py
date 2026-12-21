"""CORE (Parts 3 and 6): block allocator (Part 3) and the paged KV cache on top (Part 6).

The idea comes from OS virtual memory. Split the pool into fixed-size blocks and give
each sequence a block table mapping its logical block number to a physical one:

    block_size = 4, sequence A has 6 tokens, table A = [7, 2]
      tokens 0-3 -> physical block 7
      tokens 4-5 -> physical block 2 (2 positions unused)

Blocks don't have to be neighbours, so any free block will do. A sequence can only
waste space inside its last block.
"""
import torch

from .cache_api import CacheStats, OutOfCacheSpace  # noqa: F401  (you will need both)


class BlockAllocator:
    """Pure bookkeeping on integers. It never touches a tensor."""

    def __init__(self, num_blocks: int, block_size: int):
        self.num_blocks = num_blocks
        self.block_size = block_size
        # TODO(human): choose data structures for the free blocks and the block tables.
        # Aim for O(1) to take a block and O(1) to return one.

    @property
    def num_free(self) -> int:
        # TODO(human)
        raise NotImplementedError("TODO(human): BlockAllocator.num_free")

    def blocks_needed(self, num_tokens: int) -> int:
        """Blocks required to hold num_tokens. Watch 0 and exact multiples."""
        # TODO(human)
        raise NotImplementedError("TODO(human): BlockAllocator.blocks_needed")

    def can_ensure(self, seq_id: int, total_tokens: int) -> bool:
        """Would ensure() succeed? Changes nothing. seq_id may be new."""
        # TODO(human)
        raise NotImplementedError("TODO(human): BlockAllocator.can_ensure")

    def ensure(self, seq_id: int, total_tokens: int) -> None:
        """Grow seq_id's table until it can hold total_tokens. Never shrinks it.

        Blocks it already has must keep their order, because they hold data.
        All or nothing: raise OutOfCacheSpace before taking any block if there are too few.
        """
        # TODO(human)
        # Think about: what leaks if you take 2 blocks and then fail on the 3rd?
        raise NotImplementedError("TODO(human): BlockAllocator.ensure")

    def free(self, seq_id: int) -> None:
        """Return all of seq_id's blocks. Unknown seq_id (or a double free) -> KeyError."""
        # TODO(human)
        raise NotImplementedError("TODO(human): BlockAllocator.free")

    def table(self, seq_id: int) -> list[int]:
        """Physical block ids in logical order."""
        # TODO(human)
        raise NotImplementedError("TODO(human): BlockAllocator.table")


class PagedKVCache:
    """Same contract as ContiguousKVCache, with storage split into blocks.

    self.k[layer]: [num_blocks, num_kv_heads, block_size, head_dim]
    """

    def __init__(self, num_layers, num_blocks, block_size, num_kv_heads, head_dim, dtype, device):
        self.block_size = block_size
        self.allocator = BlockAllocator(num_blocks, block_size)
        shape = (num_blocks, num_kv_heads, block_size, head_dim)
        self.k = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(num_layers)]
        self.v = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(num_layers)]
        # TODO(human): what must you track that the allocator does not know?

    def can_reserve(self, seq_id: int, total_tokens: int) -> bool:
        # TODO(human)
        raise NotImplementedError("TODO(human): PagedKVCache.can_reserve")

    def reserve(self, seq_id: int, total_tokens: int) -> None:
        # TODO(human)
        raise NotImplementedError("TODO(human): PagedKVCache.reserve")

    def release(self, seq_id: int) -> None:
        # TODO(human)
        raise NotImplementedError("TODO(human): PagedKVCache.release")

    def length(self, seq_id: int) -> int:
        # TODO(human)
        raise NotImplementedError("TODO(human): PagedKVCache.length")

    def update(self, layer: int, seq_ids: list[int], k: torch.Tensor, v: torch.Tensor):
        """Same inputs and outputs as ContiguousKVCache.update.

        Write: scatter the T new tokens into blocks. A prefill can span several.
        Read:  gather each sequence's blocks back into one padded [B, H, S, D] tensor.
        """
        # TODO(human)
        # Hints:
        #  - Token position p lives at block table[p // block_size], offset p % block_size.
        #  - Writing one token at a time is fine for a first version.
        #  - Faster: build index tensors for (block, offset) and use advanced indexing.
        #    Check the resulting axis order: indexing dims 0 and 2 of a 4-D tensor
        #    with tensors moves the indexed dim to the front.
        #  - This gather copies on every layer of every step. Real engines avoid it with a
        #    custom attention kernel that reads the block table. We measure its cost instead.
        raise NotImplementedError("TODO(human): PagedKVCache.update")

    def advance(self, seq_ids: list[int], num_new: int) -> None:
        # TODO(human)
        raise NotImplementedError("TODO(human): PagedKVCache.advance")

    def stats(self) -> CacheStats:
        """reserved = allocated blocks * block_size; used = cached tokens."""
        # TODO(human)
        raise NotImplementedError("TODO(human): PagedKVCache.stats")
