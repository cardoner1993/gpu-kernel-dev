"""Exercise 2 paged KV-cache block allocator (heart of PagedAttention).

vLLM stores each sequence's KV cache in fixed-size *blocks* drawn from a shared
pool, instead of one big contiguous buffer. That's what kills memory fragmentation
and enables high batch sizes. Rebuild the allocator.

Spec implement `BlockAllocator`:

  __init__(self, num_blocks: int, block_size: int)
      Pool of `num_blocks` physical blocks, each holds `block_size` tokens.
      Free pool starts as all block ids 0..num_blocks-1.

  blocks_needed(self, num_tokens: int) -> int
      ceil(num_tokens / block_size).

  can_allocate(self, num_tokens: int) -> bool
      True iff enough free blocks for num_tokens.

  allocate(self, num_tokens: int) -> list[int]
      Reserve blocks_needed(num_tokens) blocks. Return their ids **ascending**
      (always hand out the lowest-numbered free blocks). Raise ValueError if
      not enough free blocks.

  free(self, block_ids: list[int]) -> None
      Return blocks to the free pool.

  num_free_blocks(self) -> int

See: https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/block_pool.py

Do NOT read the test implement from the spec.

See in real vLLM (upstream/vllm):
  vllm/v1/core/block_pool.py
    - class BlockPool (L143)              -> your BlockAllocator
    - get_new_blocks (L647)              -> your allocate (pulls from the free queue)
    - free_blocks (L719)                 -> your free
    - get_num_free_blocks (L797)         -> your num_free_blocks
  vllm/v1/core/kv_cache_utils.py
    - class FreeKVCacheBlockQueue (L184) -> your free pool
    - popleft_n (L273) / append_n (L370) -> allocate / free internals
  Note: real vLLM hands out blocks in eviction (LRU) order and is prefix-cache
  aware, not lowest-id. Your lowest-id rule is the simplification.
"""

import math


class BlockAllocator:
    def __init__(self, num_blocks: int, block_size: int):
        # Pool of `num_blocks` physical blocks, each holds `block_size` tokens.
        # Free pool starts as all block ids 0..num_blocks-1.
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.free_pool: list = list(range(self.num_blocks)) # holds every block id.

    def blocks_needed(self, num_tokens: int) -> int:
        return math.ceil(num_tokens / self.block_size)

    def can_allocate(self, num_tokens: int) -> bool:
        # True if enough free blocks for num_tokens.
        return self.blocks_needed(num_tokens) <= len(self.free_pool)

    def allocate(self, num_tokens: int) -> list[int]:
        # Reserve blocks_needed(num_tokens) blocks. Return their ids **ascending**
        # (always hand out the lowest-numbered free blocks). Raise ValueError if not enough free blocks.
        n = self.blocks_needed(num_tokens)
        if n > len(self.free_pool):
            raise ValueError("Not enough free blocks")
        self.free_pool.sort()
        allocated = [self.free_pool.pop(0) for _ in range(n)]
        return allocated

    def free(self, block_ids: list[int]) -> None:
        # Return blocks to the free pool.
        self.free_pool.extend(block_ids)

    def num_free_blocks(self) -> int:
        return len(self.free_pool)