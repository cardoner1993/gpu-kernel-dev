"""Exercise 2 — paged KV-cache block allocator (heart of PagedAttention).

vLLM stores each sequence's KV cache in fixed-size *blocks* drawn from a shared
pool, instead of one big contiguous buffer. That's what kills memory fragmentation
and enables high batch sizes. Rebuild the allocator.

Spec — implement `BlockAllocator`:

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

Do NOT read the test — implement from the spec.
"""


class BlockAllocator:
    def __init__(self, num_blocks: int, block_size: int):
        raise NotImplementedError("implement the paged block allocator")
