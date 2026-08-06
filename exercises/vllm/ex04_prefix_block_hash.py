"""Exercise 4 prefix-cache block hashing (vLLM's `hash_block_tokens` chain).

vLLM's prefix cache is content-addressed: it splits a prompt into fixed-size
blocks and hashes each one, chaining the previous block's hash into the next.
Two requests that share a token prefix produce the same block hashes, so their
KV-cache blocks are reused. A per-request `cache_salt` mixed into the FIRST block
isolates tenants that must not share cache. (This is the mechanism behind the
"Prefix Cache = Prompt Leak" write-up.)

Rebuild the hash chain.

Spec implement `block_hashes`:

  block_hashes(token_ids: list[int], block_size: int,
               cache_salt: str | None = None) -> list

  Rules:
    1. Split token_ids into FULL blocks of `block_size`. Drop any trailing
       partial block (fewer than block_size tokens).
    2. For block i (0-indexed), compute a hash of the tuple
           (parent_hash, tuple(block_tokens), extra)
       where:
         - parent_hash is the previous block's hash, or a fixed sentinel for i=0,
         - extra is `cache_salt` for the FIRST block (i == 0) only, else None.
    3. Return the list of block hashes in order [h_0, h_1, ...].

  Properties the grader checks (any deterministic, collision-resistant hash works;
  use hashlib):
    - deterministic: same inputs -> same list.
    - full blocks only: len(result) == len(token_ids) // block_size.
    - shared prefix -> shared hashes: a block-aligned prefix of the tokens yields
      a prefix of the hash list (because the chain's parents match).
    - salt isolates: a different cache_salt changes the first hash (and, via
      chaining, every hash after it).

Do NOT read the test implement from the spec.

See in real vLLM (upstream/vllm/vllm/v1/core/kv_cache_utils.py):
  - hash_block_tokens (L596)              -> the per-block hash you are rebuilding:
                                             hash_fn((parent_hash, block_tokens, extra_keys))
  - generate_block_hash_extra_keys (L558) -> builds extra_keys; cache_salt lands here (first block)
  - init_none_hash / NONE_HASH (L99)      -> the parent sentinel for block 0
  This is the mechanism behind the "Prefix Cache = Prompt Leak" post.
"""
import hashlib

NONE_HASH = hashlib.sha256(b"NONE_HASH_SEED").digest()

def hash_fn(obj: object) -> bytes:
    """Stand-in for vLLM's sha256_cbor: deterministic bytes from a tuple."""
    return hashlib.sha256(repr(obj).encode()).digest()


def hash_block_tokens(parent_block_hash, curr_block_token_ids, extra_keys=None):
    """Faithful port of vllm/v1/core/kv_cache_utils.py::hash_block_tokens.

    The key is the ENTIRE tuple (parent, tokens, extra_keys). There is no user id
    anywhere in it. `extra_keys` is None for a plain text request -> content-only.
    """
    if not parent_block_hash:
        parent_block_hash = NONE_HASH
    return hash_fn((parent_block_hash, tuple(curr_block_token_ids), extra_keys))


def block_hashes(token_ids: list[int], block_size: int,
                 cache_salt: str | None = None) -> list:
    hashes: list = []
    parent = NONE_HASH
    for i in range(0, len(token_ids) - block_size + 1, block_size):
        block = token_ids[i : i + block_size]
        # cache_salt only mixes into the FIRST block (start_token_idx == 0 in vLLM).
        ek = cache_salt if i == 0 else None
        h = hash_block_tokens(parent, block, ek)
        hashes.append(h)
        parent = h
    return hashes