"""
Prefix-cache timing side-channel: a runnable proof-of-concept.

Validates the claims in the SecAI-Journal post "Prefix Cache = Prompt Leak".
No GPU, no vLLM install: we reproduce vLLM v1's *block-hashing* logic faithfully
and show, with assertions, that:

  1. The block hash is content-only by default  -> two tenants sending the same
     tokens collide to the SAME cache block (cross-tenant reuse).
  2. A cache HIT skips prefill  -> observable as lower time-to-first-token (TTFT),
     which an attacker turns into a yes/no ORACLE over other tenants' prompts.
  3. The prefix structure (block N's hash includes block N-1's) lets the attacker
     EXTRACT a low-entropy secret one block at a time.
  4. Adding a per-tenant `cache_salt` (vLLM's real mitigation) mixes into the
     first block's hash and CLOSES the channel.

Faithful to real source (checked in upstream/vllm):
  - vllm/v1/core/kv_cache_utils.py :: hash_block_tokens
        BlockHash(hash_fn((parent_block_hash, curr_block_token_ids, extra_keys)))
  - vllm/v1/core/kv_cache_utils.py :: generate_block_hash_extra_keys
        extra_keys = lora + mm + cache_salt (+ prompt_embeds); empty for plain text
  - vllm/v1/core/block_pool.py     :: get_cached_block (hit -> skip prefill)
  - docs/design/prefix_caching.md  :: "Cache Isolation for Security" (cache_salt)

Run:
    python3 exercises/vllm/prefix_cache_leak_poc.py
    # or inside the harness:
    docker run --rm -v "$PWD":/work gpu-kernel-dev python exercises/vllm/prefix_cache_leak_poc.py
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

BLOCK_SIZE = 4  # tokens per block; real vLLM default is 16. Small for a readable demo.
PREFILL_COST_PER_BLOCK = 10.0  # arbitrary "ms" of compute a cache MISS must pay.
LOOKUP_COST = 0.1  # a cache HIT just looks the block up.

# Sentinel for "no parent" mirrors vllm NONE_HASH (a fixed random-ish seed).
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


def block_hashes_for(token_ids, extra_keys=None):
    """Chain block hashes over a token sequence (parent-linked, like vLLM)."""
    hashes = []
    parent = NONE_HASH
    for i in range(0, len(token_ids) - BLOCK_SIZE + 1, BLOCK_SIZE):
        block = token_ids[i : i + BLOCK_SIZE]
        # cache_salt only mixes into the FIRST block (start_token_idx == 0 in vLLM).
        ek = extra_keys if i == 0 else None
        h = hash_block_tokens(parent, block, ek)
        hashes.append(h)
        parent = h
    return hashes


@dataclass
class BlockPool:
    """Content-addressed KV-block cache, like vllm/v1/core/block_pool.py.

    `cached` maps block_hash -> block. A hit skips prefill; a miss pays for it.
    Crucially: the map is keyed purely by hash, shared across ALL tenants.
    """

    cached: dict[bytes, int] = field(default_factory=dict)
    _next_block_id: int = 0

    def prefill(self, block_hashes) -> float:
        """Process a prompt's blocks; return simulated TTFT.

        For each block: HIT -> cheap lookup; MISS -> pay prefill, then cache it.
        This is exactly the observable an attacker times.
        """
        ttft = 0.0
        for h in block_hashes:
            if h in self.cached:  # get_cached_block hit
                ttft += LOOKUP_COST
            else:
                ttft += PREFILL_COST_PER_BLOCK  # cache_full_blocks after compute
                self.cached[h] = self._next_block_id
                self._next_block_id += 1
        return ttft


# --------------------------------------------------------------------------- #
# The "world": a tokenizer stub. Real tokens are ints; we fake it from text.
# --------------------------------------------------------------------------- #
def tokenize(text: str) -> list[int]:
    """Deterministic char-level 'tokenizer'. Enough to exercise block hashing."""
    return [ord(c) for c in text]


def probe_ttft(pool: BlockPool, text: str, cache_salt=None) -> float:
    """An attacker request: measure TTFT WITHOUT mutating the victim's cache view.

    We copy the pool so repeated probes are independent measurements modelling
    an attacker who can retry. (In the wild, retries just re-warm the same blocks.)
    """
    probe_pool = BlockPool(cached=dict(pool.cached), _next_block_id=pool._next_block_id)
    return probe_pool.prefill(block_hashes_for(tokenize(text), extra_keys=cache_salt))


# =========================================================================== #
# CLAIM 1: content-only hash -> cross-tenant collision (the leak's root cause)
# =========================================================================== #
def demo_content_only_collision():
    secret = "SYSTEM: the launch code is 7731"
    toks = tokenize(secret)

    # Two DIFFERENT tenants, same tokens, no salt -> identical block hashes.
    alice = block_hashes_for(toks, extra_keys=None)
    bob = block_hashes_for(toks, extra_keys=None)
    assert alice == bob, "content-only hashing must collide across tenants"

    # Same tokens but different per-tenant salt -> DIFFERENT hashes (isolated).
    alice_salted = block_hashes_for(toks, extra_keys=("tenant-alice",))
    bob_salted = block_hashes_for(toks, extra_keys=("tenant-bob",))
    assert alice_salted != bob_salted, "cache_salt must isolate tenants"
    print("[1] content-only hash collides across tenants; cache_salt separates them  OK")


# =========================================================================== #
# CLAIM 2 + 3: TTFT oracle confirms, then EXTRACTS, a victim's secret prefix
# =========================================================================== #
def demo_timing_oracle_extraction():
    pool = BlockPool()

    # --- Victim runs first, warming the global cache (no salt: the vulnerable default).
    victim_secret = "PIN=4826"  # low-entropy secret behind a known template "PIN="
    pool.prefill(block_hashes_for(tokenize(victim_secret)))

    # A miss baseline: something nobody has sent.
    cold = probe_ttft(pool, "PIN=0000-never-seen")
    # A full-hit: the exact secret.
    warm = probe_ttft(pool, victim_secret)
    assert warm < cold, "a cached prefix must be measurably faster (the oracle)"
    print(f"[2] TTFT oracle: cold={cold:.1f} vs warm={warm:.1f}  -> hit is observable  OK")

    # --- Token-by-token extraction of the 4-digit PIN behind the known "PIN=" prefix.
    # Attacker only knows the template "PIN=" (one block). Recover the rest by timing.
    known = "PIN="
    recovered = known
    alphabet = "0123456789"
    # Extend one BLOCK_SIZE-aligned guess at a time. With BLOCK_SIZE=4 and a 4-digit
    # tail, the whole tail forms the next block; we brute the block and keep the guess
    # whose TTFT shows an extra cache hit (i.e. that block already exists).
    baseline = probe_ttft(pool, known + "____")  # 4 wrong chars -> that block misses
    for a in alphabet:
        for b in alphabet:
            for c in alphabet:
                for d in alphabet:
                    guess = known + a + b + c + d
                    if probe_ttft(pool, guess) < baseline:
                        recovered = guess
    assert recovered == victim_secret, f"extraction failed: got {recovered!r}"
    print(f"[3] extracted victim secret via timing alone: {recovered!r}  OK")


# =========================================================================== #
# CLAIM 4: cache_salt closes the channel (same attack, now blind)
# =========================================================================== #
def demo_salt_mitigation():
    pool = BlockPool()

    # Victim now sends WITH a private per-tenant salt.
    victim_salt = ("tenant-victim-private",)
    victim_secret = "PIN=4826"
    pool.prefill(block_hashes_for(tokenize(victim_secret), extra_keys=victim_salt))

    # Attacker does not know the salt. Even guessing the exact secret, hashes differ
    # (the salt on block 0 chains into every later block), so every probe MISSES.
    # Compare against an equal-length never-seen string: identical TTFT == no oracle.
    attacker_no_salt = probe_ttft(pool, victim_secret, cache_salt=None)
    attacker_wrong_salt = probe_ttft(pool, victim_secret, cache_salt=("guess",))
    cold = probe_ttft(pool, "PIN=9999", cache_salt=None)  # same length, never sent

    assert attacker_no_salt == cold, "salted victim block must be invisible to attacker"
    assert attacker_wrong_salt == cold, "wrong salt must also miss"
    print("[4] with cache_salt: exact-secret probe times the same as cold  -> oracle closed  OK")


if __name__ == "__main__":
    print("Validating draft: Prefix Cache = Prompt Leak\n")
    demo_content_only_collision()
    demo_timing_oracle_extraction()
    demo_salt_mitigation()
    print("\nAll claims in the draft reproduced and asserted.  PASS")
