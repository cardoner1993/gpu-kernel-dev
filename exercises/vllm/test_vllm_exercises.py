"""Grader for the vLLM mechanism exercises. Pure Python/torch, no GPU.

Don't read this to solve the exercises implement from each stub's spec first.
"""
import torch
import pytest

from exercises.vllm.ex01_sampler import process_logits
from exercises.vllm.ex02_kv_block_allocator import BlockAllocator
from exercises.vllm.ex03_scheduler import schedule
from exercises.vllm.ex04_prefix_block_hash import block_hashes
from exercises.vllm.ex05_repetition_penalty import apply_repetition_penalty


# ---- ex01: sampler --------------------------------------------------------
def _ref_process(logits, temperature, top_k, top_p):
    logits = logits / temperature
    if top_k > 0:
        kth = torch.topk(logits, top_k, dim=-1).values[..., -1, None]
        logits = torch.where(logits < kth, torch.full_like(logits, float("-inf")), logits)
    if top_p < 1.0:
        probs = torch.softmax(logits, dim=-1)
        sp, si = torch.sort(probs, descending=True, dim=-1)
        cum = sp.cumsum(dim=-1)
        keep_sorted = (cum - sp) < top_p            # cumulative strictly before token
        keep_sorted[..., 0] = True                  # always keep the top token
        remove_sorted = ~keep_sorted
        remove = torch.zeros_like(remove_sorted).scatter(-1, si, remove_sorted)
        logits = logits.masked_fill(remove, float("-inf"))
    return torch.softmax(logits, dim=-1)


@pytest.mark.parametrize("temp,k,p", [(1.0, 0, 1.0), (0.5, 0, 1.0),
                                      (1.0, 2, 1.0), (1.0, 0, 0.8),
                                      (0.7, 3, 0.9)])
def test_ex01_sampler(temp, k, p):
    torch.manual_seed(0)
    logits = torch.randn(4, 10)
    got = process_logits(logits, temp, k, p)
    ref = _ref_process(logits, temp, k, p)
    torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(got.sum(-1), torch.ones(4), atol=1e-4)  # valid distribution


# ---- ex02: block allocator ------------------------------------------------
def test_ex02_blocks_needed():
    a = BlockAllocator(num_blocks=4, block_size=16)
    assert a.blocks_needed(0) == 0
    assert a.blocks_needed(1) == 1
    assert a.blocks_needed(16) == 1
    assert a.blocks_needed(17) == 2


def test_ex02_allocate_lowest_ascending_and_free():
    a = BlockAllocator(num_blocks=4, block_size=16)
    assert a.num_free_blocks() == 4
    assert a.allocate(40) == [0, 1, 2]          # ceil(40/16)=3, lowest ids ascending
    assert a.num_free_blocks() == 1
    assert a.can_allocate(17) is False          # needs 2, only 1 free
    with pytest.raises(ValueError):
        a.allocate(17)
    a.free([0, 1])                              # {0,1,3} free now
    assert a.num_free_blocks() == 3
    assert a.allocate(1) == [0]                 # lowest free block reused


# ---- ex03: scheduler ------------------------------------------------------
def test_ex03_schedule_decode_then_prefill():
    out = schedule(waiting=[("a", 5), ("b", 3)], running=["r1", "r2"], token_budget=10)
    assert out == {"scheduled_decode": ["r1", "r2"],
                   "scheduled_prefill": ["a", "b"],
                   "budget_used": 10}


def test_ex03_schedule_decode_capped_by_budget():
    out = schedule(waiting=[("a", 1)], running=["r1", "r2", "r3"], token_budget=2)
    assert out == {"scheduled_decode": ["r1", "r2"],
                   "scheduled_prefill": [],
                   "budget_used": 2}


def test_ex03_schedule_no_prefill_chunk_or_skip():
    out = schedule(waiting=[("a", 5), ("b", 1)], running=[], token_budget=3)
    assert out == {"scheduled_decode": [],
                   "scheduled_prefill": [],       # 'a' doesn't fit; do NOT skip to 'b'
                   "budget_used": 0}


# ---- ex04: prefix-cache block hashing -------------------------------------
def test_ex04_block_hash_properties():
    toks = list(range(20))
    bs = 4
    h = block_hashes(toks, bs)
    assert len(h) == 5                                  # 20//4, full blocks only
    assert block_hashes(toks, bs) == h                  # deterministic
    # a block-aligned prefix of the tokens -> a prefix of the hash list
    assert block_hashes(list(range(17)), bs) == h[:4]   # 17//4 = 4 blocks, same parents
    # trailing partial block is dropped
    assert len(block_hashes(list(range(19)), bs)) == 4


def test_ex04_cache_salt_isolates():
    toks = list(range(20))
    bs = 4
    base = block_hashes(toks, bs)
    salted = block_hashes(toks, bs, cache_salt="tenant-a")
    assert salted != base
    assert salted[0] != base[0]                         # salt changes the first block
    assert block_hashes(toks, bs, cache_salt="tenant-a") == salted   # deterministic
    assert block_hashes(toks, bs, cache_salt="tenant-b")[0] != salted[0]


# ---- ex05: repetition penalty ---------------------------------------------
def test_ex05_repetition_penalty():
    logits = torch.tensor([[2.0, -1.0, 0.5, -3.0]])
    seen = [[0, 3]]                                     # id 0 (>0 -> divide), id 3 (<0 -> multiply)
    out = apply_repetition_penalty(logits.clone(), seen, penalty=2.0)
    expected = torch.tensor([[1.0, -1.0, 0.5, -6.0]])  # 2/2=1 ; -3*2=-6 ; others unchanged
    torch.testing.assert_close(out, expected)


def test_ex05_penalty_one_is_noop_and_dedup():
    logits = torch.tensor([[2.0, -1.0, 0.5, -3.0]])
    torch.testing.assert_close(
        apply_repetition_penalty(logits.clone(), [[0, 3]], penalty=1.0), logits)
    # duplicate seen ids must not compound: penalising 0 twice == once
    once = apply_repetition_penalty(logits.clone(), [[0]], penalty=2.0)
    twice = apply_repetition_penalty(logits.clone(), [[0, 0]], penalty=2.0)
    torch.testing.assert_close(once, twice)
