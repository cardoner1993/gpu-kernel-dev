# vLLM code-reading tasks — map your toys to the real repo

You rebuilt three mechanisms in miniature. Now find them in production `vllm`.
Reading real code is how you spot the small, mergeable improvements that become PRs.

## Setup

```bash
make shell
git clone --depth 1 https://github.com/vllm-project/vllm /work/upstream/vllm
```

(Read-only — you won't build vLLM here, no GPU. Just navigate the source.)

## Tasks

### A. Sampler (maps to `exercises/vllm/ex01_sampler.py`)
- Find the sampling logic. Start: `grep -rn "top_p" vllm/ --include=*.py | grep -i sampl`.
- Questions to answer in your own notes:
  1. In what order does vLLM apply temperature / top_k / top_p? Same as your toy?
  2. Where is the numerically-stable softmax? Any `float("-inf")` masking like yours?
  3. How does it handle `temperature == 0` (greedy)? Your toy divides by it — vLLM?

### B. Paged KV blocks (maps to `ex02_kv_block_allocator.py`)
- Start: `grep -rn "class BlockAllocator\|block_size\|free_block" vllm/ --include=*.py`.
- Questions:
  1. How does vLLM pick which free block to hand out — lowest id like yours, or a
     different policy (LRU / eviction for prefix caching)?
  2. What's a "block table" and how does a sequence map logical→physical blocks?
  3. Where does copy-on-write / block sharing happen (beam search, prefix cache)?

### C. Scheduler (maps to `ex03_scheduler.py`)
- Start: `grep -rn "class Scheduler\|token_budget\|chunked_prefill\|num_batched_tokens"`.
- Questions:
  1. Does real vLLM chunk prefills (your toy admits whole prompts only)? Find where.
  2. How are decodes prioritized over prefills? Is it strict like your toy?
  3. What triggers **preemption** (running → back to waiting)? Your toy has none.

## Turning reading into a PR

While reading, keep a `notes.md` (gitignored) of anything that looks like:
- a stale docstring / wrong comment (easiest first PR),
- a missing type hint or an untested branch,
- an issue already filed matching what you found (link it in your PR).

Cross-check against open `good first issue`s (see `../../scripts/contributing.md`).
Pick ONE, scope it tiny, land it. Then repeat with something kernel-shaped.
