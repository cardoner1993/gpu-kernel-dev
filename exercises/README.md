# Practice exercises

Kata-style. Each exercise is a **stub you implement** + a **test graded against a
PyTorch/NumPy reference**. Fresh checkout = all red. Your job: turn them green.

## Run

```bash
make build         # once (or after requirements change)
make exercises     # run ALL exercise tests (red until you implement)
```

Run one track / one file while iterating:

```bash
docker run --rm -v "$PWD":/work gpu-kernel-dev pytest -q exercises/triton
docker run --rm -v "$PWD":/work gpu-kernel-dev pytest -q exercises/triton/test_triton_exercises.py -k scale
```

Edit stubs on the Mac, rerun — no rebuild (source is mounted).

## Triton track — write real kernels

Interpret mode (CPU). Same code runs unchanged on an NVIDIA GPU later.
Do in order — each builds on the last.

| # | File | Concept |
|---|------|---------|
| 1 | `triton/ex01_scale.py`         | program_id, offsets, mask, load/store |
| 2 | `triton/ex02_fused_add_relu.py`| fused elementwise, `tl.maximum` |
| 3 | `triton/ex03_row_reduce.py`    | in-block reduction (`tl.sum`/`tl.max`, axis) |
| 4 | `triton/ex04_layernorm.py`     | mean/var, normalize, affine (fwd) |
| 5 | `triton/ex05_matmul.py`        | 2D grid, K-loop accumulate, `tl.dot` |
| 6 | `triton/ex06_transpose.py`     | 2D grid, strided 2D addressing, transposed store |

Each stub currently `raise NotImplementedError`. Implement the `@triton.jit` kernel,
delete the raise, run the test.

## vLLM track — rebuild the core mechanisms in pure Python

vLLM's hard parts aren't CUDA — they're the **serving mechanisms**. Reproduce them
small and testable (no GPU, no full install), then you understand the real codebase.

| # | File | vLLM concept |
|---|------|--------------|
| 1 | `vllm/ex01_sampler.py`        | temperature / top-k / top-p sampling (logits → probs) |
| 2 | `vllm/ex02_kv_block_allocator.py` | paged KV-cache block allocation & free |
| 3 | `vllm/ex03_scheduler.py`     | continuous batching: admit/preempt within a token budget |

Then `vllm/code_reading.md` — guided tasks in the **real** `vllm-project/vllm` repo
that map each toy above to the production code, so your first PR isn't blind.

## Grading yourself

Green test = correct behavior vs the reference. Want a hint or a review of your
solution? Ask — don't peek at a solutions file (there isn't one, on purpose).
