# Practice exercises

Each exercise is a **stub you implement**, graded against a PyTorch/NumPy
reference. Fresh checkout = all tests red. Make them green.

## Run

```bash
make build       # once (or after deps change)
make exercises   # run all exercise tests
```

Run one track or one test while iterating (source is mounted no rebuild):

```bash
# whole triton track
docker run --rm -v "$PWD":/work gpu-kernel-dev pytest -q exercises/triton

# one exercise by number (-k matches its tests)
docker run --rm -v "$PWD":/work gpu-kernel-dev pytest -q exercises/vllm -k ex02
docker run --rm -v "$PWD":/work gpu-kernel-dev pytest -q exercises/triton -k scale
```

## Triton track: write real kernels

Runs in interpret mode (CPU). The same file runs unchanged on an NVIDIA GPU
later. Do them in order each builds on the last.

| # | File | Concept |
|---|------|---------|
| 1 | `triton/ex01_scale.py`          | program_id, offsets, mask, load/store |
| 2 | `triton/ex02_fused_add_relu.py` | fused elementwise, `tl.maximum` |
| 3 | `triton/ex03_row_reduce.py`     | in-block reduction (`tl.sum`/`tl.max`, axis) |
| 4 | `triton/ex04_layernorm.py`      | mean/var, normalize, affine (fwd) |
| 5 | `triton/ex05_matmul.py`         | 2D grid, K-loop accumulate, `tl.dot` |
| 6 | `triton/ex06_transpose.py`      | 2D grid, strided 2D addressing, transposed store |
| 7 | `triton/ex07_rmsnorm.py`        | row reduce + normalize, no mean/bias (Llama norm) |
| 8 | `triton/ex08_swiglu.py`         | fused two-input gate, `tl.sigmoid` (Llama MLP) |

Each stub `raise NotImplementedError`. Implement the `@triton.jit` kernel,
delete the raise, run the test.

## vLLM track: rebuild the core mechanisms in Python

vLLM's hard parts are the serving mechanisms, not CUDA. Rebuild them small and
testable (no GPU, no install), then the real codebase makes sense.

| # | File | Concept |
|---|------|---------|
| 1 | `vllm/ex01_sampler.py`            | temperature / top-k / top-p sampling |
| 2 | `vllm/ex02_kv_block_allocator.py` | paged KV-cache block alloc & free |
| 3 | `vllm/ex03_scheduler.py`          | continuous batching: admit/preempt within a token budget |
| 4 | `vllm/ex04_prefix_block_hash.py`  | prefix-cache block hashing + `cache_salt` isolation |
| 5 | `vllm/ex05_repetition_penalty.py` | repetition-penalty logits transform |

Then `vllm/code_reading.md` maps each toy to the real `vllm-project/vllm`
source, so your first PR isn't blind.

**Security POCs** (already written, runnable read them after ex03/ex04):

- `vllm/prefix_cache_leak_poc.py` prefix-cache timing side-channel; `cache_salt` closes it.
- `vllm/scheduler_dos_poc.py` budget starvation + preemption reset; per-tenant cap blunts it.

## Grading

Green test = correct vs the reference. There's no solutions file, on purpose.
Want a hint or a review? Ask.
