# gpu-kernel-dev

A hands-on lab for Triton kernels and vLLM internals. Kernels are written and tested in
Triton's interpret mode on a laptop with no NVIDIA GPU, and the same files run unchanged
on a rented GPU. It also has two runnable vLLM security PoCs and a multi-tenant vLLM
deployment on a Modal T4, with real benchmark numbers.

I built it on a MacBook Pro M4 to learn GPU kernels and vLLM well enough to contribute
upstream (`triton-lang/triton`, `vllm-project/vllm`).

## Highlights

Three files worth opening first:

- **[`exercises/vllm/prefix_cache_leak_poc.py`](exercises/vllm/prefix_cache_leak_poc.py)**: a KV-cache timing side-channel in vLLM's prefix caching, reproduced in pure Python, no GPU. It reuses vLLM's real block-hashing to show one tenant recovering another's low-entropy prompt from TTFT alone, then shows `cache_salt` shutting the channel. Every claim in it is a runnable assertion.
- **[`exercises/vllm/scheduler_dos_poc.py`](exercises/vllm/scheduler_dos_poc.py)**: an availability read of the vLLM scheduler. One shared token budget with no per-tenant cap starves a victim; the preemption path zeroes `num_computed_tokens`, so a preempted request recomputes its whole prompt. The PoC mirrors the two-phase scheduler step and shows a per-tenant cap fixing the first attack.
- **[`projects/vllm-deployment/`](projects/vllm-deployment/)**: vLLM on a Modal T4 behind a multi-tenant gateway with per-tenant auth, a per-tenant `cache_salt` (needs vLLM 0.10.0 or later, the pinned 0.6.6 ignores it), token-bucket rate limiting, streaming passthrough. Plus a TTFT/throughput benchmark and a cold-start cost breakdown. The gateway is where the two PoCs' mitigations turn into running code. The README also lists the [four errors](projects/vllm-deployment/README.md#t4-deploy-gotchas) it took to get vLLM serving on a T4.

The write-ups are on the SecAI Journal: [Prefix Cache = Prompt Leak](https://secai-journal.github.io/posts/PrefixCacheLeak/) and [One Request to Stall Them All](https://secai-journal.github.io/posts/SchedulerDoS/).

## The problem this solves

- Triton has **no macOS wheels** (`pip install triton` fails on Mac).
- Triton compiles kernels for **NVIDIA CUDA / AMD ROCm**. There is **no Apple GPU backend**.
- So real kernel *profiling* needs an NVIDIA GPU. But **correctness development** does not.

## The trick: interpret mode

`TRITON_INTERPRET=1` runs Triton kernels as **pure Python on CPU**, with no GPU and no compile step.
You write the kernel once. It runs here for correctness, and the *same file* runs unchanged
on a rented NVIDIA GPU for real profiling later.

This repo runs interpret mode inside a **Linux container** (Triton ships `aarch64` Linux
wheels that install natively on the M4, with no x86 emulation).

## Two-track workflow

| Track | Where | What |
|-------|-------|------|
| **1. Correctness (this repo)** | M4 in Docker | Write kernels, unit-test logic in interpret mode, fix Python-layer bugs, read/build source. Free. |
| **2. Profiling (later)** | Rented NVIDIA GPU | Autotune, `nsys`/`ncu`, benchmark vs baseline. About $0.5 to $2/hr on Modal/RunPod/Vast/Lambda. |

Most merged vLLM PRs are **not** kernel code (scheduler, tokenizer, sampling, docs, tests), so
plenty of it can be done entirely in track 1.

## Quick start

**Prereq:** Docker running. Verify with `docker info`.

### With make (shortcut)

```bash
make build      # build the Linux dev container (~arm64 native)
make test       # run kernel correctness tests in interpret mode
make shell      # drop into the container to poke around
```

### Raw docker (what make runs)

```bash
# 1. Build the image (first build ~1min: uv installs torch-cpu + triton from pyproject.toml)
docker build -t gpu-kernel-dev .

# 2. Run the tests. Mount the repo so live edits are picked up without rebuild.
docker run --rm -v "$PWD":/work gpu-kernel-dev pytest -q

# 3. Interactive shell inside the container
docker run --rm -it -v "$PWD":/work gpu-kernel-dev bash

# 4. Run one kernel file directly
docker run --rm -v "$PWD":/work gpu-kernel-dev python -c \
  "import torch; from kernels.vector_add import add; print(add(torch.randn(8), torch.randn(8)))"
```

Expected test output:

```
7 passed in ~1s
```

Notes:
- `TRITON_INTERPRET=1` is baked into the image, so kernels run as pure Python on CPU, no GPU.
- The `-v "$PWD":/work` mount means you edit files on the Mac and rerun `docker run ...`
  with **no rebuild**. Only rerun `docker build` when `pyproject.toml` or the Dockerfile change.
- Native `aarch64` with no x86 emulation, so it's fast on M-series.

## Layout

```
kernels/        Triton kernels (vector_add, softmax reference examples)
exercises/      Triton kernel katas + vLLM internals (sampler, KV blocks, scheduler)
                and the two runnable security PoCs under exercises/vllm/
projects/       vllm-deployment: serve vLLM on Modal + multi-tenant gateway,
                benchmark, cold-start breakdown
tests/          pytest correctness tests, TRITON_INTERPRET=1
scripts/        contribution workflow notes (finding good-first-issues)
pyproject.toml  uv deps: torch(cpu) + triton + pytest
Dockerfile      python:3.12 + uv sync
Makefile        build / test / exercises / shell
```

## Working on it

1. `make build && make test` to confirm the harness works.
2. `scripts/contributing.md` covers picking and landing a first upstream PR.
3. Add a kernel in `kernels/` with a test, and iterate in interpret mode.
4. To profile, run the same kernels on a rented NVIDIA GPU.
