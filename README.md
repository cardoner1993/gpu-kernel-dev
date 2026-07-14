# gpu-kernel-dev

Local Triton GPU-kernel development harness for a **MacBook Pro M4 (no NVIDIA GPU)**.

Goal: build hands-on Triton / vLLM kernel skills and land PRs in `triton-lang/triton`,
`vllm-project/vllm`, and related repos to prove a track record.

## The problem this solves

- Triton has **no macOS wheels** (`pip install triton` fails on Mac).
- Triton compiles kernels for **NVIDIA CUDA / AMD ROCm** — there is **no Apple GPU backend**.
- So real kernel *profiling* needs an NVIDIA GPU. But **correctness development** does not.

## The trick: interpret mode

`TRITON_INTERPRET=1` runs Triton kernels as **pure Python on CPU** — no GPU, no compile.
You write the kernel once. It runs here for correctness, and the *same file* runs unchanged
on a rented NVIDIA GPU for real profiling later.

This repo runs interpret mode inside a **Linux container** (Triton ships `aarch64` Linux
wheels that install natively on M4 — no x86 emulation).

## Two-track workflow

| Track | Where | What |
|-------|-------|------|
| **1. Correctness (this repo)** | M4 in Docker | Write kernels, unit-test logic in interpret mode, fix Python-layer bugs, read/build source. Free. |
| **2. Profiling (later)** | Rented NVIDIA GPU | Autotune, `nsys`/`ncu`, benchmark vs baseline. ~$0.5–2/hr on Modal/RunPod/Vast/Lambda. |

Most merged vLLM PRs are **not** kernel code (scheduler, tokenizer, sampling, docs, tests) —
plenty you can do entirely in track 1.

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
# 1. Build the image (first build ~1min: pulls python + torch-cpu + triton)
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
- `TRITON_INTERPRET=1` is baked into the image — kernels run as pure Python on CPU, no GPU.
- The `-v "$PWD":/work` mount means you edit files on the Mac and rerun `docker run ...`
  with **no rebuild**. Only rerun `docker build` when `requirements.txt` or the Dockerfile change.
- Native `aarch64` — no x86 emulation, so it's fast on M-series.

## Layout

```
kernels/        Triton kernels (vector_add, softmax — reference examples)
tests/          pytest correctness tests, TRITON_INTERPRET=1
scripts/        contribution workflow notes (finding good-first-issues)
Dockerfile      python:3.12 + torch(cpu) + triton
Makefile        build / test / shell
```

## Next steps

1. `make build && make test` — confirm the harness works.
2. Read `scripts/contributing.md` — how to pick and land a first PR.
3. Write your own kernel in `kernels/`, add a test, iterate in interpret mode.
4. When ready to profile: same kernels run on a rented GPU (track 2 — ask to scaffold it).
