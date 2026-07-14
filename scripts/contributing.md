# Landing your first PRs — track record playbook

Goal: proven Triton / vLLM contributions. Start where the barrier is low and the
signal is real. Don't open with a novel kernel — build credibility first.

## Order of attack

1. **Docs / correctness / tests** — real merges, low risk, learn the codebase & review flow.
2. **Python-layer bugs** — vLLM scheduler, sampling, tokenizer, quant configs. No GPU needed.
3. **Kernel work** — once you know the repo and have a GPU (track 2) for benchmarks.

## Finding good issues

**vLLM** (`vllm-project/vllm`)
- Labels: `good first issue`, `help wanted`, `bug`.
  https://github.com/vllm-project/vllm/issues?q=is:open+label:%22good+first+issue%22
- Very active; maintainers merge fast if CI is green and scope is tight.

**Triton** (`triton-lang/triton`)
- Labels: `good first issue`, `documentation`.
  https://github.com/triton-lang/triton/issues?q=is:open+label:%22good+first+issue%22
- Tutorials/docs fixes are welcomed and teach the language.

**Adjacent, kernel-heavy**
- `linkedin/Liger-Kernel` — Triton training kernels, friendly to contributors.
- `unslothai/unsloth`, `Dao-AILab/flash-attention`.
- `gpu-mode` community (Discord + repos) — leaderboards, mentorship, on-ramp.

## PR hygiene (what gets merged)

- One issue per PR. Small diff. Reference the issue (`Fixes #123`).
- Green CI first try — run the repo's linters/tests locally before pushing.
- For kernels: include a correctness test vs a torch reference AND a benchmark
  (numbers from track-2 GPU). Reviewers reject unbenchmarked kernel claims.
- Match the repo's style. Read `CONTRIBUTING.md` before the first push.

## Workflow to clone a target repo for study (in this harness)

```bash
make shell
git clone --depth 1 https://github.com/triton-lang/triton /work/upstream/triton
# read tutorials: /work/upstream/triton/python/tutorials/
```

Study the tutorial kernels — they are the exact patterns reviewers expect you to know.
