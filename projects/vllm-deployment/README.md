# Project: production-style multi-tenant vLLM deployment

**Use case.** You are the platform team shipping an internal LLM API. One vLLM
backend serves several tenants (teams, customers, environments). You must:

- keep tenants from reading each other's prompts through the shared prefix cache,
- stop one tenant from starving the others under load,
- meet a latency SLO and prove it with numbers,
- see what the server is doing through metrics.

Those first two requirements are exactly the failure modes from the SecAI-Journal
posts *Prefix Cache = Prompt Leak* and *One Request to Stall Them All*. This project
turns the write-ups into an operated service and the mitigations into code.

```
                 ┌──────────────────────────────────────────┐
   tenants  ───▶ │  gateway.py (FastAPI)                     │ ───▶ vLLM backend
  (API keys)     │   • auth: API key -> tenant_id            │      (serve.sh /
                 │   • inject per-tenant cache_salt  (leak)  │       modal_deploy.py)
                 │   • per-tenant token-bucket limit (DoS)   │      OpenAI API + /metrics
                 │   • stream passthrough + gateway /metrics │
                 └──────────────────────────────────────────┘
```

You develop everything on the Mac. The **backend** runs on a GPU (Modal or a rented
box); the **gateway** and **tools** run anywhere and talk over HTTP.

## SLO for this project

Small model (`Qwen/Qwen2.5-0.5B-Instruct`) on one mid GPU (A10G):

| Metric | Target |
|--------|--------|
| TTFT p95 @ concurrency 8 | < 400 ms |
| Throughput @ concurrency 16 | scales until the token budget saturates |
| Cross-tenant prefix-cache leak | none (needs vLLM 0.10.0 or later, see M6) |
| One tenant's flood impact on others' TTFT p95 | < 20% |

Numbers are a starting point; the point is to **measure against a target**, not to
eyeball. Retune the SLO for your GPU.

## Setup (Mac side, tools + gateway)

```bash
cd projects/vllm-deployment
uv sync                       # creates .venv from pyproject.toml (incl. modal)
cp .env.example .env          # then edit BASE_URL / API_KEY / MODEL
```

## Milestones

### M1: Serve the backend
Two ways; pick one.

**Option A: Modal (recommended, no box to rent or manage).**

```bash
# modal comes from `uv sync` above; prefix commands with `uv run`
uv run modal token new                              # one-time auth
# API_KEY is read from .env and uploaded to the container (from_dotenv)

# For benchmarking (M4+), use deploy (persistent, detached, survives your terminal):
uv run modal deploy modal_deploy.py                 # bring it up
# ... run your tools against it ...
uv run modal app stop vllm-deployment --yes         # tear it down when done (no spend)
```

Modal prints a URL like `https://<you>--vllm-deployment-serve.modal.run`. Put it
(with `/v1`) in `.env` as `BASE_URL`. You pay only while it is warm.

> **`serve` vs `deploy`: this trips people up.** `uv run modal serve modal_deploy.py`
> is a **foreground dev process**: it runs the app *only while that terminal stays
> attached*, live-reloads on file save, and stops the instant you Ctrl-C or the command
> exits. So with `serve` you must keep it running in **terminal 1** and run your client/
> benchmark in **terminal 2**, and wait for the first request to warm it. If the server
> isn't live when a request lands (started too early, or you already exited `serve`), you
> get `modal-http: invalid function call` (HTTP 404), which means *the backend is down*,
> not a bug in your code. `deploy` avoids all this: it's detached and persistent, so a
> single terminal is enough. Just remember `modal app stop` afterward.

> **Modal free tier is it enough?** Yes, comfortably, for this project. Modal
> gives new accounts monthly free credits (currently around $30). `modal_deploy.py`
> serves from an **L4**, the smallest GPU here that current vLLM fully supports, so
> the credits cover **dozens of hours** of *active* time. Three things keep the burn
> low: (1) the server **scales to zero** 2 minutes after the last request, so idle
> costs nothing; (2) model weights are cached in a Modal **Volume**, so you download
> them once, not on every cold start; (3) you drive it in short benchmark bursts, not
> a 24/7 service. Rough budget: a full afternoon of M4-M7 testing is a couple of
> dollars of credit. Keep an eye on usage in the Modal dashboard; if you switch to a
> bigger model, drop back to short sessions or a smaller GPU. For pure gateway/tool
> development you do not even need the GPU up: point `BASE_URL` at any endpoint, or
> mock it.

**Option B: your own GPU box.**

```bash
pip install vllm
bash serve.sh
```

Confirm it is up: `curl $BASE_URL/models -H "Authorization: Bearer $API_KEY"`.

Up when `/v1/models` lists your model.

### T4 deploy gotchas

These apply to the 0.6.6 stack on a T4, now only used for M8 and M10.

Getting Qwen2.5-0.5B onto a Modal T4 took four fixes. Each error only appeared after the
previous one was fixed, so expect them in this order:

1. **Missing secret.** `modal.Secret.from_name(...)` needs a secret created with the CLI
   first. `modal.Secret.from_dotenv()` uploads the local `.env` instead, which keeps the
   gateway and the backend on the same `API_KEY`. Keep `.env` out of git.
2. **`ImportError: cannot import name 'DTensor' from 'torch.distributed.tensor'`.**
   vLLM 0.6.3 ships torch 2.4, where DTensor lives under `torch.distributed._tensor`. An
   unpinned, newer `transformers` imports the public path, which needs torch 2.5 or later.
3. **`Bfloat16 is only supported on GPUs with compute capability of at least 8.0`.**
   The T4 (Turing, sm_75) has no bf16, and `dtype=auto` picks the model's bf16. Pass
   `--dtype half`. Any Turing GPU needs this. FlashAttention-2 isn't supported either,
   but vLLM falls back to xformers on its own.
4. **`ModuleNotFoundError: No module named 'pyairports'`** on the completions path,
   from the eager imports of the `outlines` guided-decoding backend in vLLM 0.6.3.

Rather than patch 2 and 4 one by one, move the whole stack to a coherent release:
`vllm==0.6.6.post1` and `transformers==4.47.1` (torch 2.5.1), plus `--dtype half`. These
are the pins behind `serve_stock` and `serve_patched`. vLLM 0.6.6 still supports the T4.

### M2: Client smoke test
```bash
python client.py "Explain paged attention in one sentence."
```
`client.py` retries with exponential backoff on 429/5xx, so it survives the gateway's rate limiter and cold-start 5xxs.

### M3: Tune the deployment knobs
Restart the backend changing one flag at a time; record the effect.

| Flag | Controls | Try |
|------|----------|-----|
| `--max-model-len` | max context (KV memory per seq) | lower it, watch memory drop |
| `--gpu-memory-utilization` | fraction of VRAM for KV cache | 0.5 vs 0.9 |
| `--max-num-seqs` | max concurrent running requests | your first DoS lever |
| `--enable-prefix-caching` | KV reuse (the leak surface) | on vs off |

Each flag's effect on memory and concurrency is written up below.

#### What each flag does
--max-model-len => Controls the amount of simultaneous requests the GPU can handle. Increasing the value reserves more GPU memory to accommodate longer contexts. Reduces the total number of concurrent requests. Can cause OOM errors.

--gpu-memory-utilization => Total GPU VRAM that the engine can use for it's operations. Increasing this value can increase the KV Cache size,
can increase as well the throughoutput, allowing for more concurrent sequences. Can cause OOM errors because no overhead allowed.

--max-num-seqs => It restricts how many requests vLLM attempts to batch together for the forward pass. Is not a hard limit, vllm scheduler dinamically adjusts the batch size based on available KV cache.

--enable-prefix-caching => Automatic Prefix Caching (APC), a mechanism that caches the computed KV (Key-Value) states of prompt prefixes to skip redundant computation for subsequent requests sharing the same starting tokens. Based on prompt division into fixed-size blocks (default 16 tokens) and computes a hash for each block.

### M4: Benchmark to the SLO
Make sure the backend is **up** first (M1 `deploy`), then wait until it answers.
A cold start loads the model, and firing the sweep too early inflates the low-conc
rows (or 404s if it isn't live yet):

```bash
# poll until 200 before benchmarking
curl -s -o /dev/null -w "%{http_code}\n" "$BASE_URL/models" -H "Authorization: Bearer $API_KEY"

python benchmark.py --concurrency 1 2 4 8 16 --requests 64 --slo-ttft-p95-ms 400
```
`benchmark.py` sweeps concurrency and reports TTFT percentiles and throughput,
appends each level to `results.csv`, and exits non-zero if the SLO p95 is missed.
Warmup requests are fired untimed so a cold first request doesn't skew p95.

### M5: Build the multi-tenant gateway
```bash
uvicorn gateway:app --port 9000        # runs in front of your vLLM BASE_URL
```
`gateway.py` is the centerpiece: auth, per-tenant `cache_salt` injection, per-tenant
rate limiting, streaming passthrough, and its own `/metrics`.
Point the tools at the gateway instead of the backend:

```bash
GATEWAY_URL=http://localhost:9000/v1 TENANT_KEY=tenant-a-key python client.py "hi"
```

Two tenants with different keys both work; an unknown key gets 401.

### M6: Prove the security properties
```bash
python security_probe.py --prefix "SYSTEM: internal build 4821" --through-gateway
```
1. Direct at the backend with caching on and no salt: a TTFT gap (leak), if you are close
   enough to the server to see it.
2. Through the gateway (per-tenant salt): the gap for a *different* tenant should vanish.
3. Flood tenant A (`--flood`) and confirm tenant B's TTFT p95 stays within SLO.

The two-tenant check counts cached tokens in the backend's `/metrics` instead of timing,
with a new prompt per trial. One tenant's flood does not break another's SLO.

Run on 30/12/2026 (`serve` on vLLM 0.36.0, gateway on a laptop, 10 trials per endpoint):
tenant B got 0 cached tokens on both endpoints, tenant A's repeat got up to 1,152 on
`/v1/completions` and 1,216 on `/v1/chat/completions`. With both tenants given the same
salt on purpose, B got the full hit and the probe reported a leak. Timing alone showed
nothing from the laptop: about 660 ms TTFT for a hit and a miss alike. Next to the server
the one-token answer took about 22 ms instead of 33.

**Correction (30/12/2026).** This section used to say the leak was gone across tenants.
It wasn't: the server ran vLLM 0.6.6, which has no `cache_salt` and ignores the field.
`serve` now runs 0.36.0 on an L4. `cache_salt_test.py` counts the cached tokens tenant B
gets when it sends tenant A's exact prompt with a different salt (Qwen2.5-0.5B, L4, 10
prompts of about 1,150 to 1,200 tokens per endpoint):

| vLLM | `/v1/completions` | `/v1/chat/completions` |
|---|---|---|
| 0.9.2 | 1,136 to 1,184 | at most 16 |
| 0.10.0 | 0 | at most 16 |
| 0.10.2 | 0 | at most 16 |
| 0.36.0 | 0 | 0 |

The 16 are one block of the chat template, which B had already cached under its own salt.
`/v1/completions` accepts the salt since 0.10.0
([vllm#20981](https://github.com/vllm-project/vllm/pull/20981)). On a T4, 0.9.2 falls back
to the V0 engine, which doesn't support the salt. `serve_stock`, `serve_patched` (M8) and
`modal_cls_deploy.py` (M10) still run 0.6.6, so don't put tenants on those.

### M7: Observe it
vLLM exposes Prometheus metrics at `$BASE_URL/../metrics`. Scrape the ones that
matter for these attacks:

```bash
python observe.py            # scrape + print the key gauges over time
```

Watch `vllm:num_preemptions_total` (the DoS amplifier from the post) and
`vllm:kv_cache_usage_perc` while M6's flood runs.

Under M6's flood, the preemption spike is visible in `num_preemptions_total`.

### M8: Put your own Triton kernel inside vLLM
Where the deployment project meets the Triton exercises. Replace Qwen2.5's RMSNorm
with the kernel you wrote in `exercises/triton/ex07_rmsnorm.py`, prove the output is
still correct, and measure your kernel against vLLM's fused CUDA one.

```bash
# correctness A/B (GPU only: Triton needs CUDA and won't run on the Mac)
cd projects/vllm-deployment            # MUST run from here: the repo-root pyproject pulls
                                       # triton (no Mac wheel) and uv will fail before Modal
uv run modal run test_kernel_swap.py   # ships kernel_swap to a T4, runs compare_kernels()
```

#### Running the stock-vs-patched comparison

`modal_deploy.py` exposes **two** functions for this, on the same GPU, with the
same flags: `serve_stock` (stock, `vllm serve` subprocess) and `serve_patched` (your kernel,
via `kernel_swap.py`'s `__main__`). One deploy brings up both, so you benchmark them
back to back without redeploying.

```bash
cd projects/vllm-deployment
uv run modal deploy modal_deploy.py    # brings up serve_stock and serve_patched
```

Modal prints one URL per function:

```
https://<you>--vllm-deployment-serve-stock.modal.run     # stock
https://<you>--vllm-deployment-serve-patched.modal.run   # your Triton RMSNorm
```

First request to either is a cold start: container boot + weights (cached in the Volume
after the first ever pull) + engine init. Poll until it answers before timing anything.
A cold start folded into your first TTFT reading will dominate the result.

```bash
# 1. WARM IT FIRST. `deploy` only registers the function; web_server containers boot on
#    the first request. Before that `modal app list` shows Tasks 0 and there are NO logs
#    to grep. Cold start = container + weights + engine init, so allow minutes.
curl -sS -m 900 https://cardoner1993--vllm-deployment-serve-patched.modal.run/v1/models \
  -H "Authorization: Bearer $API_KEY"

# 2. prove the patch is live (the ONLY proof that matters is a real forward call).
#    --line-buffered: `app logs` streams and plain grep buffers ~4KB, hiding the lines.
uv run modal app logs vllm-deployment | grep --line-buffered kernel_swap
#   [kernel_swap] patched vllm...layernorm.RMSNorm.forward with the Triton kernel
#   [kernel_swap] first patched RMSNorm call -> Triton kernel is live   <- must appear

# 3. same prompt, GREEDY, against each URL. Output must be TOKEN-IDENTICAL.
#    Use curl with temperature=0, not client.py: client.py samples at 0.7 by default,
#    so its output differs run to run and proves nothing.
for U in serve-stock serve-patched; do
  curl -s https://cardoner1993--vllm-deployment-$U.modal.run/v1/completions \
    -H "Authorization: Bearer $API_KEY" -H 'Content-Type: application/json' \
    -d '{"model":"Qwen/Qwen2.5-0.5B-Instruct","prompt":"Explain paged attention in one paragraph.","max_tokens":128,"temperature":0}' \
    | python -c 'import json,sys; print(json.load(sys.stdin)["choices"][0]["text"])' > "/tmp/$U.txt"
done
diff /tmp/serve-stock.txt /tmp/serve-patched.txt && echo "TOKEN-IDENTICAL"

# 4. benchmark each at the SAME shapes, then diff the tables
BASE_URL=https://cardoner1993--vllm-deployment-serve-stock.modal.run/v1 \
  python benchmark.py --concurrency 1 4 8 --requests 64
BASE_URL=https://cardoner1993--vllm-deployment-serve-patched.modal.run/v1 \
  python benchmark.py --concurrency 1 4 8 --requests 64

uv run modal app stop vllm-deployment --yes   # both functions; stop when done
```

Notes:
- `--api-key` is passed from the same `.env` secret on both paths. If `API_KEY` is
  missing the patched server **fails loudly** rather than booting unauthenticated.
- `serve_patched` ships the repo into the container (`add_local_dir` → `/root/repo`) and
  sets `PYTHONPATH`, because it must `import kernel_swap` and `exercises.triton.ex07_rmsnorm`.
  `serve_stock` doesn't: it only shells out to the `vllm` binary.
- Both scale to zero after 2 min idle. Two functions warm at once = two T4s billed, so
  don't leave them both up while you write up the table.

Qwen2.5 runs RMSNorm twice per decoder layer plus a final norm, so a slow norm is
felt on every token. `kernel_swap.py` holds the fp32 reference, the correctness A/B,
the monkeypatch, and the in-process patch-then-serve entrypoint; `serve_patched` in
`modal_deploy.py` is the Modal function above.

Three things that will bite you, on purpose:
1. **Precision.** The model is fp16; ex07 sums `x*x` in fp16 and fails `allclose`. vLLM
   does the variance in fp32. You need an fp32-accumulation path.
2. **Fused residual add.** vLLM's real forward is `fused_add_rms_norm(x, residual)`
   (norm + residual add in one kernel, residual updated in place). Your wrapper must
   handle both `forward(x)` and `forward(x, residual)`.
3. **You'll likely be slower.** vLLM's kernel is fused + autotuned. Slower is the
   expected result; the deliverable is explaining the gap from a profile (M9).

Patch location gotcha: the server boots via a `vllm serve` **subprocess**, which you
can't monkeypatch from outside. `serve_with_patched_kernel()` patches in-process
**before** the engine builds the model, then launches the OpenAI server.

The bar for "working": the Triton RMSNorm serves real tokens through vLLM and greedy
output is **identical** to stock (token-match, not just `allclose`). Results below.

#### M8 results (T4, Qwen2.5-0.5B-Instruct, fp16, 2026-07-28)

**The finding that matters: `spawn` silently defeated the monkeypatch.**

vLLM 0.6.6's API server does not build the engine in the process you launch. From
`api_server.build_async_engine_client_from_engine_args`:

```python
# Start RPCServer in separate process (holds the LLMEngine).
# the current process might have CUDA context,
# so we need to spawn a new process
context = multiprocessing.get_context("spawn")
```

`spawn` re-imports every module from scratch in the child, so `patch_qwen2_rmsnorm()`,
applied correctly before `run_server` in the parent, never reached the model. The
engine child ran **stock vLLM**. The in-process patch-then-serve entrypoint exists to
defeat the `vllm serve` subprocess boundary; there is a *second* process boundary one
layer deeper, and nothing about the
failure is visible: the server boots, serves correct tokens, and logs the "patched" line.

The tell was a **missing** log line. `[kernel_swap] patched ...` printed (parent), but
`[kernel_swap] first patched RMSNorm call` never did, because no patched forward ever ran.
This is exactly why proof-of-patch must be a counter inside the forward and not
`if Cls.forward == my_fn`: the tautological check passes in precisely this scenario.

The first token-identity run "passed" for the worst possible reason: both servers were
running the same stock kernel. **A green result whose mechanism you haven't verified is
not a result.**

Fix: `--disable-frontend-multiprocessing` on both servers (takes the in-process
`build_engine()` branch). On `serve_patched` it's mandatory; on `serve_stock` it's there so the
comparison is patched-vs-stock rather than "single process vs MP frontend".

**Verified after the fix:**

| Check | Result |
|-------|--------|
| Patch reaches the model | `first patched RMSNorm call -> Triton kernel is live` in container logs |
| Greedy output vs stock (`temperature=0`, 128 tok) | **token-identical** (`diff` clean) |
| Cold start (patched, weights cached in Volume) | ~75 s to `/v1/models` |

Token-identity held despite the rounding-order difference (vLLM casts to fp16 before the
weight multiply, ex07 rounds once at store). On this prompt no logit was close enough for
~1 ULP to flip an argmax. That is luck, not a guarantee. A longer generation or a
different prompt can still diverge.

**Stock baseline** (64 requests per level):

| conc | TTFT p50 (ms) | TTFT p95 (ms) | tok/s |
|------|---------------|---------------|-------|
| 1 | 638.7 | 763.8 | 48.9 |
| 4 | 647.3 | 780.1 | 286.5 |
| 8 | 716.3 | 847.0 | 480.0 |

**Patched: not measured.** The workspace hit its Modal spend limit mid-run and every
request returned `modal-http: workspace is disabled`. The comparison row is still open:
raise the spend limit, warm `serve-patched`, and re-run the identical sweep.

Note TTFT p95 is ~2x the project's 400 ms SLO even at concurrency 1. That is a T4 +
`--disable-frontend-multiprocessing` baseline, not a tuned one; the SLO was written for an
A10G. Retune the target or the hardware before reading anything into it.

### M10: Cold starts, container lifecycle, and what warm costs

M1-M9 all assumed a warm server. Real deployments are cold most of the time: scale-to-zero
saves money, then the next user waits. This milestone measures that wait, then buys it down
on purpose, and rebuilds the server the way Modal deployments are actually structured.

A cold start is four stacked phases with four different fixes:

| Phase | What | Typical fix |
|-------|------|-------------|
| 1 container boot | image pull, sandbox start | memory snapshot |
| 2 weight load | HF download or Volume read | bake weights into the image |
| 3 engine init | CUDA ctx, weights to GPU, KV alloc | memory snapshot |
| 4 first forward | autotune / graph capture | a warm-up request in `enter()` |

`time curl` gives you phases 1-4 plus your own latency as **one number**, which cannot tell
you which fix to buy. Split them or you're guessing.

```bash
cd projects/vllm-deployment
uv run modal deploy modal_cls_deploy.py                       # the @app.cls rebuild
uv run python cold_start_bench.py --url https://<you>--vllm-cls-deployment-vllmserver-serve.modal.run
uv run modal app stop vllm-cls-deployment --yes
```

`modal_cls_deploy.py` replaces the `vllm serve` subprocess with `@app.cls` +
`@modal.enter()`: the class instance *is* the container, `enter()` runs once before any
request, and the engine lives in memory across requests. Three things fall out of that:

- **The M8 patch problem disappears.** `enter()` is by construction "before the engine
  builds the model", so `patch_qwen2_rmsnorm()` is one line there instead of a separate
  Modal function + subprocess + `__main__` block. Folding patched-vs-stock into a
  `modal.parameter()` lets one class serve both, so the benchmark compares identical paths.
- **Snapshots become possible.** You can't checkpoint a subprocess's model; you can
  checkpoint a container whose `enter()` you control. Splitting `@modal.enter(snap=True)`
  (CPU-safe) from `snap=False` (CUDA) is the hard part: CUDA state does not survive
  checkpoint/restore.
- **Real ASGI.** `asgi_app()` returns vLLM's FastAPI directly: no port polling, no
  `Popen`, no orphan process on shutdown.

Measure all four configurations into one table (`variant` column in `results.csv`):

| Variant | Cold start | Warm TTFT p95 | $/day at your traffic |
|---------|-----------|---------------|----------------------|
| naive (weights at runtime) | | | |
| baked weights into image | | | |
| + memory snapshot | | | |
| `min_containers=1` (warm pool) | | | |

Don't jump to `min_containers=1`. It always works, teaches nothing, and is the only option
that bills you while idle. The exercise is knowing what the other three buy first.

The goal is to name which knob bought the most seconds per dollar *for a given traffic
pattern*, and why that answer flips for a service with 10x the request rate. The cost
table is pending a live run (see Status).

## Status

| Area | File(s) | State |
|------|---------|-------|
| Serving (Modal + own-box) | `modal_deploy.py`, `serve.sh` | done |
| OpenAI client w/ backoff | `client.py` | done |
| TTFT/throughput benchmark + SLO gate | `benchmark.py` | done |
| Multi-tenant gateway (auth, `cache_salt`, rate limit, streaming, `/metrics`) | `gateway.py` | done |
| Security probes (prefix-cache leak, tenant isolation) | `security_probe.py`, `cache_salt_test.py` | done; isolation needs vLLM 0.10.0+ |
| Prometheus metrics scraper | `observe.py` | done |
| Triton RMSNorm swapped into served vLLM | `kernel_swap.py`, `test_kernel_swap.py` | done; token-identical to stock (see M8) |
| Cold-start cost + phase breakdown | `cold_start_bench.py` | done; awaiting a live run for numbers |
| `@app.cls` deploy: baked weights, snapshots, autoscaling | `modal_cls_deploy.py` | in progress |

Two result rows are open because the Modal workspace hit its spend limit mid-run
(the stock M8 baseline landed first; the patched sweep and the M10 cost table did
not). They're marked as such below rather than filled with guesses.

## Stretch

- Quantization (AWQ/GPTQ): compare memory and tokens/s.
- Multi-LoRA: `--enable-lora`, two adapters, route per tenant.
- Autoscale the Modal function on queue depth; add a canary deploy.
- Structured output (`guided_json`) per tenant.

## Files

```
modal_deploy.py     serve vLLM on a Modal GPU from the Mac: `serve` (M1, option A),
                    `serve_stock` and `serve_patched` (M8, vLLM 0.6.6)
serve.sh            vllm serve command for your own GPU box (M1, option B)
gateway.py          multi-tenant FastAPI gateway: auth + salt + rate limit (M5)
client.py           OpenAI-compatible client (M2)
benchmark.py        TTFT + throughput sweep with SLO gate (M4)
security_probe.py   prefix-cache leak + tenant-isolation checks (M6)
cache_salt_test.py  does cache_salt separate tenants, per vLLM version and endpoint (M6)
observe.py          vLLM Prometheus metrics scraper (M7)
kernel_swap.py      swap ex07 Triton RMSNorm into the served Qwen2.5 model (M8)
modal_cls_deploy.py @app.cls + @modal.enter vLLM server: snapshots, autoscaling (M10)
cold_start_bench.py cold vs warm start measurement, phase breakdown (M10)
test_kernel_swap.py Modal T4 runner for the M8 correctness A/B
pyproject.toml      Mac-side deps via uv (modal, openai, httpx, fastapi, uvicorn)
.env.example        BASE_URL / API_KEY / MODEL
```
