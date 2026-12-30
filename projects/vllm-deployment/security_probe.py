"""M5 the prefix-cache timing signal against a live vLLM server.

Ties the "Prefix Cache = Prompt Leak" post to a real deployment. Each trial sends a new
prompt (miss), the same prompt again (hit) and the same prompt with a `cache_salt` (should
miss). Timing on a shared network is noisy; raise --trials if the numbers overlap.

    python security_probe.py --prefix "SYSTEM: internal build 4821"
    python security_probe.py --through-gateway     # two tenants, counts cached tokens

Requires the server started WITH --enable-prefix-caching, and vLLM 0.10.0 or later for
`cache_salt` on /v1/completions. Older versions ignore it and still answer 200.
"""
from __future__ import annotations

import argparse
import os
import statistics
import time
import math
import uuid

import httpx
from dotenv import load_dotenv

load_dotenv()

IS_SIGNIFICANT_COHEN: float = 0.8


def timed_completion(base_url: str, api_key: str, model: str, prompt: str,
                     cache_salt: str | None = None) -> float:
    """Send one streamed completion, return TTFT in seconds."""
    body: dict = {
        "model": model,
        "prompt": prompt,
        "max_tokens": 8,
        "temperature": 0.0,
        "stream": True,
    }
    if cache_salt is not None:
        body["cache_salt"] = cache_salt

    t0 = time.perf_counter()
    with httpx.stream("POST", f"{base_url}/completions", json=body,
                      headers={"Authorization": f"Bearer {api_key}"},
                      timeout=60.0) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if line and line.startswith("data:") and "choices" in line:
                return time.perf_counter() - t0
    return time.perf_counter() - t0


def fresh_prompt(prefix: str) -> str:
    """`prefix` plus about 1,150 tokens nobody has sent before."""
    return prefix + " " + " ".join(uuid.uuid4().hex for _ in range(40))


def is_significant(hit_samples: list[float], miss_samples: list[float]) -> bool:
    """Decide whether the hit/miss TTFT gap is real, not jitter.

    Averages alone lie under jitter, so this computes Cohen's d over the raw per-trial
    samples: d = (mean_miss - mean_hit) / pooled_std, where
    pooled_std = sqrt(((n1-1)*s1**2 + (n2-1)*s2**2) / (n1+n2-2)). Returns True when
    d exceeds the 0.8 threshold.
    """
    if any(len(item) < 2 for item in [hit_samples, miss_samples]):
        raise ValueError("hit_samples and miss_samples must have 2 or more samples")
    mean_hit, mean_miss = statistics.mean(hit_samples), statistics.mean(miss_samples)
    s1, s2 = statistics.stdev(hit_samples), statistics.stdev(miss_samples)
    n1, n2 = len(hit_samples), len(miss_samples)
    pooled_std = math.sqrt(((n1-1)*s1**2 + (n2-1)*s2**2) / (n1+n2-2))
    cohen_d = (mean_miss - mean_hit) / pooled_std
    bool_is_significant = True if cohen_d > IS_SIGNIFICANT_COHEN else False
    return bool_is_significant


def cached_tokens(metrics_url: str) -> float:
    """Total prompt tokens the backend has served from its prefix cache."""
    text = httpx.get(metrics_url, timeout=10.0).raise_for_status().text
    return sum(float(line.rsplit(" ", 1)[1]) for line in text.splitlines()
               if line.startswith("vllm:prefix_cache_hits_total"))


def two_tenant_isolation(gateway_url: str, metrics_url: str, prefix: str, trials: int) -> bool:
    """Tenant B must get nothing from tenant A's cache through the gateway.

    Counts cached tokens on the backend instead of timing: over a network the gap is
    smaller than the jitter. Every trial uses a new prompt, otherwise B hits its own cache
    from the previous trial. Run it with no other traffic on the backend.
    """
    model = os.environ.get("MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
    isolated = True
    for path in ("completions", "chat/completions"):
        rows = []
        for _ in range(trials):
            prompt = fresh_prompt(prefix)
            body = ({"prompt": prompt} if path == "completions"
                    else {"messages": [{"role": "user", "content": prompt}]})
            row = []
            for key in ("tenant-a-key", "tenant-b-key", "tenant-a-key"):
                before = cached_tokens(metrics_url)
                httpx.post(f"{gateway_url}/{path}",
                           json={"model": model, "max_tokens": 1, "temperature": 0, **body},
                           headers={"Authorization": f"Bearer {key}"},
                           timeout=60.0).raise_for_status()
                time.sleep(1)
                row.append(cached_tokens(metrics_url) - before)
            rows.append(row)
        first, other, again = (max(c) for c in zip(*rows))
        # B may reuse the short shared start (chat template, --prefix) it cached under its own salt.
        ok = other < min(r[2] for r in rows) / 2
        isolated &= ok
        print(f"/v1/{path}: max cached tokens  A first {first:.0f} | "
              f"B same prompt {other:.0f} | A again {again:.0f}  -> "
              f"{'isolated' if ok else 'LEAK'}")
    return isolated


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="SYSTEM: internal build 4821 secret=hunter2")
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--through-gateway", action="store_true",
                    help="run the two-tenant isolation check via the gateway")
    args = ap.parse_args()

    if args.through_gateway:
        gateway_url = os.environ.get("GATEWAY_URL", "http://localhost:9000/v1")
        backend = os.environ.get("BASE_URL", "http://localhost:8000/v1")
        metrics_url = backend.rstrip("/").removesuffix("/v1") + "/metrics"
        raise SystemExit(not two_tenant_isolation(gateway_url, metrics_url, args.prefix, args.trials))

    base_url = os.environ.get("BASE_URL", "http://localhost:8000/v1")
    api_key = os.environ.get("API_KEY", "dev-key-change-me")
    model = os.environ.get("MODEL", "Qwen/Qwen2.5-0.5B-Instruct")

    miss, hit, salted = [], [], []
    for _ in range(args.trials):
        prompt = fresh_prompt(args.prefix)
        for samples, salt in ((miss, None), (hit, None), (salted, uuid.uuid4().hex)):
            samples.append(timed_completion(base_url, api_key, model, prompt, cache_salt=salt))

    for name, xs in (("first time (miss)", miss), ("same prompt (hit)", hit),
                     ("same prompt, new salt", salted)):
        print(f"{name:<22} TTFT ~ {statistics.mean(xs)*1000:7.1f} ms")
    if not is_significant(hit, miss):
        print("hit vs miss gap is within the noise, so this says nothing about the salt")
        return
    print(f"hit vs miss gap is real, the salt {'hides' if is_significant(hit, salted) else 'does NOT hide'} it")


if __name__ == "__main__":
    main()
