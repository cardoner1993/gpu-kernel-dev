"""M5 the prefix-cache timing signal against a live vLLM server.

Ties the "Prefix Cache = Prompt Leak" post to a real deployment. Steps:
  1. Warm the cache by sending a request that starts with `--prefix`.
  2. Time a request with the SAME prefix (should hit the cache -> lower TTFT).
  3. Time a request with a DIFFERENT prefix (miss -> higher TTFT).
  4. Repeat the matching request but with a per-request `cache_salt`: the salt
     changes the block hash, so it misses even though the tokens match, and the
     TTFT gap disappears. That is the mitigation.

Requires the server started WITH --enable-prefix-caching (see serve.sh).
Timing on a shared network is noisy; we average `--trials` runs.

    python security_probe.py --prefix "SYSTEM: internal build 4821"

Note: `cache_salt` is passed via extra_body; the server must be a vLLM version
that supports it. If your build ignores it, step 4 will still show a gap.
"""
from __future__ import annotations

import argparse
import os
import statistics
import time
import math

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


def avg_ttft(fn, trials: int) -> float:
    xs = [fn() for _ in range(trials)]
    return statistics.mean(xs)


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


def two_tenant_isolation(gateway_url: str, prefix: str, trials: int) -> None:
    """Prove tenant isolation through the gateway.

    Tenant A and tenant B use different API keys, so the gateway assigns them
    different cache_salts. A warms the cache with `prefix`; B then sends the SAME
    prefix and must MISS (its salt differs) despite identical tokens — no cross-tenant
    leak; A repeats and HITs its own warm cache. Prints the three TTFTs and reports
    whether the A-vs-B gap is significant.
    """
    model = os.environ.get("MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
    prompt = prefix + " continue this text please"

    # 1. tenant A warms the cache under A's salt (gateway sets it from the key)
    timed_completion(gateway_url, "tenant-a-key", model, prompt)

    # 2. tenant B, SAME tokens but B's salt -> must miss (cold), no cross-tenant leak
    b_samples = [timed_completion(gateway_url, "tenant-b-key", model, prompt)
                 for _ in range(trials)]
    ttft_b = statistics.mean(b_samples)

    # 3. tenant A again, same prefix -> hits A's warm cache -> fast
    a_samples = [timed_completion(gateway_url, "tenant-a-key", model, prompt)
                 for _ in range(trials)]
    ttft_a = statistics.mean(a_samples)

    isolated = is_significant(a_samples, b_samples)

    print(f"tenant A (warmed, hit)   TTFT ~ {ttft_a*1000:7.1f} ms")
    print(f"tenant B (same tokens)   TTFT ~ {ttft_b*1000:7.1f} ms")
    print(f"A faster than B by ~ {(ttft_b - ttft_a)*1000:.1f} ms")
    print()
    if isolated:
        print("ISOLATION HOLDS: B missed despite identical tokens (different salt).")
    else:
        print("WARNING: no clear gap -- B may be reading A's cache, or just noise. "
              "Increase --trials.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="SYSTEM: internal build 4821 secret=hunter2")
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--through-gateway", action="store_true",
                    help="run the two-tenant isolation check via the gateway")
    args = ap.parse_args()

    if args.through_gateway:
        gateway_url = os.environ.get("GATEWAY_URL", "http://localhost:9000/v1")
        two_tenant_isolation(gateway_url, args.prefix, args.trials)
        return

    base_url = os.environ.get("BASE_URL", "http://localhost:8000/v1")
    api_key = os.environ.get("API_KEY", "dev-key-change-me")
    model = os.environ.get("MODEL", "Qwen/Qwen2.5-0.5B-Instruct")

    match_prompt = args.prefix + " continue this text please"
    other_prompt = "UNRELATED unrelated prompt with no shared prefix at all here"

    # 1. warm the cache with the prefix
    timed_completion(base_url, api_key, model, match_prompt)

    # 2/3. matching (hit) vs non-matching (miss)
    hit = avg_ttft(lambda: timed_completion(base_url, api_key, model, match_prompt), args.trials)
    miss = avg_ttft(lambda: timed_completion(base_url, api_key, model, other_prompt), args.trials)

    # 4. matching tokens but a distinct salt -> should miss like a cold request
    salted = avg_ttft(
        lambda: timed_completion(base_url, api_key, model, match_prompt, cache_salt="tenant-x"),
        args.trials,
    )

    print(f"cached prefix (hit)      TTFT ~ {hit*1000:7.1f} ms")
    print(f"different prefix (miss)  TTFT ~ {miss*1000:7.1f} ms")
    print(f"same tokens + cache_salt TTFT ~ {salted*1000:7.1f} ms")
    print()
    print(f"hit is faster than miss by ~ {(miss-hit)*1000:.1f} ms  (the oracle)")
    print(f"with a salt the gap should shrink toward the miss baseline")
    print("(expect noise; increase --trials if the numbers are not separated)")


if __name__ == "__main__":
    main()
