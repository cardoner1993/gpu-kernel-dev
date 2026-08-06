"""M4 measure TTFT and throughput across a concurrency sweep.

Fires `--requests` chat completions at each `--concurrency` level, streaming so we
can time the FIRST token (TTFT) separately from total generation. Prints a table.

    python benchmark.py --concurrency 1 2 4 8 16 --requests 64

"""
from __future__ import annotations

import argparse
import csv
import os
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import sys

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

PROMPT = "Write a short paragraph about GPU memory bandwidth."


def one_request(client: OpenAI, model: str) -> tuple[float, float, int]:
    """Return (ttft_s, total_s, completion_tokens) for a single streamed request."""
    t0 = time.perf_counter()
    ttft = None
    tokens = 0
    stream = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": PROMPT}],
        max_tokens=128,
        temperature=0.7,
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content if chunk.choices else None
        if delta:
            if ttft is None:
                ttft = time.perf_counter() - t0
            tokens += 1
    total = time.perf_counter() - t0
    return (ttft or total, total, tokens)


def summarise(ttfts: list[float], tokens: list[int],
              wall_s: float, attempts: int, errors: int = 0) -> dict:
    """Reduce one concurrency level's raw samples into a summary row.

    Args:
        ttfts: per-request time-to-first-token, seconds (successes only).
        tokens: per-request completion-token counts.
        wall_s: wall-clock seconds for the whole level (drives throughput).
        attempts: total requests fired at this level (successes + errors) — the
            denominator for error rate. `ttfts` holds successes only, so it is NOT
            a valid denominator.
        errors: count of failed/timed-out requests.

    Returns:
        Dict with TTFT p50/p95 in ms, aggregate throughput (tok/s over wall time),
        successful request count, error count, and error rate.
    """
    total_tokens = sum(tokens)
    ttfts.sort()
    ttft_p50 = statistics.median(ttfts) if ttfts else None
    ttft_p95 = statistics.quantiles(ttfts, n=20)[-1] if len(ttfts) > 1 else ttft_p50
    error_rate = errors / attempts if attempts else 0.0
    return {
        "ttft_p50_ms": None if ttft_p50 is None else round(ttft_p50 * 1000, 1),
        "ttft_p95_ms": None if ttft_p95 is None else round(ttft_p95 * 1000, 1),
        "throughput_tok_s": round(total_tokens / wall_s, 1) if wall_s else 0.0,
        "requests": len(ttfts),
        "errors": errors,
        "error_rate": round(error_rate, 4),
    }


def run_level(client: OpenAI, model: str, concurrency: int, requests: int) -> dict:
    """Run one concurrency level and return its summary row.

    Fires `requests` streamed completions through a ThreadPoolExecutor of
    `max_workers=concurrency`, collecting per-request timings under a lock, then
    hands them to `summarise` along with the level's wall-clock time.

    Args:
        client: OpenAI-compatible client pointed at the vLLM/gateway endpoint.
        model: model id to request.
        concurrency: number of in-flight requests (thread pool size).
        requests: total requests to fire at this level.

    Returns:
        The `summarise` dict with an added `concurrency` key.
    """
    ttfts: list[float] = []
    toks: list[int] = []
    errors: int = 0
    lock = threading.Lock()

    # Warmup: fire a few untimed requests so cold compile / cache miss on the first
    # request does not inflate this level's p95. Results are discarded.
    # NOTE: these reuse PROMPT, so with --enable-prefix-caching they also warm the
    # prefix cache -- timed TTFTs below are steady-state (cache-hit), not fresh-prefix.
    warmup = min(concurrency, requests)

    def _warm(_: int) -> None:
        try:
            one_request(client, model)
        except Exception:
            pass

    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        list(ex.map(_warm, range(warmup)))

    def worker(_: int) -> None:
        nonlocal errors
        try:
            ttft, total, t = one_request(client, model)
        except Exception as e:
            print(f"Exception found. Reason {str(e)}")
            with lock:
                errors += 1
            return
        with lock:
            ttfts.append(ttft)
            toks.append(t)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        list(ex.map(worker, range(requests)))
    wall = time.perf_counter() - t0
    row = summarise(ttfts, toks, wall, requests, errors)
    row["concurrency"] = concurrency
    return row


def main() -> None:
    """CLI entry point: sweep the concurrency levels and print a TTFT/throughput table.

    Reads BASE_URL / API_KEY / MODEL from the environment (.env), runs each
    `--concurrency` level for `--requests` requests, and prints one row per level.
    With `--slo-ttft-p95-ms` set, it acts as a pass/fail SLO gate (exits non-zero
    on violation).
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--requests", type=int, default=32)
    ap.add_argument("--slo-ttft-p95-ms", type=float, default=None,
                    help="if set, exit non-zero when any level exceeds it")
    args = ap.parse_args()

    csv_file = "results.csv"
    file_exists = os.path.isfile(csv_file)
    fieldnames = ["concurrency", "ttft_p50_ms", "ttft_p95_ms", "throughput_tok_s", "requests", "errors", "error_rate"]

    client = OpenAI(
        base_url=os.environ.get("BASE_URL", "http://localhost:8000/v1"),
        api_key=os.environ.get("API_KEY", "dev-key-change-me"),
    )
    model = os.environ.get("MODEL", "Qwen/Qwen2.5-0.5B-Instruct")

    # Open in 'a' mode (append)
    with open(csv_file, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)

        # Write header ONLY if creating a brand-new file
        if not file_exists:
            writer.writeheader()

        print(f"{'conc':>4}  {'ttft_p50':>9}  {'ttft_p95':>9}  {'tok/s':>8}  {'n':>4}")
        violation_happened = False
        for c in args.concurrency:
            row = run_level(client, model, c, args.requests)
            print(f"{row['concurrency']:>4}  {str(row['ttft_p50_ms']):>9}  "
                f"{str(row['ttft_p95_ms']):>9}  {row['throughput_tok_s']:>8}  {row['requests']:>4}")
            # One row per level appended to results.csv, so runs are comparable across
            # knob changes.
            writer.writerow(row)
            # SLO gate: a level whose ttft_p95_ms exceeds the threshold flags a
            # violation and exits non-zero at the end, so this can run as a CI check.
            p95 = row['ttft_p95_ms']
            if args.slo_ttft_p95_ms is not None and p95 is not None and args.slo_ttft_p95_ms < p95:
                print(f"slo_ttft_p95_ms is set and lower than ttft_p95_ms. Violation happended for {str(c)}")
                violation_happened = True
        
        sys.exit(1 if violation_happened else 0)
         



if __name__ == "__main__":
    main()
