"""M10 measure what a cold start actually costs, so you can pick a fix by numbers.

Every milestone up to here assumed a warm server. Real deployments spend most of their
life cold: scale-to-zero saves money, then the next user waits. Nobody knows how long
because nobody measured it. That is this file's job.

A cold start on Modal is FOUR phases stacked, and they have different fixes:

    1. container boot          image pull + sandbox start        ~seconds
    2. weight load             HF download or Volume read        seconds..minutes
    3. engine init             CUDA ctx, model to GPU, KV alloc  ~10s of seconds
    4. first forward           kernel autotune / graph capture   ~seconds

Fix (2) by baking weights into the image. Fix (1)+(3) with a memory snapshot. Fix all of
them by paying for a warm container. Which is worth it depends on YOUR traffic, and the
whole point of M10 is to answer that with a table instead of a vibe.

The trap: `time curl` measures phase 1+2+3+4 PLUS network latency PLUS queue wait as one
number, which can't tell you which fix to buy. The phases are split apart below
(phase_breakdown) so each fix can be judged on its own.

Run it (Mac side, no GPU needed here — the GPU is Modal's):
    cd projects/vllm-deployment
    uv run python cold_start_bench.py --url https://<you>--vllm-deployment-serve.modal.run
"""
from __future__ import annotations

import argparse
import csv
import requests
import time
from datetime import datetime
import json
import re
import subprocess
from typing import Dict
import os
import statistics

from dotenv import load_dotenv


def stop_app(app_name: str = "vllm-deployment",
             poll_interval_sec: int = 2, max_wait_sec: int = 300) -> None:
    """Force the next request to be a genuine cold start.

    Shells out to `modal app stop <app_name> --yes` and waits until Modal reports no
    running tasks (`modal app list`); without this the measurement times a warm container.
    scaledown_window is 2 min in modal_deploy.py, so waiting also works, but stopping is
    deterministic and faster.
    """
    subprocess.run(
        ["modal", "app", "stop", app_name, "--yes"],
        check=True,
        capture_output=True,
        text=True
    )
    deadline = time.monotonic() + max_wait_sec
    while time.monotonic() < deadline:
        res = subprocess.run(
            ["modal", "app", "list", "--json"],
            check=True,
            capture_output=True,
            text=True
        )
        apps = json.loads(res.stdout)
        target = next((a for a in apps if a.get("name") == app_name), None)

        # Field names drift across modal versions -- trust `active_tasks` only when the key
        # is actually present, else fall back to the state string. Verify against real
        # `modal app list --json` output. Bounded by max_wait_sec so a schema change can
        # never spin forever (or, if the key is missing, exit early on a stale count).
        if target is None:
            return
        tasks = target.get("active_tasks")
        if tasks is not None:
            if tasks == 0:
                return
        elif "stop" in str(target.get("state", "")).lower():
            return
        time.sleep(poll_interval_sec)

    print(f"warning: '{app_name}' still draining after {max_wait_sec}s; proceeding anyway.")


def time_first_token(url: str, api_key: str, prompt: str, timeout_s: int = 900) -> dict:
    """Fire ONE streaming request at a cold server; return the visible phase timings.

    Returns a dict of:
        - `wall_s`        request sent -> first token received
        - `connect_s`     request sent -> response headers received. Modal queues the
                          request until the container exists, so cold-start boot time
                          hides HERE, not in ttft_s.
        - `ttft_s`        response headers -> first token, the way benchmark.py measures it
    Streams on purpose: a non-streaming call collapses TTFT into total latency. The long
    timeout allows for a cold vLLM start exceeding 5 minutes. The delta against a warm call
    right after (no stop in between) is the cold-start cost.
    """
    headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

    # Format payload for standard OpenAI-compatible endpoints
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
    }

    t0 = time.perf_counter()

    with requests.post(
        url=url,
        json=payload,
        headers=headers,
        stream=True,
        timeout=timeout_s
    ) as response:
        # Measure metrics
        t_connect = time.perf_counter()
        response.raise_for_status()

        t_first_token = None
        for chunk in response.iter_content(chunk_size=None):
            if chunk:  # skip keepalive/empty frames; time the first real byte
                t_first_token = time.perf_counter()
                break
        if t_first_token is None:
            raise RuntimeError("stream closed before any token was received")

        wall_s = t_first_token - t0
        connect_s = t_connect - t0
        ttft_s = t_first_token - t_connect

        return {
            "wall_s" : wall_s,
            "connect_s" : connect_s,
            "ttft_s" : ttft_s
        }


def phase_breakdown(app_name: str = "vllm-deployment") -> dict:
    """Attribute the cold start to the four phases, from the container's own logs.

    Parses `modal app logs <app_name>` for the timestamps of Modal's container start,
    vLLM's model-loading lines ("Loading weights", "Loading model weights took"), the
    engine-ready line, and the first served request, then subtracts to get per-phase
    seconds. vLLM's own load timings are used rather than separate instrumentation. The
    weights-vs-engine-init split is what says whether baking weights or snapshotting is
    the better buy.

    Args:
        app_name: Name of the Modal app.

    Returns:
        Dict containing raw timestamps, phase durations in seconds, and a summary.
    """
    res = subprocess.run(
        ["modal", "app", "logs", app_name],
        check=True,
        capture_output=True,
        text=True
    )

    log_lines = res.stdout.strip().splitlines()

    # Matches ISO timestamps like 2026-08-06T10:15:30.123456Z or 2026-08-06 10:15:30
    ts_pattern = re.compile(r"(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?)")
    # vLLM explicit duration (e.g., "Loading model weights took 12.3456 s")
    weights_took_pattern = re.compile(r"[Ll]oading model weights took ([\d.]+) s")

    def parse_ts(line: str) -> datetime | None:
        m = ts_pattern.search(line)
        if not m:
            return None
        s = m.group(1).replace("Z", "")
        for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S",
                    "%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
            try:
                return datetime.strptime(s, fmt)
            except ValueError:
                continue
        return None

    # `modal app logs` spans EVERY trial's cold start. Each start re-loads weights, so the
    # LAST "Loading weights" line marks the newest boot -- parse only from there. Reading
    # the whole log would mix milestones across trials and the durations would be garbage.
    start_idx = 0
    for i, line in enumerate(log_lines):
        if "Loading weights" in line or "Loading model weights" in line:
            start_idx = i
    block = log_lines[start_idx:]

    timestamps: Dict[str, datetime] = {}
    vllm_weights_duration_s: float | None = None

    for line in block:
        dt = parse_ts(line)

        # First visible line proxies container start. True container boot (image pull +
        # sandbox) precedes any log line and shows up in connect_s, not here.
        if "container_start" not in timestamps and dt:
            timestamps["container_start"] = dt

        if ("Loading weights" in line or "Loading model weights" in line) \
                and "weights_start" not in timestamps and dt:
            timestamps["weights_start"] = dt

        w_match = weights_took_pattern.search(line)
        if w_match:
            vllm_weights_duration_s = float(w_match.group(1))
            if dt:
                timestamps["weights_end"] = dt

        low = line.lower()
        if ("init engine" in low or "vllm engine initialized" in low
                or "application startup complete" in low) \
                and "engine_ready" not in timestamps and dt:
            timestamps["engine_ready"] = dt

        if ("POST /" in line or "200 OK" in line) \
                and "first_request" not in timestamps and dt:
            timestamps["first_request"] = dt

    # 2. Compute Phase Durations
    durations: Dict[str, float] = {}

    # Weights phase (prefer vLLM's internal timing if captured)
    if vllm_weights_duration_s is not None:
        durations["weights_s"] = vllm_weights_duration_s
    elif "weights_start" in timestamps and "weights_end" in timestamps:
        durations["weights_s"] = (
            timestamps["weights_end"] - timestamps["weights_start"]
        ).total_seconds()

    # Engine Init phase (KV cache allocation, CUDA graph capture)
    if "weights_end" in timestamps and "engine_ready" in timestamps:
        durations["engine_init_s"] = (
            timestamps["engine_ready"] - timestamps["weights_end"]
        ).total_seconds()

    # Total boot phase (Container launch -> Server ready)
    if "container_start" in timestamps and "engine_ready" in timestamps:
        durations["total_boot_s"] = (
            timestamps["engine_ready"] - timestamps["container_start"]
        ).total_seconds()

    # Time to first served request from start
    if "container_start" in timestamps and "first_request" in timestamps:
        durations["total_to_first_request_s"] = (
            timestamps["first_request"] - timestamps["container_start"]
        ).total_seconds()

    # 3. Decision Verdict
    weights_s = durations.get("weights_s", 0.0)
    engine_init_s = durations.get("engine_init_s", 0.0)

    if weights_s > engine_init_s:
        recommendation = (
            "Baking weights into the Modal volume/image is the primary win."
        )
    else:
        recommendation = (
            "Memory profiling / CUDA graph snapshotting is the primary win."
        )

    summary = (
        f"We spend {weights_s:.2f} seconds on weights and "
        f"{engine_init_s:.2f} seconds on engine init. ({recommendation})"
    )

    return {
        "summary": summary,
        "durations_s": durations,
        "raw_timestamps": {k: v.isoformat() for k, v in timestamps.items()},
    }



def main() -> None:
    parser = argparse.ArgumentParser(description="cold vs warm start measurement")
    parser.add_argument("--url", required=True, help="Modal web URL (no trailing /v1)")
    parser.add_argument("--trials", type=int, default=3, help="cold starts to average")
    parser.add_argument("--app", default="vllm-deployment")
    parser.add_argument("--prompt", default="Explain paged attention in one sentence.")
    parser.add_argument("--variant", default="naive", help="Depl. variant (naive / baked / snapshot / warm-pool)")
    args = parser.parse_args()

    # Each trial is stop_app() -> cold time_first_token() -> warm time_first_token();
    # medians are reported because one trial is noise (image pull and HF cache hit rate
    # both vary). Rows append to results.csv with a `variant` column so all four M10
    # configurations (naive / baked / snapshot / warm-pool) land in one comparable table.
    cold_wall_times = []
    warm_wall_times = []
    cold_ttfts = []
    warm_ttfts = []

    load_dotenv()

    assert args.url is not None, "Please pass URL"
    app_url = f"{args.url.rstrip('/')}/v1/chat/completions"
    api_key = os.environ["API_KEY"]

    for trial in range(1, args.trials + 1):
        print(f"\n--- Trial {trial}/{args.trials} ---")

        # stop -> cold -> warm as one unit: a trial only counts if both requests land,
        # otherwise the cold/warm delta is computed from mismatched samples.
        try:
            print(f"Stopping app '{args.app}'...")
            stop_app(args.app)

            print("Measuring cold request...")
            cold_res = time_first_token(app_url, api_key=api_key, prompt=args.prompt)

            print("Measuring warm request...")  # no app stop -> hits the now-warm container
            warm_res = time_first_token(app_url, api_key=api_key, prompt=args.prompt)
        except (requests.RequestException, RuntimeError, subprocess.CalledProcessError) as e:
            print(f"Trial {trial} failed ({e.__class__.__name__}: {e}); skipping.")
            continue

        cold_wall_times.append(cold_res["wall_s"])
        cold_ttfts.append(cold_res["ttft_s"])
        warm_wall_times.append(warm_res["wall_s"])
        warm_ttfts.append(warm_res["ttft_s"])
        print(
            f"Cold -> Wall: {cold_res['wall_s']:.2f}s | Connect:"
            f" {cold_res['connect_s']:.2f}s | TTFT: {cold_res['ttft_s']:.2f}s"
        )
        print(
            f"Warm -> Wall: {warm_res['wall_s']:.2f}s | Connect:"
            f" {warm_res['connect_s']:.2f}s | TTFT: {warm_res['ttft_s']:.2f}s"
        )

    if not cold_wall_times:
        print("\nNo trials succeeded; nothing to report.")
        return

    # Compute medians to eliminate noise from cache/image pull variances
    median_cold_wall = statistics.median(cold_wall_times)
    median_warm_wall = statistics.median(warm_wall_times)
    cold_start_delta = median_cold_wall - median_warm_wall

    median_cold_ttft = statistics.median(cold_ttfts)
    median_warm_ttft = statistics.median(warm_ttfts)

    print("\n" + "=" * 50)
    print(f"VARIANT: {args.variant}")
    print(f"Median Cold Wall Time : {median_cold_wall:.2f}s")
    print(f"Median Warm Wall Time : {median_warm_wall:.2f}s")
    print(f"Cold-Start Overhead   : {cold_start_delta:.2f}s")
    print(f"Median Cold TTFT      : {median_cold_ttft:.2f}s")
    print(f"Median Warm TTFT      : {median_warm_ttft:.2f}s")
    print("=" * 50)

    # Split the last cold start into weights vs engine-init from the container logs.
    try:
        phases = phase_breakdown(args.app)
        print(phases["summary"])
        for name, secs in phases["durations_s"].items():
            print(f"  {name:<26}: {secs:.2f}s")
    except Exception as e:
        print(f"phase breakdown unavailable ({e.__class__.__name__}: {e})")

    # Reuse benchmark.py's columns so cold-start rows land in the same table.
    csv_file = "results.csv"
    file_exists = os.path.isfile(csv_file)
    fieldnames = [
        "concurrency",
        "ttft_p50_ms",
        "ttft_p95_ms",
        "throughput_tok_s",
        "requests",
        "errors",
        "error_rate",
        "variant",
    ]

    with open(csv_file, mode="a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()

        # Log Cold Run Metrics
        writer.writerow({
            "concurrency": 1,
            "ttft_p50_ms": round(median_cold_wall * 1000, 2),
            "ttft_p95_ms": round(max(cold_wall_times) * 1000, 2),
            "throughput_tok_s": 0.0,
            "requests": args.trials,
            "errors": 0,
            "error_rate": 0.0,
            "variant": f"{args.variant}-cold",
        })

        # Log Warm Run Metrics
        writer.writerow({
            "concurrency": 1,
            "ttft_p50_ms": round(median_warm_wall * 1000, 2),
            "ttft_p95_ms": round(max(warm_wall_times) * 1000, 2),
            "throughput_tok_s": 0.0,
            "requests": args.trials,
            "errors": 0,
            "error_rate": 0.0,
            "variant": f"{args.variant}-warm",
        })

if __name__ == "__main__":
    main()
