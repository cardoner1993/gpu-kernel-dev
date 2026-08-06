"""M7 scrape vLLM's Prometheus metrics and watch the ones that matter.

vLLM exposes a Prometheus endpoint at `<server>/metrics` (note: NOT under /v1).
For the attacks in this project, two gauges tell the story:

  vllm:num_preemptions_total   the DoS amplifier (each preemption = wasted recompute)
  vllm:gpu_cache_usage_perc    KV-cache pressure (rises before preemptions start)

Run this in one terminal while you fire benchmark.py --flood in another.

    python observe.py --interval 2
"""
from __future__ import annotations

import argparse
import os
import time
from urllib.parse import urljoin

import httpx
from dotenv import load_dotenv

load_dotenv()

# metrics live at the server root, not the /v1 base. Derive it from BASE_URL.
BASE_URL = os.environ.get("BASE_URL", "http://localhost:8000/v1")
METRICS_URL = urljoin(BASE_URL.rstrip("/") + "/", "../metrics")

WATCH = ("vllm:num_preemptions_total", "vllm:gpu_cache_usage_perc",
         "vllm:num_requests_running", "vllm:num_requests_waiting")


def parse_prometheus(text: str, names: tuple[str, ...]) -> dict[str, float]:
    """Pull the named metrics out of Prometheus text format.

    Lines look like `vllm:gpu_cache_usage_perc{...} 0.83`. Comment lines (starting
    with '#') are skipped; each remaining line is split into the metric name (before
    '{' or the first space) and its trailing float. Returns {name: value} for names
    in `names`; a per-model name keeps its last-seen value.
    """
    target_names = set(names)
    metrics: dict[str, float] = {}

    for line in text.splitlines():
        line = line.strip()
        # Skip empty lines or starting with #
        if not line or line.startswith("#"):
            continue

        # Separate metric from value.
        try:
            metric_part, value_str = line.rsplit(maxsplit=1)
            value = float(value_str)
        except Exception as e:
            print(f"Expection. Reason {str(e)}")
            continue

        # Take the metric name and strip from gpu_cache_usage_perc{...}
        metric_name = metric_part.split('{')[0].strip()
        if metric_name in target_names:
            metrics[metric_name] = value

    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=float, default=2.0)
    args = ap.parse_args()

    print(f"scraping {METRICS_URL} every {args.interval}s (Ctrl-C to stop)\n")
    print("  ".join(f"{n.split(':')[-1]:>22}" for n in WATCH))
    with httpx.Client(timeout=10.0) as c:
        while True:
            try:
                text = c.get(METRICS_URL).text
                vals = parse_prometheus(text, WATCH)
                print("  ".join(f"{vals.get(n, float('nan')):>22.3f}" for n in WATCH))
            except Exception as e:  # noqa: BLE001 - keep polling on transient errors
                print(f"scrape error: {e}")
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
