#!/usr/bin/env bash
# M1 run vLLM's OpenAI-compatible server. Run this ON THE GPU BOX (or a CPU build).
# Each flag maps to a deployment knob you tune in M3.
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
API_KEY="${API_KEY:-dev-key-change-me}"
PORT="${PORT:-8000}"

vllm serve "$MODEL" \
  --host 0.0.0.0 \
  --port "$PORT" \
  --api-key "$API_KEY" \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 64 \
  --enable-prefix-caching
# CPU-only box (no NVIDIA GPU): install the vLLM CPU build and add:  --device cpu
# Disable KV reuse to compare in M3/M5:  --no-enable-prefix-caching
