# Projects

Bigger, end-to-end builds that go beyond the kata-style `exercises/`. Each project
is a real deliverable you operate, not a graded stub.

| Project | What you learn |
|---------|----------------|
| [`vllm-deployment/`](vllm-deployment/) | Serve a model with vLLM, tune the deployment knobs, benchmark TTFT/throughput, and probe the prefix-cache security behaviour from the blog series. |

## Where these run

The `exercises/` run entirely on the M4 (interpret mode / pure Python). Projects
that need a **GPU** follow the repo's track-2 model: you develop the client and
ops tooling on the Mac, and point it at a vLLM server running on a rented NVIDIA
box (Modal / RunPod / Vast / Lambda, ~$0.5-2/hr) or a local CPU build. Every
script here talks to an OpenAI-compatible endpoint over HTTP, so the machine you
run the tools on does not need a GPU.
