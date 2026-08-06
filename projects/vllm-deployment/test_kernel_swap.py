"""Run the M8 RMSNorm correctness A/B on a Modal GPU (Triton needs CUDA).

    uv run modal run test_kernel_swap.py

Ships the repo to a T4 and calls kernel_swap.compare_kernels() there. Nothing
Triton/vLLM runs on the Mac: kernel_swap is imported INSIDE the container function, so
the laptop only needs `modal`. The image pins the same vllm/transformers as
modal_deploy.py so the vLLM RMSNorm compared against matches what is served.
"""
from pathlib import Path

import modal

PROJ_DIR = "/root/repo/projects/vllm-deployment"

image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "vllm==0.6.6.post1", "transformers==4.47.1"
)

# Modal re-imports this module INSIDE the container as /root/test_kernel_swap.py, which has
# no parents[2] -> IndexError at container start. So the local-path work is local-only; the
# image is already built by then and add_local_dir only ever matters on the laptop.
if modal.is_local():
    # repo root = gpu-kernel-dev (two levels up from this file: projects/vllm-deployment/)
    REPO_ROOT = Path(__file__).resolve().parents[2]
    # ship the repo; skip the venv/caches so the upload stays small
    image = image.add_local_dir(
        str(REPO_ROOT),
        remote_path="/root/repo",
        copy=True,
        ignore=["**/.venv/**", "**/__pycache__/**", "**/.git/**", "**/*.pyc"],
    )

# /root/repo -> `exercises.triton.ex07_rmsnorm`; PROJ_DIR -> `import kernel_swap`
image = image.env({"PYTHONPATH": f"/root/repo:{PROJ_DIR}"})

app = modal.App("kernel-swap-test", image=image)


@app.function(gpu="T4")
def run_compare() -> None:
    import kernel_swap  # imported HERE: vllm + triton exist in the container, not on the Mac

    kernel_swap.compare_kernels()
    print("compare_kernels: PASS")


@app.local_entrypoint()
def main() -> None:
    run_compare.remote()
