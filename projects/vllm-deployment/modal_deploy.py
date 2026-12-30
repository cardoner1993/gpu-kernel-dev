"""M1 (Modal path) serve vLLM on a rented GPU with one command, no box to manage.

Modal spins up a GPU container, installs vLLM, and exposes the OpenAI-compatible
server at a public HTTPS URL. You run this from the Mac; the GPU is Modal's.

Prereqs:
    uv sync                               # installs modal from pyproject.toml
    uv run modal token new                # one-time auth
    # API_KEY comes from .env (uploaded to the container at deploy via from_dotenv)

Deploy (persistent URL) or serve (ephemeral, live-reload while you iterate):
    modal deploy modal_deploy.py
    modal serve  modal_deploy.py

Modal prints a URL like https://<you>--vllm-deployment-serve.modal.run
Point your .env at it:
    BASE_URL=https://<you>--vllm-deployment-serve.modal.run/v1
    API_KEY=dev-key-change-me
    MODEL=Qwen/Qwen2.5-0.5B-Instruct

Then client.py / benchmark.py / security_probe.py all work unchanged.
"""
import modal
from pathlib import Path

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
# Cost control (see the "Modal free tier" section in README):
#   L4 is the smallest GPU here that current vLLM fully supports. The M8 kernel swap
#   stays on a T4 with vLLM 0.6.6, the version it patches. Scale-to-zero + the weight
#   cache below mean you only spend credits while actively testing.
GPU = "L4"
M8_GPU = "T4"
PORT = 8000

PROJ_DIR = "/root/repo/projects/vllm-deployment"

# vLLM image. Pin a version so deploys are reproducible. cache_salt needs >= 0.10.0.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.36.0", "huggingface_hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

m8_image = (
    modal.Image.debian_slim(python_version="3.12")
    # Pin the whole stack to one coherent, T4-working era. transformers is pinned
    # to the vllm-0.6.6 release window so a newer transformers can't drift the
    # imports vllm relies on.
    .pip_install("vllm==0.6.6.post1", "transformers==4.47.1", "huggingface_hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

# Cache downloaded weights across cold starts so you only pull the model once.
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)

app = modal.App("vllm-deployment")


@app.function(
    image=image,
    gpu=GPU,
    volumes={"/root/.cache/huggingface": hf_cache},
    secrets=[modal.Secret.from_dotenv()],   # uploads .env (API_KEY) into the container at deploy
    timeout=60 * 60,
    scaledown_window=60 * 2,      # scale to zero 2 min after last request (save credits)
)
@modal.concurrent(max_inputs=100)  # let one container handle many concurrent requests
@modal.web_server(port=PORT, startup_timeout=60 * 10)
def serve() -> None:
    import os
    import subprocess

    cmd = [
        "vllm", "serve", MODEL,
        "--host", "0.0.0.0",
        "--port", str(PORT),
        "--api-key", os.environ["API_KEY"],
        "--max-model-len", "4096",
        "--gpu-memory-utilization", "0.90",
        "--max-num-seqs", "64",
        "--enable-prefix-caching",
    ]
    subprocess.Popen(" ".join(cmd), shell=True)


@app.function(
    image=m8_image,
    gpu=M8_GPU,
    volumes={"/root/.cache/huggingface": hf_cache},
    secrets=[modal.Secret.from_dotenv()],   # uploads .env (API_KEY) into the container at deploy
    timeout=60 * 60,
    scaledown_window=60 * 2,      # scale to zero 2 min after last request (save credits)
)
@modal.concurrent(max_inputs=100)  # let one container handle many concurrent requests
@modal.web_server(port=PORT, startup_timeout=60 * 10)
def serve_stock() -> None:
    """Stock vLLM 0.6.6 on a T4: the baseline for serve_patched (M8), nothing else."""
    import os
    import subprocess

    cmd = [
        "vllm", "serve", MODEL,
        "--host", "0.0.0.0",
        "--port", str(PORT),
        "--api-key", os.environ["API_KEY"],
        "--dtype", "half",            # T4 (compute 7.5) has no bfloat16; force float16
        "--max-model-len", "4096",
        "--gpu-memory-utilization", "0.90",
        "--max-num-seqs", "64",
        "--enable-prefix-caching",
        # Matches serve_patched, which REQUIRES it (spawn would re-import away the kernel
        # patch). Kept here too so stock-vs-patched compares the same process topology,
        # not "MP frontend vs single process".
        "--disable-frontend-multiprocessing",
    ]
    subprocess.Popen(" ".join(cmd), shell=True)


# serve_patched needs the same GPU/volume/secret setup as serve_stock() plus the repo riding
# along so the container can `import kernel_swap`. Modal re-imports THIS module inside the
# container as /root/modal_deploy.py, where parents[2] does not exist -- so the path work
# is local-only. /root/repo -> `exercises.triton.ex07_rmsnorm`; PROJ_DIR -> `import kernel_swap`.
# .env() is a BUILD step, so it must come BEFORE add_local_dir: Modal refuses build steps
# after add_local_* (those files are mounted at container start, not baked into the image).
patched_image = m8_image.env({"PYTHONPATH": f"/root/repo:{PROJ_DIR}"})
if modal.is_local():
    REPO_ROOT = Path(__file__).resolve().parents[2]
    patched_image = patched_image.add_local_dir(   # last: keeps edits from rebuilding the image
        str(REPO_ROOT),
        remote_path="/root/repo",
        ignore=["**/.venv/**", "**/__pycache__/**", "**/.git/**", "**/*.pyc"],
    )


@app.function(
    image=patched_image,
    gpu=M8_GPU,
    volumes={"/root/.cache/huggingface": hf_cache},
    secrets=[modal.Secret.from_dotenv()],   # API_KEY, same as serve()
    timeout=60 * 60,
    scaledown_window=60 * 2,
)
@modal.concurrent(max_inputs=100)
@modal.web_server(port=PORT, startup_timeout=60 * 10)
def serve_patched() -> None:
    """Serve the SAME model/flags as serve_stock(), but through your Triton RMSNorm.

    Subprocess, not in-process: web_server expects this function to start something and
    return, while serve_with_patched_kernel() blocks. A thread would not work either --
    run_server installs signal handlers, which only the main thread can do.
    """
    import os
    import subprocess
    import sys

    subprocess.Popen(
        [sys.executable, f"{PROJ_DIR}/kernel_swap.py"],
        # os.environ["API_KEY"] on purpose: fail loudly if the secret is missing rather
        # than boot a public, unauthenticated endpoint.
        env={**os.environ, "MODEL": MODEL, "PORT": str(PORT), "API_KEY": os.environ["API_KEY"]},
    )