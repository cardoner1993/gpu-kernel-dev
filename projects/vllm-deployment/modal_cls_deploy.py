"""M10 the same vLLM server, rebuilt the way Modal deployments are actually structured.

modal_deploy.py starts `vllm serve` as a SUBPROCESS and lets it own the model. That works,
but it costs you everything interesting:

  - the model is reloaded from scratch on every cold start,
  - you cannot touch the engine from Python (M8 needed a whole second entrypoint just to
    monkeypatch a kernel BEFORE the subprocess existed),
  - you cannot snapshot it, because the snapshot would not contain the model.

`@app.cls` + `@modal.enter()` fixes all three. The class instance IS the container: enter()
runs ONCE per container, before any request, and whatever you build there stays in memory
for every request that container serves. That is where a model belongs -- and, conveniently,
exactly where `patch_qwen2_rmsnorm()` belongs too. M8's ordering problem disappears: enter()
is by construction "before the engine builds the model".

The four cold-start levers, in the order M10 measures them:

    naive        pull weights at runtime, build engine per cold start  <- modal_deploy.py today
    baked        weights inside the image via .run_function(...)       <- kills phase 2
    snapshot     enable_memory_snapshot + @modal.enter(snap=True)      <- kills phase 1+3
    warm pool    min_containers=1                                      <- kills all of it, for money

min_containers=1 always works but is the only lever that bills while idle; the other three
are what make scale-to-zero cheap without it.

Deploy:
    cd projects/vllm-deployment
    uv run modal deploy modal_cls_deploy.py
    uv run modal app stop vllm-cls-deployment --yes
"""
from pathlib import Path

import modal

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
GPU = "T4"
PORT = 8000
PROJ_DIR = "/root/repo/projects/vllm-deployment"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.6.6.post1", "transformers==4.47.1", "huggingface_hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "PYTHONPATH": f"/root/repo:{PROJ_DIR}"})
    # The "baked" lever would add .run_function(download_model, ...) here, where
    # download_model() calls huggingface_hub.snapshot_download(MODEL): build time rises
    # once, every cold start after skips phase 2. With a Volume cache already in play the
    # win can be small, so measure with cold_start_bench.py before committing to it.
)

# .env() is a build step, so add_local_dir must come LAST (Modal rejects build steps after
# add_local_*). Guarded because Modal re-imports this module inside the container, where
# parents[2] does not exist.
if modal.is_local():
    image = image.add_local_dir(
        str(Path(__file__).resolve().parents[2]),
        remote_path="/root/repo",
        ignore=["**/.venv/**", "**/__pycache__/**", "**/.git/**", "**/*.pyc"],
    )

hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
app = modal.App("vllm-cls-deployment")


@app.cls(
    image=image,
    gpu=GPU,
    volumes={"/root/.cache/huggingface": hf_cache},
    secrets=[modal.Secret.from_dotenv()],
    timeout=60 * 60,
    scaledown_window=60 * 2,
    # The "snapshot" lever adds enable_memory_snapshot=True and splits enter() into
    # snap/restore; the "warm pool" lever sets the autoscaling policy
    # (min_containers / buffer_containers / max_containers).
)
@modal.concurrent(max_inputs=100)
class VLLMServer:
    """One container = one instance = one engine, alive across requests.

    The engine is built in enter() and vLLM's OpenAI app is served from asgi_app().

    Verified vllm 0.6.6 API (these moved between versions):
        from vllm.entrypoints.openai.api_server import build_app, init_app_state
        from vllm.entrypoints.openai.cli_args import make_arg_parser
        from vllm.engine.async_llm_engine import AsyncLLMEngine
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.utils import FlexibleArgumentParser

        build_app(args) -> FastAPI                    # args ONLY, not the engine
        init_app_state(engine_client, model_config, state, args) -> None
        AsyncLLMEngine.from_engine_args(engine_args, usage_context=...) -> AsyncLLMEngine
        await engine.get_model_config()               # coroutine

    Shape:
        parser = make_arg_parser(FlexibleArgumentParser(description="..."))
        args   = parser.parse_args([...])             # all values str, no prog name
        engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs.from_cli_args(args))
        app    = build_app(args)
        init_app_state(engine, await engine.get_model_config(), app.state, args)
        return app

    Note this replaces web_server+subprocess with a real ASGI app, so Modal routes straight
    into vLLM's FastAPI -- no port polling, no Popen, no orphan process on shutdown.
    """

    @modal.enter()
    def load(self) -> None:
        """Not yet implemented — build the AsyncLLMEngine once per container, before the
        first request, and stash it on self.

        This is also where the M8 kernel swap belongs: a `patched: bool = modal.parameter()`
        would let one class serve both variants, calling `kernel_swap.patch_qwen2_rmsnorm()`
        BEFORE building the engine — the same ordering modal_deploy.py's serve_patched needs
        a separate function, subprocess, and __main__ block to achieve.

        With enable_memory_snapshot on, this splits into @modal.enter(snap=True) for
        CPU-only work safe to checkpoint and @modal.enter(snap=False) for anything touching
        the GPU/CUDA context, since CUDA state does not survive checkpoint/restore.
        """
        raise NotImplementedError("TODO 22a: build the AsyncLLMEngine in enter()")

    @modal.asgi_app()
    def serve(self):
        """Not yet implemented — build_app(args) + init_app_state(...) and return vLLM's
        FastAPI app for Modal to serve.

        Returning the app is the asgi_app() contract, unlike web_server() which expects a
        listener to be started before returning.
        """
        raise NotImplementedError("TODO 22b: return the initialised vLLM FastAPI app")


# Results table (in the README): four rows (naive / baked / snapshot / warm pool) x
# (cold start seconds, warm TTFT p95, $/day at expected traffic), naming which knob buys
# the most per dollar.
