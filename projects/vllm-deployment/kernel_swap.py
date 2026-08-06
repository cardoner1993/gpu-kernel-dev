"""M8 run a Triton RMSNorm kernel inside vLLM's Qwen2.5 and validate it.

Where the deployment project and the Triton exercises meet: the served model's
RMSNorm is replaced with the kernel from `exercises/triton/ex07_rmsnorm.py`, its
output is checked against stock vLLM, and its cost is measured against vLLM's own
fused CUDA norm.

Why RMSNorm: Qwen2.5 (like Llama/Mistral) normalises with RMSNorm, not LayerNorm,
and runs it TWICE per decoder layer (input_layernorm + post_attention_layernorm)
plus a final norm, so a slow RMSNorm is felt on every token.

Three constraints the swap has to satisfy:

  1. PRECISION. The model runs in float16 on a T4 (see modal_deploy.py --dtype half).
     Accumulating x*x in fp16 loses precision and fails allclose against vLLM, which
     computes the variance in float32 then casts back; the kernel path accumulates in
     fp32 to match.

  2. FUSED RESIDUAL ADD. vLLM's real forward is `fused_add_rms_norm(x, residual)`:
     it adds the residual stream AND normalises in one kernel, mutating residual in
     place and returning (normed, new_residual). A norm-only kernel would break every
     layer after the first, so the wrapper handles BOTH conventions:
     forward(x) -> y, and forward(x, residual) -> (y, residual).

  3. The Triton kernel is launch-per-call with no fusion, so it is expected to be
     slower than vLLM's fused, autotuned CUDA norm; the point is to quantify the gap
     from a profile (M9), not to beat it.

Where the patch has to happen: modal_deploy.py boots the server with a `vllm serve`
SUBPROCESS, which cannot be monkeypatched from here. Serving with the swapped kernel
needs an in-process entrypoint that imports vllm, patches Qwen2RMSNorm BEFORE the
engine builds the model, then launches the OpenAI API server
(vllm.entrypoints.openai.api_server) — that is serve_with_patched_kernel below; the
Modal function that runs it lives in modal_deploy.py.

Import note: this file lives under projects/vllm-deployment but the kernel lives in
exercises/triton. The repo root is on PYTHONPATH and the import is absolute
(`from exercises.triton.ex07_rmsnorm import rmsnorm`); relative-dot imports are not used.

Run the correctness A/B on the GPU (Triton needs CUDA; it will not run on the Mac):
    uv run modal run kernel_swap.py
or copy this file into the container and run compare_kernels() there.
"""
from __future__ import annotations

import asyncio
from typing import Optional
import torch
import torch.nn as nn
import vllm

# `import vllm` alone does not bind the layers subpackages, so import the class directly.
from vllm.model_executor.layers.layernorm import RMSNorm as VllmRMSNorm

# run_server owns engine + app state + ulimit + serve_http, so none of that is
# hand-rolled below; make_arg_parser needs a FlexibleArgumentParser passed in.
from vllm.entrypoints.openai.api_server import run_server
from vllm.entrypoints.openai.cli_args import make_arg_parser
from vllm.utils import FlexibleArgumentParser


from exercises.triton.ex07_rmsnorm import rmsnorm as triton_rmsnorm


def torch_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Reference RMSNorm in plain torch, computed in fp32 like vLLM does.

    Ground truth for the correctness A/B. eps defaults to 1e-6 (Qwen2's value, not
    ex07's 1e-5). Staying in torch isolates "is the MATH right" from "is the KERNEL
    right": a Triton kernel that disagrees with vLLM but agrees with this points at a
    dtype/accumulation bug, not algebra.
    """
    variance = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
    out = x * torch.rsqrt(variance + eps)
    return (out * weight).to(x.dtype)


def _rmsnorm_forward(self, x: torch.Tensor, residual: torch.Tensor | None = None):
    """RMSNorm forward shared by TritonRMSNorm AND the runtime monkeypatch.

    One implementation on purpose: what compare_kernels tests is byte-for-byte what the
    served model runs. Reads eps by vLLM's attribute name (`variance_epsilon`) because
    this same function is bound onto vllm's RMSNorm class, which has no `.eps`.
    """
    eps = getattr(self, "variance_epsilon", None) or getattr(self, "eps", 1e-6)

    original_shape = x.shape
    if x.dim() == 3:
        hidden = original_shape[-1]
        x = x.view(-1, hidden)
        if residual is not None:
            residual = residual.view(-1, hidden)

    if residual is not None:
        x = x + residual  # the sum is both what we normalise AND the new residual

    out = triton_rmsnorm(x, self.weight, eps)

    if len(original_shape) == 3:
        out = out.view(original_shape)
        x = x.view(original_shape)

    if residual is not None:
        return out, x
    return out


class TritonRMSNorm(nn.Module):
    """Drop-in replacement for vllm...layernorm.RMSNorm, backed by ex07's kernel.

    Matches vLLM's RMSNorm.forward signature via the shared `_rmsnorm_forward`:
        forward(x)            -> normed x
        forward(x, residual)  -> (normed(x + residual), x + residual)   # residual updated

    Inputs arrive as [num_tokens, hidden] or [batch, seq, hidden] and are reshaped to
    2D around the kernel call. When residual is present, x + residual is normalised and
    also returned as the new residual.
    """

    def __init__(self, weight: torch.Tensor, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = weight
        self.eps = eps

    forward = _rmsnorm_forward


def compare_kernels(hidden: int = 896, num_tokens: int = 128,
                    dtype: torch.dtype = torch.float16, eps: float = 1e-6) -> None:
    """Correctness A/B: Triton kernel vs torch reference vs vLLM's RMSNorm. (GPU only.)

    hidden=896 is Qwen2.5-0.5B's hidden size. On cuda, builds random x
    [num_tokens, hidden] and weight [hidden] in `dtype`, then asserts torch.allclose
    (loose fp16 tol) between TritonRMSNorm, torch_rmsnorm, and vLLM's own RMSNorm,
    printing max abs diff. Also checks the residual path: forward(x, residual) against
    (x + residual) normalised.
    """
    device = "cuda"
    x = torch.randn(num_tokens, hidden, device=device, dtype=dtype)
    weight = torch.randn(hidden, device=device, dtype=dtype)
    residual = torch.randn(num_tokens, hidden, device=device, dtype=dtype)
    a = TritonRMSNorm(weight=weight,eps=eps)(x)
    b = torch_rmsnorm(x, weight=weight, eps=eps)
    c_mod = VllmRMSNorm(hidden_size=hidden, eps=eps).to(device, dtype)
    c_mod.weight.data.copy_(weight)
    c = c_mod(x)
    print((a-b).abs().max(), (a-c).abs().max())
    assert torch.allclose(a, b, atol=1e-2, rtol=1e-2)
    assert torch.allclose(a, c, atol=1e-2, rtol=1e-2)
    y, new_res = TritonRMSNorm(weight, eps)(x, residual)

    expected_res  = x + residual
    expected_norm = torch_rmsnorm(expected_res, weight, eps)
    print("residual diff:", (y - expected_norm).abs().max())
    assert torch.allclose(new_res, expected_res, atol=1e-2, rtol=1e-2)
    assert torch.allclose(y, expected_norm, atol=1e-2, rtol=1e-2)


_PATCHED_CALLS = 0  # proof-of-patch counter; the assert that matters is a REAL forward call


def patch_qwen2_rmsnorm() -> None:
    """Monkeypatch Qwen2's RMSNorm so the served model uses the Triton kernel.

    Must be called BEFORE the vLLM engine constructs the model. In vllm 0.6.6 the Qwen2
    model builds `vllm.model_executor.layers.layernorm.RMSNorm`; patching that class's
    `forward` (least invasive) covers every norm the model instantiates while preserving
    the (x) and (x, residual) contract. Logs one line on the first patched call as proof
    the swap took effect.
    """
    # RMSNorm inherits forward from CustomOp (which dispatches to forward_cuda), so
    # defining forward ON RMSNorm shadows that dispatch. qwen2.py imports this same class
    # object, so patching here covers every norm the model builds.
    def counting_forward(self, x, residual=None):
        global _PATCHED_CALLS
        _PATCHED_CALLS += 1
        if _PATCHED_CALLS == 1:
            print("[kernel_swap] first patched RMSNorm call -> Triton kernel is live")
        return _rmsnorm_forward(self, x, residual)

    VllmRMSNorm.forward = counting_forward
    print("[kernel_swap] patched vllm...layernorm.RMSNorm.forward with the Triton kernel")


def serve_with_patched_kernel(
    model: str,
    api_key: Optional[str] = None,
    host: str = "0.0.0.0",
    port: int = 8000,
    dtype: str = "half",
    max_model_len: int = 4096,
    gpu_memory_utilization: float = 0.90,
    max_num_seqs: int = 64,
    enable_prefix_caching: bool = True,
) -> None:
    """In-process server entrypoint: patch, THEN boot the OpenAI API server.

    modal_deploy.py's `vllm serve` subprocess can't be patched from outside, so this
    entrypoint runs inside the container instead: it calls patch_qwen2_rmsnorm() before
    any engine/model construction, then launches vllm.entrypoints.openai.api_server via
    run_server with the same flags modal_deploy.py uses (model, --dtype half,
    --max-model-len 4096, --api-key, prefix caching). Token-for-token identity with
    stock vLLM on the same prompt+seed is the real correctness bar, stricter than allclose.
    """
    # Patch FIRST: run_server builds the engine (and therefore the model) below.
    patch_qwen2_rmsnorm()

    # Every value must be a str -- parse_args walks argv char-wise and chokes on int/float.
    # No prog name in argv either: parse_args does not skip element 0 like sys.argv.
    argv = [
        "--model", model,
        "--dtype", dtype,
        "--max-model-len", str(max_model_len),
        "--host", host,
        "--port", str(port),
        "--gpu-memory-utilization", str(gpu_memory_utilization),
        "--max-num-seqs", str(max_num_seqs),
        # NON-NEGOTIABLE for this milestone. By default vllm 0.6.6 runs the LLMEngine in a
        # SEPARATE process started with multiprocessing "spawn" (see
        # api_server.build_async_engine_client_from_engine_args). spawn re-imports every
        # module from scratch, so a monkeypatch applied here stays in the frontend process
        # and the engine child runs STOCK vLLM -- silently. This flag keeps the engine
        # in-process so the patch is actually in the model's address space.
        "--disable-frontend-multiprocessing",
    ]
    if api_key:
        argv.extend(["--api-key", api_key])
    if enable_prefix_caching:
        argv.append("--enable-prefix-caching")

    parser = make_arg_parser(FlexibleArgumentParser(description="vLLM server, patched RMSNorm"))
    args = parser.parse_args(argv)

    print(f"[kernel_swap] serving {model} on {host}:{port} with the patched kernel")
    try:
        # run_server is a coroutine: it builds the engine, wires app state, sets ulimits
        # and drives serve_http. Hand-rolling those is where the bugs live.
        asyncio.run(run_server(args))
    except KeyboardInterrupt:
        print("[kernel_swap] server shutting down")



# modal_deploy.py's `serve_patched` runs this entrypoint instead of the `vllm serve`
# subprocess, so stock vs patched can be benchmarked at the same shapes.
if __name__ == "__main__":
    import os
    serve_with_patched_kernel(
        model=os.environ.get("MODEL", "Qwen/Qwen2.5-0.5B-Instruct"),
        api_key=os.environ["API_KEY"],
        port=int(os.environ.get("PORT", 8000)),
    )