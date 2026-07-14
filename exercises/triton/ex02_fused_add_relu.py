"""Exercise 2 — fused add + ReLU.  out[i] = max(x[i] + y[i], 0)

Why fused: one kernel does add AND relu in a single pass over memory — half the
global-memory traffic of two separate kernels. This is the whole point of Triton.

Reference: torch: `torch.relu(x + y)`.

Hint: `tl.maximum(v, 0.0)` for the ReLU.

TODO: implement the kernel and delete the NotImplementedError.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _add_relu_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements  # guard the ragged last block
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    v = tl.maximum(x+y, 0)
    tl.store(out_ptr + offsets, v, mask=mask)
    pass


def add_relu(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    n = out.numel()
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _add_relu_kernel[grid](x, y, out, n, BLOCK_SIZE=1024)
    return out
