"""Exercise 1 — scale a vector by a scalar.  out[i] = x[i] * alpha

Warm-up. Teaches the Triton skeleton every elementwise kernel shares:
  pid -> block offsets -> mask -> load -> compute -> store.

Reference: torch: `x * alpha`.

TODO:
  1. Compute `offsets` for this program's block (see vector_add.py for the pattern).
  2. Build `mask = offsets < n_elements`.
  3. Load x, multiply by `alpha`, store to out.
  4. Delete the NotImplementedError in `scale()`.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _scale_kernel(x_ptr, out_ptr, alpha, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements  # guard the ragged last block
    x = tl.load(x_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x * alpha, mask=mask)
    pass


def scale(x: torch.Tensor, alpha: float) -> torch.Tensor:
    out = torch.empty_like(x)
    n = out.numel()
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _scale_kernel[grid](x, out, alpha, n, BLOCK_SIZE=1024)
    return out
