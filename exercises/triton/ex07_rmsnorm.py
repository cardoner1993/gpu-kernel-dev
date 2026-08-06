"""Exercise 7 row-wise RMSNorm forward.

  rms = sqrt(mean(x_row^2) + eps)
  out = x_row / rms * weight

Like LayerNorm (ex04) but with NO mean-subtraction and NO bias: you only
normalise by the root-mean-square of the row. This is the norm used by Llama,
Mistral, and most modern LLMs, precisely because it drops the mean term and is
cheaper. One program per row.

Reference (torch):
    rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    out = x * rms * weight

Hints:
  - One reduction over the row: sum of squares, then divide by n_cols.
  - `1.0 / tl.sqrt(ms + eps)`  (or reciprocal-sqrt) gives the scale.
  - Load x with `other=0.0` so masked lanes don't pollute the sum.
  - weight is shape (n_cols,): one scale per feature, shared across rows.

TODO: implement the kernel and delete the NotImplementedError.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_kernel(x_ptr, w_ptr, out_ptr, row_stride, n_cols, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(axis=0)
    col_offsets = tl.arange(0, BLOCK_SIZE) 
    mask = col_offsets < n_cols
    x_row = x_ptr + row * row_stride + col_offsets
    x = tl.load(x_row, mask=mask, other=0.0).to(tl.float32) 
    ms = tl.sum(x*x, axis=0) / n_cols
    inv = 1.0 / tl.sqrt(ms + eps)
    w = tl.load(w_ptr + col_offsets, mask=mask, other=1.0)
    out_row = out_ptr + row * row_stride + col_offsets
    tl.store(out_row, x * inv * w, mask=mask)


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    n_rows, n_cols = x.shape
    out = torch.empty_like(x)
    # Triton strongly prefers power-of-2 block sizes (better for tl.arange, register allocation, vectorized loads).
    block = triton.next_power_of_2(n_cols)
    _rmsnorm_kernel[(n_rows,)](
        x, weight, out, x.stride(0), n_cols, eps, BLOCK_SIZE=block
    )
    return out