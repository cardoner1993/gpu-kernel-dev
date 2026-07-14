"""Exercise 4 — row-wise LayerNorm forward.

  mean = mean(x_row); var = mean((x_row-mean)^2)
  out  = (x_row - mean) / sqrt(var + eps) * weight + bias

Combines reduction (ex03) + elementwise (ex02) into a real transformer building
block. One program per row.

Reference: torch: `torch.nn.functional.layer_norm(x, (n_cols,), weight, bias, eps)`.

Hints:
  - Two reductions over the row: one for mean, one for variance.
  - `tl.sqrt`, or `1.0 / tl.sqrt(var + eps)` for rstd.
  - Load x with `other=0.0`; mean must divide by n_cols (not BLOCK_SIZE).

TODO: implement the kernel and delete the NotImplementedError.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _layernorm_kernel(x_ptr, w_ptr, b_ptr, out_ptr, row_stride, n_cols, eps,
                      BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(axis=0)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    # load row of x
    x_row = x_ptr + row * row_stride + col_offsets
    x = tl.load(x_row, mask=mask, other=0.0)

    # mean. They're 1D vectors of length n_cols (one value per column/feature)
    mean = tl.sum(x, axis=0) / n_cols

    diff = tl.where(mask, x - mean, 0.0) # tl.where(condition, x, y)
    var = tl.sum(diff * diff, axis=0) / n_cols

    # normalization
    inv_std = 1.0 / tl.sqrt(var + eps)
    x_norm = (x - mean) * inv_std

    # w and bias inizialization.
    # NOTE: w and bias have no row dimension at all. In PyTorch, 
    # weight and bias for LayerNorm are shape (n_cols,) one scale/shift per feature, shared across every row. 
    w = tl.load(w_ptr + col_offsets, mask=mask, other=1.0)
    b = tl.load(b_ptr + col_offsets, mask=mask, other=0.0)

    y = x_norm * w + b
    out_row = out_ptr + row * row_stride + col_offsets
    tl.store(out_row, y, mask=mask)



def layernorm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor,
              eps: float = 1e-5) -> torch.Tensor:
    n_rows, n_cols = x.shape
    out = torch.empty_like(x)
    # Triton strongly prefers power-of-2 block sizes (better for tl.arange, register allocation, vectorized loads).
    block = triton.next_power_of_2(n_cols)
    _layernorm_kernel[(n_rows,)](
        x, weight, bias, out, x.stride(0), n_cols, eps, BLOCK_SIZE=block
    )
    return out
