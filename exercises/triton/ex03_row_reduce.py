"""Exercise 3 — row-wise sum.  out[r] = sum over columns of x[r, :]

First reduction. One program per row (grid = n_rows). Load the whole row into a
block, reduce with `tl.sum(..., axis=0)`, store one scalar per row.

Reference: torch: `x.sum(dim=1)`.

Key ideas:
  - grid is (n_rows,), so `row = tl.program_id(0)`.
  - BLOCK_SIZE must be >= n_cols and a power of two (see softmax.py — next_power_of_2).
  - Masked-load out-of-range cols with `other=0.0` so they don't affect the sum.

TODO: implement the kernel and delete the NotImplementedError.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _row_sum_kernel(x_ptr, out_ptr, row_stride, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(axis=0)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    x_row = x_ptr + row * row_stride + col_offsets
    x = tl.load(x_row, mask=mask, other=0.0)
    row_total = tl.sum(x, axis=0)

    # writes one element, addressed just by row — no col_offsets, no mask needed on the store side, since there's no ragged tail to worry about when you're writing a single value per program instance.
    out_row = out_ptr + row
    tl.store(out_row, row_total)
    pass


def row_sum(x: torch.Tensor) -> torch.Tensor:
    n_rows, n_cols = x.shape
    out = torch.empty(n_rows, dtype=x.dtype)
    block = triton.next_power_of_2(n_cols)
    _row_sum_kernel[(n_rows,)](x, out, x.stride(0), n_cols, BLOCK_SIZE=block)
    return out
