"""Row-wise softmax — one program per row, fused load/max/exp/sum/store.

Numerically stable (subtract row max). The pattern behind fused attention softmax.

This is the address-computation step, and it's the first genuinely new idea: strides. 
in_ptr is the base pointer to the whole 2D tensor. 
row * in_row_stride jumps to the start of this row (stride = how many elements to skip to get to the next row.
Usually just n_cols, but passed explicitly so this works even on non-contiguous tensors). 
Adding col_offsets then gives a vector of addresses for every element in that row.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(out_ptr, in_ptr, in_row_stride, out_row_stride,
                    n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(axis=0)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    in_row = in_ptr + row * in_row_stride + col_offsets
    x = tl.load(in_row, mask=mask, other=-float("inf"))

    x = x - tl.max(x, axis=0)          # stability
    num = tl.exp(x)
    denom = tl.sum(num, axis=0)
    y = num / denom

    out_row = out_ptr + row * out_row_stride + col_offsets
    tl.store(out_row, y, mask=mask)


def softmax(x: torch.Tensor) -> torch.Tensor:
    n_rows, n_cols = x.shape
    out = torch.empty_like(x)
    block = triton.next_power_of_2(n_cols)
    _softmax_kernel[(n_rows,)](
        out, x, x.stride(0), out.stride(0), n_cols, BLOCK_SIZE=block
    ) # One program instance per row.
    return out
