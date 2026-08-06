"""Exercise 6 matrix transpose.  out[N, M] = in[M, N].T   (out[j, i] = in[i, j])

Second 2D-grid kernel (after matmul). No reduction, no tl.dot pure addressing.
The whole exercise is: read a tile from one layout, write it to the transposed layout.
This is the memory-movement pattern behind attention's K^T and many fused ops.

Reference: torch: `x.t()`  (equivalently `x.transpose(0, 1)`).

Structure:
  - 2D grid: program (pid_m, pid_n) owns the input tile
      rows [pid_m*BLOCK_M : +BLOCK_M], cols [pid_n*BLOCK_N : +BLOCK_N].
  - offs_m (length BLOCK_M) indexes input ROWS / output COLS.
  - offs_n (length BLOCK_N) indexes input COLS / output ROWS.
  - Load the [BLOCK_M, BLOCK_N] input tile with a 2D mask (guard both M and N edges).
  - Store it to `out` at the SWAPPED position: element in[i, j] goes to out[j, i].
    Build the output pointers from offs_n (rows of out) and offs_m (cols of out).

Hints:
  - Input pointers:  in_ptr  + offs_m[:, None]*stride_im + offs_n[None, :]*stride_in
  - The value you loaded is [BLOCK_M, BLOCK_N]. To store it transposed either index the
    output with the axes swapped, or transpose the tile in-register (`tile.T` / `tl.trans`).
    Make sure the store mask matches whichever layout you write.
  - out has shape (N, M): stride_om moves down output rows (one per input col).

"""
import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_kernel(in_ptr, out_ptr, M, N,
                      stride_im, stride_in, stride_om, stride_on,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)   # input rows / output cols
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)   # input cols / output rows
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)   # 2D [BM, BN] outer product

    a_ptrs = in_ptr + offs_m[:, None]*stride_im + offs_n[None, :]*stride_in
    tile = tl.load(a_ptrs, mask=mask, other=0.0)          # [BM, BN]

    # No tl.trans: send each element [m, n] straight to out[n, m] by swapping which
    # output stride each axis multiplies. tile, b_ptrs and mask stay [BM, BN].
    b_ptrs = out_ptr + offs_m[:, None]*stride_on + offs_n[None, :]*stride_om
    tl.store(b_ptrs, tile, mask=mask)


def transpose(x: torch.Tensor) -> torch.Tensor:
    M, N = x.shape
    out = torch.empty((N, M), dtype=x.dtype)
    BLOCK_M, BLOCK_N = 32, 32
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    _transpose_kernel[grid](
        x, out, M, N,
        x.stride(0), x.stride(1), out.stride(0), out.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
    )
    return out
