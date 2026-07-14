"""Exercise 5 — blocked matmul.  C[M,N] = A[M,K] @ B[K,N]

The capstone. This is the kernel every serious Triton contributor must understand —
it's the shape of the official matmul tutorial and the basis of attention/GEMM work.

Reference: torch: `A @ B`.

Structure:
  - 2D grid: program (pid_m, pid_n) computes one BLOCK_M x BLOCK_N tile of C.
  - Loop over K in steps of BLOCK_K, accumulating into a float32 `acc` register tile.
  - Inside the loop: load an A tile [BLOCK_M, BLOCK_K] and a B tile [BLOCK_K, BLOCK_N],
    `acc += tl.dot(a, b)`.
  - Mask the ragged edges on M, N, and K.
  - Store `acc` (cast to C's dtype) to the C tile.

Hints:
  - Use `tl.arange` for offs_m / offs_n / offs_k and 2D pointer arithmetic:
      a_ptrs = A + offs_m[:, None]*stride_am + offs_k[None, :]*stride_ak
  - Start acc as `tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)`.
  - Advance a_ptrs/b_ptrs by BLOCK_K each iteration.

NOTE: stride_am is the number of elements you have to skip in memory to move one row down in matrix.

This is harder than 1–4 combined. Look at triton's matmul tutorial if stuck —
understanding it IS the exercise.

The GPU way is to tile all three dimensions and let each program instance own one tile of the output, then walk across K accumulating.

# Do in parallel PSEUDOCODE.
for m in range(0, M, BLOCK_SIZE_M):
  # Do in parallel
  for n in range(0, N, BLOCK_SIZE_N):
    acc = zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=float32)
    for k in range(0, K, BLOCK_SIZE_K):
      a = A[m : m+BLOCK_SIZE_M, k : k+BLOCK_SIZE_K]
      b = B[k : k+BLOCK_SIZE_K, n : n+BLOCK_SIZE_N]
      acc += dot(a, b)
    C[m : m+BLOCK_SIZE_M, n : n+BLOCK_SIZE_N] = acc

TODO: implement the kernel and delete the NotImplementedError.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _matmul_kernel(a_ptr, b_ptr, c_ptr,
                   M, N, K,
                   stride_am, stride_ak,
                   stride_bk, stride_bn,
                   stride_cm, stride_cn,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, 
                   BLOCK_K: tl.constexpr,):
    # From: https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)

    offs_am = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_bn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k in range(0, tl.cdiv(K, BLOCK_K)):
      a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BLOCK_K, other=0.0)
      b = tl.load(b_ptrs, mask=offs_k[:, None] < K - k * BLOCK_K, other=0.0)
      # Accumulate along K dimension.
      accumulator = tl.dot(a, b, accumulator)
      # Advance the ptrs to the next K block.
      a_ptrs += BLOCK_K * stride_ak
      b_ptrs += BLOCK_K * stride_bk

    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator, mask=c_mask)

    pass


def matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    M, K = a.shape
    K2, N = b.shape
    assert K == K2
    c = torch.empty((M, N), dtype=a.dtype)
    BLOCK_M, BLOCK_N, BLOCK_K = 32, 32, 32
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    _matmul_kernel[grid](
        a, b, c, M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
    )
    return c
