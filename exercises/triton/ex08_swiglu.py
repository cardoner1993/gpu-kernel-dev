"""Exercise 8 fused SwiGLU gate.  out[i] = silu(a[i]) * b[i]

  silu(x) = x * sigmoid(x)          (a.k.a. SiLU / swish)
  out     = silu(a) * b

This is the activation in the gated MLP of Llama/Mistral: the up-projection is
split into two halves `a` and `b`, and the block computes `silu(a) * b` in one
fused pass. A fused-elementwise kernel over two inputs, like ex02 but with a
non-trivial activation.

Reference (torch): `torch.nn.functional.silu(a) * b`.

Hints:
  - `tl.sigmoid(x)` exists; silu is just `x * tl.sigmoid(x)`.
  - 1D grid over all elements, ragged last block guarded by a mask (see ex02).

TODO: implement the kernel and delete the NotImplementedError.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _swiglu_kernel(a_ptr, b_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE) 
    mask = offsets < n_elements
    a = tl.load(a_ptr + offsets, mask=mask)
    b = tl.load(b_ptr + offsets, mask=mask)
    out = (a * tl.sigmoid(a)) * b
    tl.store(out_ptr + offsets, out, mask=mask)


def swiglu(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    assert a.shape == b.shape
    out = torch.empty_like(a)
    n_elements = a.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    _swiglu_kernel[grid](a, b, out, n_elements, BLOCK_SIZE)
    return out
