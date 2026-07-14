"""Correctness tests, interpret mode (CPU). Ground truth = torch reference.

TRITON_INTERPRET is set in the Dockerfile; forced here too so `pytest` works
standalone in any Linux env with triton installed.
"""
import os
os.environ.setdefault("TRITON_INTERPRET", "1")

import torch
import pytest

from kernels.vector_add import add
from kernels.softmax import softmax


@pytest.mark.parametrize("n", [1, 128, 1000, 4096])
def test_vector_add(n):
    torch.manual_seed(0)
    x = torch.randn(n)
    y = torch.randn(n)
    torch.testing.assert_close(add(x, y), x + y)


@pytest.mark.parametrize("shape", [(1, 1), (4, 128), (32, 1000)])
def test_softmax(shape):
    torch.manual_seed(0)
    x = torch.randn(*shape)
    torch.testing.assert_close(softmax(x), torch.softmax(x, dim=1))
