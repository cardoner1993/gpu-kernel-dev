"""Grader for the Triton exercises. Reference = torch. Interpret mode (CPU).

Red until you implement each stub. Run one at a time with -k:
    pytest -q exercises/triton -k scale
"""
import os
os.environ.setdefault("TRITON_INTERPRET", "1")

import torch
import torch.nn.functional as F
import pytest

from exercises.triton.ex01_scale import scale
from exercises.triton.ex02_fused_add_relu import add_relu
from exercises.triton.ex03_row_reduce import row_sum
from exercises.triton.ex04_layernorm import layernorm
from exercises.triton.ex05_matmul import matmul
from exercises.triton.ex06_transpose import transpose
from exercises.triton.ex07_rmsnorm import rmsnorm
from exercises.triton.ex08_swiglu import swiglu


@pytest.mark.parametrize("n", [1, 100, 1024, 5000])
def test_scale(n):
    torch.manual_seed(0)
    x = torch.randn(n)
    torch.testing.assert_close(scale(x, 3.5), x * 3.5)


@pytest.mark.parametrize("n", [1, 128, 2048])
def test_add_relu(n):
    torch.manual_seed(0)
    x, y = torch.randn(n), torch.randn(n)
    torch.testing.assert_close(add_relu(x, y), torch.relu(x + y))


@pytest.mark.parametrize("shape", [(1, 1), (4, 100), (16, 1024)])
def test_row_sum(shape):
    torch.manual_seed(0)
    x = torch.randn(*shape)
    torch.testing.assert_close(row_sum(x), x.sum(dim=1))


@pytest.mark.parametrize("shape", [(2, 64), (8, 256)])
def test_layernorm(shape):
    torch.manual_seed(0)
    x = torch.randn(*shape)
    w = torch.randn(shape[1])
    b = torch.randn(shape[1])
    ref = F.layer_norm(x, (shape[1],), w, b, eps=1e-5)
    torch.testing.assert_close(layernorm(x, w, b, 1e-5), ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("m,k,n", [(32, 32, 32), (64, 48, 96), (17, 33, 41)])
def test_matmul(m, k, n):
    torch.manual_seed(0)
    a, b = torch.randn(m, k), torch.randn(k, n)
    torch.testing.assert_close(matmul(a, b), a @ b, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("shape", [(32, 32), (64, 48), (17, 33)])
def test_transpose(shape):
    torch.manual_seed(0)
    x = torch.randn(*shape)
    torch.testing.assert_close(transpose(x), x.t())


@pytest.mark.parametrize("shape", [(2, 64), (8, 256), (4, 100)])
def test_rmsnorm(shape):
    torch.manual_seed(0)
    x = torch.randn(*shape)
    w = torch.randn(shape[1])
    eps = 1e-5
    ref = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * w
    torch.testing.assert_close(rmsnorm(x, w, eps), ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("n", [1, 128, 2048, 5000])
def test_swiglu(n):
    torch.manual_seed(0)
    a, b = torch.randn(n), torch.randn(n)
    torch.testing.assert_close(swiglu(a, b), F.silu(a) * b, atol=1e-5, rtol=1e-5)
