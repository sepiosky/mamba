"""Test that the parallel scan matches the sequential scan on random inputs."""

import pytest
import torch

from mamba.scan import parallel_scan_pytorch, sequential_scan


@pytest.mark.parametrize("B,L,D,N", [(2, 32, 4, 8), (1, 128, 8, 16)])
def test_parallel_matches_sequential(B, L, D, N):
    torch.manual_seed(0)
    x = torch.randn(B, L, D)
    A_bar = torch.rand(B, L, D, N) * 0.9 + 0.05   # in (0, 1)
    B_bar = torch.randn(B, L, D, N) * 0.1
    C     = torch.randn(B, L, N) * 0.1

    y_seq = sequential_scan(x, A_bar, B_bar, C)
    y_par = parallel_scan_pytorch(x, A_bar, B_bar, C)

    assert torch.allclose(y_seq, y_par, atol=1e-5)


@pytest.mark.parametrize("B,L,D,N", [(1, 16, 4, 8)])
def test_gradients_match(B, L, D, N):
    torch.manual_seed(0)
    x = torch.randn(B, L, D, requires_grad=True)
    A_bar = (torch.rand(B, L, D, N) * 0.9 + 0.05).requires_grad_()
    B_bar = (torch.randn(B, L, D, N) * 0.1).requires_grad_()
    C     = (torch.randn(B, L, N) * 0.1).requires_grad_()

    y_seq = sequential_scan(x, A_bar, B_bar, C)
    g_seq = torch.autograd.grad(y_seq.sum(), [x, A_bar, B_bar, C], retain_graph=False)

    y_par = parallel_scan_pytorch(x, A_bar, B_bar, C)
    g_par = torch.autograd.grad(y_par.sum(), [x, A_bar, B_bar, C], retain_graph=False)

    for gs, gp in zip(g_seq, g_par):
        assert torch.allclose(gs, gp, atol=1e-4)
