"""Triton fused-scan kernel: agrees with the pure-PyTorch parallel scan."""

import pytest
import torch

cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Triton kernel needs CUDA"
)

try:
    from mamba.scan_triton import triton_available, triton_selective_scan
    HAS = triton_available()
except ImportError:
    HAS = False

from mamba.scan import parallel_scan_pytorch


needs_triton = pytest.mark.skipif(not HAS, reason="triton not importable")


@cuda
@needs_triton
@pytest.mark.parametrize("B,L,D,N", [(2, 64, 8, 16), (1, 256, 16, 16), (2, 128, 32, 16)])
def test_triton_matches_pytorch_fwd(B, L, D, N):
    torch.manual_seed(0)
    device = "cuda"
    x = torch.randn(B, L, D, device=device, dtype=torch.float32)
    A = torch.rand(B, L, D, N, device=device, dtype=torch.float32) * 0.9 + 0.05
    Bb = torch.randn(B, L, D, N, device=device, dtype=torch.float32) * 0.1
    C = torch.randn(B, L, N, device=device, dtype=torch.float32) * 0.1

    y_py = parallel_scan_pytorch(x, A, Bb, C)
    y_tr = triton_selective_scan(x, A, Bb, C)

    assert torch.allclose(y_py, y_tr, atol=1e-4, rtol=1e-4), (
        f"max abs diff = {(y_py - y_tr).abs().max().item():.3e}"
    )


@cuda
@needs_triton
def test_triton_backward_matches_pytorch():
    torch.manual_seed(0)
    device = "cuda"
    B, L, D, N = 1, 32, 8, 16

    # Generate once, then build two parameter sets that share data.
    x_data = torch.randn(B, L, D, device=device, dtype=torch.float32)
    A_data = torch.rand(B, L, D, N, device=device) * 0.9 + 0.05
    B_data = torch.randn(B, L, D, N, device=device) * 0.1
    C_data = torch.randn(B, L, N, device=device) * 0.1

    def _pack(t):
        return t.detach().clone().requires_grad_()

    x1, A1, B1, C1 = (_pack(x_data), _pack(A_data), _pack(B_data), _pack(C_data))
    y1 = parallel_scan_pytorch(x1, A1, B1, C1)
    g1 = torch.autograd.grad(y1.sum(), [x1, A1, B1, C1])

    x2, A2, B2, C2 = (_pack(x_data), _pack(A_data), _pack(B_data), _pack(C_data))
    y2 = triton_selective_scan(x2, A2, B2, C2)
    g2 = torch.autograd.grad(y2.sum(), [x2, A2, B2, C2])

    for ga, gb, name in zip(g1, g2, ["x", "A", "B", "C"]):
        assert torch.allclose(ga, gb, atol=1e-4), (
            f"grad {name} max diff = {(ga - gb).abs().max().item():.3e}"
        )
