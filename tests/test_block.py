"""Test the full MambaBlock and the residual wrapper."""

import torch

from mamba.block import MambaBlock, MambaResidualBlock, RMSNorm


def test_rmsnorm_preserves_shape():
    norm = RMSNorm(64)
    x = torch.randn(2, 32, 64)
    assert norm(x).shape == x.shape


def test_block_shape():
    block = MambaBlock(d_model=64, d_state=16).eval()
    x = torch.randn(2, 32, 64)
    assert block(x).shape == x.shape


def test_residual_block_forward_backward():
    block = MambaResidualBlock(d_model=64, d_state=16)
    x = torch.randn(2, 32, 64, requires_grad=True)
    y = block(x)
    assert y.shape == x.shape
    y.sum().backward()
    assert x.grad is not None
