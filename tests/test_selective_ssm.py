"""Test SelectiveSSM forward pass: shapes, gradient flow, content-dependence."""

import torch

from mamba.selective_ssm import SelectiveSSM


def test_forward_shape():
    layer = SelectiveSSM(d_model=32, d_state=16).eval()
    x = torch.randn(2, 64, 32)
    y = layer(x)
    assert y.shape == x.shape


def test_gradient_flow():
    layer = SelectiveSSM(d_model=32, d_state=16)
    x = torch.randn(2, 64, 32, requires_grad=True)
    y = layer(x)
    loss = y.sum()
    loss.backward()
    assert x.grad is not None
    for name, p in layer.named_parameters():
        assert p.grad is not None, f"no grad for {name}"


def test_selectivity_different_inputs_produce_different_outputs():
    """Sanity check: the layer should be content-dependent."""
    torch.manual_seed(0)
    layer = SelectiveSSM(d_model=32, d_state=16).eval()
    x1 = torch.randn(1, 64, 32)
    x2 = torch.randn(1, 64, 32)
    with torch.no_grad():
        y1 = layer(x1)
        y2 = layer(x2)
    assert not torch.allclose(y1, y2)
