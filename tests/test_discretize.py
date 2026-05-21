"""Test ZOH discretization: correctness in safe regime, stability in small-delta regime."""

import torch

from mamba.discretize import phi, zoh


def test_phi_safe_regime_matches_naive():
    z = torch.tensor([0.5, 1.0, -2.0, 3.7])
    expected = (torch.exp(z) - 1) / z
    assert torch.allclose(phi(z), expected, atol=1e-6)


def test_phi_small_z_no_nan():
    z = torch.tensor([1e-10, 1e-8, 1e-6, 0.0, -1e-8])
    out = phi(z)
    assert torch.isfinite(out).all()
    # phi(0) = 1 exactly
    assert abs(out[3].item() - 1.0) < 1e-6


def test_zoh_shapes():
    A = torch.tensor([-1.0, -2.0, -3.0])               # (N,)
    B = torch.tensor([1.0, 1.0, 1.0])                  # (N,)
    delta = torch.tensor(0.1)                          # scalar
    A_bar, B_bar = zoh(A, B, delta)
    assert A_bar.shape == A.shape
    assert B_bar.shape == B.shape


def test_zoh_stability_at_negative_eigenvalues():
    A = torch.tensor([-0.5, -1.0, -10.0])
    B = torch.ones_like(A)
    delta = torch.tensor(1.0)
    A_bar, _ = zoh(A, B, delta)
    assert (A_bar.abs() < 1.0).all(), "ZOH should give |A_bar| < 1 for stable A"
