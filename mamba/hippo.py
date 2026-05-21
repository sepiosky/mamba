"""Diagonal HiPPO-LegS initialization for A."""

from __future__ import annotations

import torch
from torch import Tensor


def hippo_diag(n: int, dtype: torch.dtype = torch.float32) -> Tensor:
    """Diagonal HiPPO-LegS init for the state matrix A.

    Returns a (n,) tensor of negative real numbers. The n-th eigenvalue
    is -(n + 1/2), matching the S4D / Mamba convention.

    Args:
        n: state dimension.
        dtype: torch dtype, default float32.

    Returns:
        Tensor of shape (n,) with all entries < 0.
    """
    return -(torch.arange(n, dtype=dtype) + 0.5)


def hippo_init_AB(n: int) -> tuple[Tensor, Tensor]:
    """Returns (A, B) for the diagonal HiPPO-LegS init.

    A has shape (n,) — the diagonal of the state matrix, all negative.
    B has shape (n,) — input projection, initialized to ones.

    Used by SelectiveSSM.__init__ to set A_log and to provide a sensible
    B init before the input-dependent projection takes over at forward time.
    """
    A = hippo_diag(n)
    B = torch.ones(n)
    return A, B
