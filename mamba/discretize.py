"""Zero-Order Hold discretization for diagonal SSMs.

For diagonal A:
    A_bar = exp(delta * A)
    B_bar = delta * phi(delta * A) * B,   phi(z) = (exp(z) - 1) / z

phi has a removable singularity at z=0 which would otherwise cause
catastrophic cancellation when delta is small (early in training).
"""

from __future__ import annotations

import torch
from torch import Tensor

# Below this threshold |z|, fall back to a Taylor expansion of phi.
PHI_TAYLOR_THRESHOLD = 1e-4


def phi(z: Tensor) -> Tensor:
    """Stable evaluation of (exp(z) - 1) / z.

    Uses torch.expm1 for the bulk regime and a Taylor expansion
    1 + z/2 + z^2/6 + z^3/24 for small |z| where the naive formula
    suffers catastrophic cancellation.

    Works element-wise on any shape; phi(0) = 1 exactly.
    """
    small = z.abs() < PHI_TAYLOR_THRESHOLD
    # Taylor branch — safe at z=0. Truncating at z^3 gives ~1e-17 error at |z|=1e-4.
    taylor = 1.0 + z * (0.5 + z * (1.0 / 6.0 + z * (1.0 / 24.0)))
    # Bulk branch — would NaN at z=0, so substitute a safe value before dividing.
    safe_z = torch.where(small, torch.ones_like(z), z)
    bulk = torch.expm1(safe_z) / safe_z
    return torch.where(small, taylor, bulk)


def zoh(A: Tensor, B: Tensor, delta: Tensor) -> tuple[Tensor, Tensor]:
    """Zero-Order Hold discretization for diagonal A.

    Args:
        A:     (..., N) — diagonal entries of the (continuous) state matrix.
                          Should be negative real numbers.
        B:     (..., N) — input projection.
        delta: broadcasting to the shape of A; positive.

    Returns:
        A_bar: (..., N) — discretized A, in (0, 1) for stable A.
        B_bar: (..., N) — discretized B.
    """
    dA = delta * A                       # (..., N)
    A_bar = torch.exp(dA)
    B_bar = delta * phi(dA) * B
    return A_bar, B_bar
