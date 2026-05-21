"""Selective-scan implementations.

The recurrence
    h_t = A_bar_t * h_{t-1} + B_bar_t * x_t
    y_t = C_t * h_t
is associative under the operator
    (a1, b1) o (a2, b2) = (a2*a1, a2*b1 + b2),
so a prefix scan over the pairs (A_bar_t, B_bar_t * x_t) returns h.

The pure-PyTorch parallel scan is Hillis-Steele rather than Blelloch:
both compile to the same broadcast ops in PyTorch, but Hillis-Steele is
half the code. selective_scan() dispatches to the Triton kernel on CUDA
when available, otherwise falls back to parallel_scan_pytorch.
"""

from __future__ import annotations

import torch
from torch import Tensor


def sequential_scan(
    x: Tensor,        # (B, L, D)
    A_bar: Tensor,    # (B, L, D, N)
    B_bar: Tensor,    # (B, L, D, N)
    C: Tensor,        # (B, L, N)
) -> Tensor:
    """Reference implementation. Python for-loop over the sequence axis.

    Returns y: (B, L, D).
    """
    B_, L, D = x.shape
    N = A_bar.shape[-1]
    h = x.new_zeros(B_, D, N)
    ys = []
    for t in range(L):
        # x[:, t, :, None]: (B, D, 1) broadcasts against (B, D, N).
        h = A_bar[:, t] * h + B_bar[:, t] * x[:, t, :, None]
        # C[:, t, None, :]: (B, 1, N) broadcasts against h: (B, D, N).
        ys.append((C[:, t, None, :] * h).sum(dim=-1))     # (B, D)
    return torch.stack(ys, dim=1)                          # (B, L, D)


def parallel_scan_pytorch(
    x: Tensor,
    A_bar: Tensor,
    B_bar: Tensor,
    C: Tensor,
) -> Tensor:
    """Hillis-Steele inclusive scan over the sequence axis.

    At iteration k with distance d = 2^k we set, for every position t >= d:
        a[t], b[t] := combine(old[t-d], old[t])
                   = (a[t] * a[t-d],  a[t] * b[t-d] + b[t])
    and leave positions t < d unchanged. After ceil(log2(L)) iterations
    each b[t] equals the desired h_t.

    Same signature and semantics as sequential_scan.
    """
    B_, L, D = x.shape

    # Pair (a, b) = (A_bar, B_bar * x). Broadcast x to the state width N.
    a = A_bar                          # (B, L, D, N)
    b = B_bar * x.unsqueeze(-1)        # (B, L, D, N)

    d = 1
    while d < L:
        # Shifted-by-d copies, with identity (a=1, b=0) for positions t < d.
        a_shift = torch.cat([torch.ones_like(a[:, :d]), a[:, :-d]], dim=1)
        b_shift = torch.cat([torch.zeros_like(b[:, :d]), b[:, :-d]], dim=1)
        # IMPORTANT: update b using the OLD a, so compute both new tensors first.
        new_a = a * a_shift
        new_b = a * b_shift + b
        a, b = new_a, new_b
        d *= 2

    # b is now h. Project with C.
    y = (C.unsqueeze(2) * b).sum(dim=-1)    # (B, L, D)
    return y


def selective_scan(
    x: Tensor,
    A_bar: Tensor,
    B_bar: Tensor,
    C: Tensor,
) -> Tensor:
    """Dispatch to the best available implementation.

    Order of preference:
      1. Triton fused kernel — on CUDA with triton installed.
      2. Pure-PyTorch parallel scan — anywhere else.
      3. Sequential scan — always available (used as the test oracle).
    """
    if x.is_cuda:
        try:
            from mamba.scan_triton import triton_available, triton_selective_scan
            if triton_available():
                return triton_selective_scan(x, A_bar, B_bar, C)
        except ImportError:
            pass
    return parallel_scan_pytorch(x, A_bar, B_bar, C)
