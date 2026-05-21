"""Reference LTI SSM.

Constant A, B, C, delta across the sequence. Used only as a correctness
oracle: the recurrent and convolutional forwards must agree on random
inputs, which validates the discretization. The training model is
SelectiveSSM, not this.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch import Tensor

from mamba.discretize import zoh


class SSM(nn.Module):
    """LTI SSM with fixed A, B, C, delta.

    Per-channel diagonal A of shape (D, N), shared B and C of shape (N,),
    per-channel scalar delta. The recurrent and convolutional forwards
    agree to ~1e-5 on the same input.
    """

    def __init__(self, d_model: int, d_state: int):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state

        # A is parameterized as -exp(A_log) so it stays negative.
        # Random init around log(0.5), so A ≈ -0.5 (well inside the stable region).
        self.A_log = nn.Parameter(math.log(0.5) + 0.1 * torch.randn(d_model, d_state))
        self.B = nn.Parameter(torch.randn(d_state) * 0.1)
        self.C = nn.Parameter(torch.randn(d_state) * 0.1)
        # Δ per-channel, positive. Use softplus parameterization for safety.
        self.log_delta = nn.Parameter(torch.full((d_model,), math.log(0.1)))

    def _discretize(self) -> tuple[Tensor, Tensor]:
        """Compute (A_bar, B_bar), both of shape (D, N)."""
        A = -torch.exp(self.A_log)                       # (D, N)
        delta = torch.exp(self.log_delta).unsqueeze(-1)  # (D, 1)
        # B broadcasts across D.
        B = self.B.unsqueeze(0).expand(self.d_model, -1)  # (D, N)
        return zoh(A, B, delta)

    def forward_recurrent(self, x: Tensor) -> Tensor:
        """x: (B, L, D) -> y: (B, L, D). Loop over the L axis."""
        B_, L, D = x.shape
        A_bar, B_bar = self._discretize()                # (D, N), (D, N)
        h = x.new_zeros(B_, D, self.d_state)
        ys = []
        for t in range(L):
            # x[:, t]: (B, D); broadcast to (B, D, 1) against (D, N).
            h = A_bar * h + B_bar * x[:, t, :, None]
            # y_t = sum_n C_n * h_n
            ys.append((self.C * h).sum(dim=-1))           # (B, D)
        return torch.stack(ys, dim=1)                     # (B, L, D)

    def forward_convolutional(self, x: Tensor) -> Tensor:
        """x: (B, L, D) -> y: (B, L, D). Build kernel, apply via FFT."""
        B_, L, D = x.shape
        A_bar, B_bar = self._discretize()                # (D, N)

        # Kernel K[d, t] = sum_n C_n * A_bar[d, n]^t * B_bar[d, n], for t = 0..L-1.
        t = torch.arange(L, device=x.device)
        # (D, N, L): A_bar[..., None] ** t
        powers = A_bar.unsqueeze(-1) ** t                # (D, N, L)
        K = (self.C[None, :, None] * powers * B_bar.unsqueeze(-1)).sum(dim=1)  # (D, L)

        # Causal conv via FFT. y[b, t, d] = sum_{s=0..t} K[d, t-s] * x[b, s, d].
        n = 2 * L
        Xf = torch.fft.rfft(x, n=n, dim=1)               # (B, n//2+1, D)
        Kf = torch.fft.rfft(K, n=n, dim=-1)              # (D, n//2+1)
        Yf = Xf * Kf.transpose(0, 1).unsqueeze(0)        # (B, n//2+1, D)
        y = torch.fft.irfft(Yf, n=n, dim=1)[:, :L]
        return y

    def forward(self, x: Tensor) -> Tensor:
        return self.forward_recurrent(x)
