"""S6: the selective SSM (input-dependent B, C, delta; static A)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from mamba.discretize import zoh
from mamba.hippo import hippo_diag
from mamba.scan import selective_scan


class SelectiveSSM(nn.Module):
    """The S6 layer.

    Shapes throughout:
      x:     (B, L, D)
      B(x):  (B, L, N)
      C(x):  (B, L, N)
      Δ(x): (B, L, D)        # per-channel step size
      A:     (D, N)            # diagonal, static, HiPPO-init
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        dt_rank: int | None = None,
        dt_min: float = 1e-3,
        dt_max: float = 1e-1,
        lti: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.dt_rank = dt_rank if dt_rank is not None else math.ceil(d_model / 16)
        self.lti = lti

        # A = -exp(A_log) so eigenvalues stay negative throughout training.
        # HiPPO-LegS diagonal init, broadcast across the D channels.
        A_init = -hippo_diag(d_state)                              # (N,), positive
        A_log_init = torch.log(A_init).unsqueeze(0).expand(d_model, -1).contiguous()
        self.A_log = nn.Parameter(A_log_init)                      # (D, N)

        if lti:
            # Static B, C, Δ — the "no-selectivity" ablation. These are
            # parameters rather than projections of x.
            self.B_static = nn.Parameter(torch.randn(d_state) * 0.1)
            self.C_static = nn.Parameter(torch.randn(d_state) * 0.1)
            with torch.no_grad():
                dt0 = torch.empty(d_model).uniform_(dt_min, dt_max).clamp_(min=1e-4)
                inv_dt = dt0 + torch.log(-torch.expm1(-dt0))
                self.dt_bias = nn.Parameter(inv_dt)
        else:
            # Joint projection from x to (Δ_lr, B, C). No bias — the paper
            # notes the bias would be absorbed into downstream layers.
            self.x_proj = nn.Linear(d_model, self.dt_rank + 2 * d_state, bias=False)
            # Low-rank projection back up to per-channel Δ. Bias initialized
            # so softplus(bias) is log-uniform on [dt_min, dt_max].
            self.dt_proj = nn.Linear(self.dt_rank, d_model, bias=True)
            with torch.no_grad():
                log_dt_min, log_dt_max = math.log(dt_min), math.log(dt_max)
                dt = torch.exp(
                    torch.rand(d_model) * (log_dt_max - log_dt_min) + log_dt_min
                ).clamp(min=1e-4)
                inv_dt = dt + torch.log(-torch.expm1(-dt))
                self.dt_proj.bias.copy_(inv_dt)

        # Skip-connection term (the paper's `D` — not the model dimension).
        self.D = nn.Parameter(torch.ones(d_model))

    def forward(self, x: Tensor) -> Tensor:
        """x: (B, L, D) -> y: (B, L, D)."""
        Bsz, L, _ = x.shape
        # Static, negative A.
        A = -torch.exp(self.A_log)                                # (D, N)

        if self.lti:
            # B, C, Δ are constants — broadcast to (B, L, ...).
            B_in = self.B_static.expand(Bsz, L, -1)
            C_in = self.C_static.expand(Bsz, L, -1)
            dt = F.softplus(self.dt_bias).expand(Bsz, L, -1)       # (B, L, D)
        else:
            dBC = self.x_proj(x)                                   # (B, L, dt_rank + 2N)
            dt_lr, B_in, C_in = torch.split(
                dBC, [self.dt_rank, self.d_state, self.d_state], dim=-1
            )
            dt = F.softplus(self.dt_proj(dt_lr))                   # (B, L, D)

        # Per-token ZOH discretization. Broadcasting recipe:
        #   delta : (B, L, D, 1)
        #   A     : (1, 1, D, N)
        #   B     : (B, L, 1, N)  -> broadcasts across the D channels
        # → A_bar, B_bar : (B, L, D, N)
        delta = dt.unsqueeze(-1)
        A_per = A.unsqueeze(0).unsqueeze(0)
        B_per = B_in.unsqueeze(2)
        A_bar, B_bar = zoh(A_per, B_per, delta)

        y = selective_scan(x, A_bar, B_bar, C_in)                  # (B, L, D)
        return y + x * self.D

    def allocate_state(self, batch_size: int, device=None, dtype=torch.float32) -> Tensor:
        """Zero SSM state for inference. Shape: (B, D, N)."""
        return torch.zeros(
            batch_size, self.d_model, self.d_state,
            device=device, dtype=dtype,
        )

    def step(self, x_t: Tensor, h: Tensor) -> tuple[Tensor, Tensor]:
        """One-step recurrent update for autoregressive decoding.

        Args:
            x_t: (B, D) — input at the current timestep.
            h:   (B, D, N) — SSM state carried from the previous step.

        Returns:
            y_t: (B, D) — output at this timestep.
            h_new: (B, D, N) — updated state.
        """
        Bsz = x_t.shape[0]
        A = -torch.exp(self.A_log)                                # (D, N)

        if self.lti:
            B_in = self.B_static.expand(Bsz, -1)
            C_in = self.C_static.expand(Bsz, -1)
            dt = F.softplus(self.dt_bias).expand(Bsz, -1)         # (B, D)
        else:
            dBC = self.x_proj(x_t)                                # (B, dt_rank + 2N)
            dt_lr, B_in, C_in = torch.split(
                dBC, [self.dt_rank, self.d_state, self.d_state], dim=-1
            )
            dt = F.softplus(self.dt_proj(dt_lr))                  # (B, D)

        # Discretize for this single timestep.
        delta = dt.unsqueeze(-1)                                  # (B, D, 1)
        A_per = A.unsqueeze(0)                                    # (1, D, N)
        B_per = B_in.unsqueeze(1)                                 # (B, 1, N)
        A_bar, B_bar = zoh(A_per, B_per, delta)                   # both (B, D, N)

        h_new = A_bar * h + B_bar * x_t.unsqueeze(-1)             # (B, D, N)
        y_t = (C_in.unsqueeze(1) * h_new).sum(dim=-1)             # (B, D)
        return y_t + x_t * self.D, h_new
