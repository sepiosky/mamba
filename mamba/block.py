"""MambaBlock: gated-linear-unit wrapping a depthwise causal conv + SelectiveSSM."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from mamba.selective_ssm import SelectiveSSM


class RMSNorm(nn.Module):
    """Root-Mean-Square LayerNorm. No bias, no centering."""

    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * x * rms


class MambaBlock(nn.Module):
    """The Mamba block (no residual). Shape-preserving: (B, L, D) -> (B, L, D).

    Wrap in MambaResidualBlock to get the pre-norm + residual structure
    used in the language model.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: int | None = None,
        lti: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_inner = expand * d_model
        self.d_conv = d_conv

        # x → (branch, gate), each width d_inner.
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)

        # Depthwise causal conv: groups=d_inner so each channel has its own
        # kernel. padding=d_conv-1 plus a right-trim at the end is the
        # standard way to get a causal conv from nn.Conv1d.
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
            bias=True,
        )

        self.ssm = SelectiveSSM(self.d_inner, d_state=d_state, dt_rank=dt_rank, lti=lti)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        """x: (B, L, D) -> y: (B, L, D)."""
        L = x.shape[1]

        xz = self.in_proj(x)                       # (B, L, 2 * d_inner)
        x_, z = xz.chunk(2, dim=-1)                # each (B, L, d_inner)

        # Conv1d expects (B, C, L); trim the right-padded tail to keep it causal.
        x_ = x_.transpose(1, 2)                    # (B, d_inner, L)
        x_ = self.conv1d(x_)[..., :L]              # (B, d_inner, L)
        x_ = x_.transpose(1, 2)                    # (B, L, d_inner)

        x_ = F.silu(x_)
        y = self.ssm(x_)                           # (B, L, d_inner)
        y = y * F.silu(z)                          # gated linear unit
        return self.out_proj(y)                    # (B, L, d_model)

    def allocate_state(self, batch_size: int, device=None, dtype=torch.float32):
        """Zero (conv_state, ssm_state) for inference.

        conv_state: (B, d_inner, d_conv - 1)
        ssm_state:  (B, d_inner, d_state)
        """
        conv_state = torch.zeros(
            batch_size, self.d_inner, self.d_conv - 1,
            device=device, dtype=dtype,
        )
        ssm_state = self.ssm.allocate_state(batch_size, device=device, dtype=dtype)
        return conv_state, ssm_state

    def step(self, x_t: Tensor, conv_state: Tensor, ssm_state: Tensor):
        """One-step decoding through the block.

        Args:
            x_t:        (B, d_model)
            conv_state: (B, d_inner, d_conv - 1) — previous (d_conv - 1) post-in_proj inputs.
            ssm_state:  (B, d_inner, d_state)

        Returns:
            y_t:          (B, d_model)
            conv_state':  (B, d_inner, d_conv - 1)
            ssm_state':   (B, d_inner, d_state)
        """
        xz = self.in_proj(x_t)                                    # (B, 2 * d_inner)
        x_, z = xz.chunk(2, dim=-1)                               # each (B, d_inner)

        # Causal depthwise conv unrolled to one step. weight: (d_inner, 1, d_conv).
        w = self.conv1d.weight.squeeze(1)                          # (d_inner, d_conv)
        bias = self.conv1d.bias                                    # (d_inner,)
        window = torch.cat([conv_state, x_.unsqueeze(-1)], dim=-1) # (B, d_inner, d_conv)
        x_conv = (w * window).sum(dim=-1) + bias                   # (B, d_inner)
        new_conv_state = window[..., 1:]                           # drop oldest

        x_conv = F.silu(x_conv)
        y_ssm, new_ssm_state = self.ssm.step(x_conv, ssm_state)    # (B, d_inner), (B, d_inner, N)
        y = y_ssm * F.silu(z)
        return self.out_proj(y), new_conv_state, new_ssm_state


class MambaResidualBlock(nn.Module):
    """Pre-norm + MambaBlock + residual. The unit you stack in a model."""

    def __init__(self, d_model: int, **block_kwargs):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.block = MambaBlock(d_model, **block_kwargs)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.block(self.norm(x))

    def allocate_state(self, batch_size: int, device=None, dtype=torch.float32):
        return self.block.allocate_state(batch_size, device=device, dtype=dtype)

    def step(self, x_t: Tensor, conv_state: Tensor, ssm_state: Tensor):
        y, conv_state, ssm_state = self.block.step(self.norm(x_t), conv_state, ssm_state)
        return x_t + y, conv_state, ssm_state
