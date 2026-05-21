"""Sequence-classification head built on top of a Mamba block stack."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from mamba.block import MambaResidualBlock, RMSNorm


class MambaClassifier(nn.Module):
    """Sequence classifier built from MambaResidualBlocks.

    Args:
        input_dim: feature width of each input "token". For greyscale pixels
                   fed one at a time, input_dim = 1.
        d_model:   internal model width.
        n_layer:   number of residual blocks.
        n_classes: number of output classes.
        d_state, d_conv, expand, dt_rank: forwarded to MambaBlock.

    Input shape:  (B, L, input_dim)
    Output shape: (B, n_classes)  (logits)
    """

    def __init__(
        self,
        input_dim: int,
        d_model: int,
        n_layer: int,
        n_classes: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: int | None = None,
        lti: bool = False,
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.blocks = nn.ModuleList([
            MambaResidualBlock(
                d_model, d_state=d_state, d_conv=d_conv,
                expand=expand, dt_rank=dt_rank, lti=lti,
            )
            for _ in range(n_layer)
        ])
        self.final_norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x: Tensor) -> Tensor:
        """x: (B, L, input_dim) or (B, L) -> logits (B, n_classes)."""
        if x.dim() == 2:
            x = x.unsqueeze(-1)
        x = self.input_proj(x)
        for block in self.blocks:
            x = block(x)
        x = self.final_norm(x)
        # Pool at the final position: it has read the whole sequence.
        return self.head(x[:, -1, :])

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
