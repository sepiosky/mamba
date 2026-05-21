"""Mamba: Linear-time sequence modeling with selective state spaces.

Reimplementation of Gu & Dao (2023), arXiv:2312.00752.
"""

from mamba.block import MambaBlock
from mamba.model import MambaLM
from mamba.selective_ssm import SelectiveSSM

__all__ = ["MambaBlock", "MambaLM", "SelectiveSSM"]
__version__ = "0.1.0"
