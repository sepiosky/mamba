"""Decoder-only Transformer baseline.

Naive scaled-dot-product attention with a manual KV cache for the
inference benchmarks. No FlashAttention — keeps the comparison at the
same optimization level as the pure-PyTorch SSM step.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class CausalAttention(nn.Module):
    def __init__(self, d_model: int, n_head: int):
        super().__init__()
        assert d_model % n_head == 0
        self.d_model = d_model
        self.n_head = n_head
        self.d_head = d_model // n_head
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        B, L, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, L, self.n_head, self.d_head).transpose(1, 2)
        k = k.view(B, L, self.n_head, self.d_head).transpose(1, 2)
        v = v.view(B, L, self.n_head, self.d_head).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).reshape(B, L, D)
        return self.proj(out)

    def step(self, x_t: Tensor, k_cache: Tensor, v_cache: Tensor):
        """One-step decode that extends the KV cache by 1."""
        B, _ = x_t.shape
        q, k, v = self.qkv(x_t).chunk(3, dim=-1)
        q = q.view(B, 1, self.n_head, self.d_head).transpose(1, 2)
        k = k.view(B, 1, self.n_head, self.d_head).transpose(1, 2)
        v = v.view(B, 1, self.n_head, self.d_head).transpose(1, 2)

        k_cache = torch.cat([k_cache, k], dim=2)
        v_cache = torch.cat([v_cache, v], dim=2)
        out = F.scaled_dot_product_attention(q, k_cache, v_cache)
        out = out.transpose(1, 2).reshape(B, self.d_model)
        return self.proj(out), k_cache, v_cache


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int, mlp_ratio: int = 4):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = CausalAttention(d_model, n_head)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, mlp_ratio * d_model),
            nn.GELU(),
            nn.Linear(mlp_ratio * d_model, d_model),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))

    def step(self, x_t: Tensor, k_cache: Tensor, v_cache: Tensor):
        a, k_cache, v_cache = self.attn.step(self.norm1(x_t), k_cache, v_cache)
        x_t = x_t + a
        x_t = x_t + self.mlp(self.norm2(x_t))
        return x_t, k_cache, v_cache


class TransformerLM(nn.Module):
    """Tiny decoder-only Transformer. Same interface as MambaLM where it counts."""

    def __init__(self, vocab_size: int, d_model: int, n_layer: int, n_head: int,
                 tie_embeddings: bool = True):
        super().__init__()
        self.d_model = d_model
        self.n_layer = n_layer
        self.n_head = n_head
        self.d_head = d_model // n_head
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_head) for _ in range(n_layer)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        if tie_embeddings:
            self.lm_head.weight = self.embedding.weight

    def forward(self, input_ids: Tensor) -> Tensor:
        x = self.embedding(input_ids)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.norm(x))

    def allocate_inference_cache(self, batch_size: int, device=None, dtype=torch.float32):
        return [
            (torch.zeros(batch_size, self.n_head, 0, self.d_head, device=device, dtype=dtype),
             torch.zeros(batch_size, self.n_head, 0, self.d_head, device=device, dtype=dtype))
            for _ in range(self.n_layer)
        ]

    def step(self, token_ids: Tensor, states):
        x = self.embedding(token_ids)
        new_states = []
        for block, (k, v) in zip(self.blocks, states):
            x, k, v = block.step(x, k, v)
            new_states.append((k, v))
        return self.lm_head(self.norm(x)), new_states

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
