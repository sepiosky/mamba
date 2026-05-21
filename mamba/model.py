"""MambaLM: embedding + stack of MambaResidualBlocks + LM head."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from mamba.block import MambaResidualBlock, RMSNorm


class MambaLM(nn.Module):
    """Transformer-style language model wrapper around a Mamba stack.

    Standard pieces: token embedding, N stacked MambaResidualBlocks,
    final RMSNorm, LM head (optionally tied to the embedding).
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_layer: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: int | None = None,
        tie_embeddings: bool = True,
        lti: bool = False,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model

        self.embedding = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([
            MambaResidualBlock(
                d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                dt_rank=dt_rank,
                lti=lti,
            )
            for _ in range(n_layer)
        ])
        self.final_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        if tie_embeddings:
            self.lm_head.weight = self.embedding.weight

    def forward(self, input_ids: Tensor) -> Tensor:
        """input_ids: (B, L) long -> logits: (B, L, V)."""
        x = self.embedding(input_ids)
        for block in self.blocks:
            x = block(x)
        x = self.final_norm(x)
        return self.lm_head(x)

    def allocate_inference_cache(self, batch_size: int, device=None, dtype=torch.float32):
        """Per-layer (conv_state, ssm_state) caches, zero-initialized."""
        return [
            block.allocate_state(batch_size, device=device, dtype=dtype)
            for block in self.blocks
        ]

    def step(self, token_ids: Tensor, states: list) -> tuple[Tensor, list]:
        """One-step decode through all layers.

        Args:
            token_ids: (B,) long.
            states:    list of (conv_state, ssm_state) tuples, one per layer.

        Returns:
            logits: (B, V)
            new_states: list of updated (conv_state, ssm_state).
        """
        x = self.embedding(token_ids)                                # (B, D)
        new_states = []
        for block, (conv_s, ssm_s) in zip(self.blocks, states):
            x, conv_s, ssm_s = block.step(x, conv_s, ssm_s)
            new_states.append((conv_s, ssm_s))
        x = self.final_norm(x)
        logits = self.lm_head(x)                                     # (B, V)
        return logits, new_states

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: Tensor,             # (B, L0)
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> Tensor:
        """Stateful autoregressive generation: O(L0 + max_new) total.

        Prefill walks the prompt one token at a time to populate the
        per-layer caches; decoding then steps once per new token.
        """
        self.eval()
        B, L0 = prompt_ids.shape
        device = prompt_ids.device
        states = self.allocate_inference_cache(
            B, device=device, dtype=next(self.parameters()).dtype
        )

        ids = prompt_ids.clone()
        # Prefill: process the prompt token by token. We discard all logits
        # except the last, which seeds the first sampled token.
        last_logits = None
        for t in range(L0):
            last_logits, states = self.step(ids[:, t], states)       # (B, V)

        for _ in range(max_new_tokens):
            logits = last_logits
            if temperature != 1.0:
                logits = logits / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, k=top_k, dim=-1)
                logits = torch.where(
                    logits < v[:, -1:], torch.full_like(logits, float("-inf")), logits
                )
            probs = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1).squeeze(-1)   # (B,)
            ids = torch.cat([ids, next_tok.unsqueeze(-1)], dim=1)
            last_logits, states = self.step(next_tok, states)

        return ids

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
