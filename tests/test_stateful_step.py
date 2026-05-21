"""Stateful step must equal parallel forward, layer-by-layer and end-to-end."""

import pytest
import torch

from mamba.block import MambaBlock, MambaResidualBlock
from mamba.model import MambaLM
from mamba.selective_ssm import SelectiveSSM


@torch.no_grad()
def test_selective_ssm_step_matches_forward():
    torch.manual_seed(0)
    layer = SelectiveSSM(d_model=32, d_state=16).eval()
    x = torch.randn(2, 8, 32)

    y_par = layer(x)                                       # (B, L, D)

    # Step through one token at a time.
    h = layer.allocate_state(batch_size=2)
    ys = []
    for t in range(x.shape[1]):
        y_t, h = layer.step(x[:, t], h)
        ys.append(y_t)
    y_seq = torch.stack(ys, dim=1)

    assert torch.allclose(y_par, y_seq, atol=1e-5), (
        f"SSM step / forward disagree, max diff = {(y_par - y_seq).abs().max():.3e}"
    )


@torch.no_grad()
def test_block_step_matches_forward():
    torch.manual_seed(0)
    block = MambaBlock(d_model=32, d_state=16, d_conv=4).eval()
    x = torch.randn(2, 8, 32)

    y_par = block(x)

    conv_state, ssm_state = block.allocate_state(batch_size=2)
    ys = []
    for t in range(x.shape[1]):
        y_t, conv_state, ssm_state = block.step(x[:, t], conv_state, ssm_state)
        ys.append(y_t)
    y_seq = torch.stack(ys, dim=1)

    assert torch.allclose(y_par, y_seq, atol=1e-5), (
        f"Block step / forward disagree, max diff = {(y_par - y_seq).abs().max():.3e}"
    )


@torch.no_grad()
def test_lm_step_matches_forward():
    torch.manual_seed(0)
    model = MambaLM(vocab_size=100, d_model=32, n_layer=2, d_state=16).eval()
    ids = torch.randint(0, 100, (2, 12))

    logits_par = model(ids)                               # (B, L, V)

    states = model.allocate_inference_cache(batch_size=2)
    logits_seq = []
    for t in range(ids.shape[1]):
        lg, states = model.step(ids[:, t], states)
        logits_seq.append(lg)
    logits_seq = torch.stack(logits_seq, dim=1)

    assert torch.allclose(logits_par, logits_seq, atol=1e-4), (
        f"LM step / forward disagree, max diff = {(logits_par - logits_seq).abs().max():.3e}"
    )
