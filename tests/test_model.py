"""End-to-end smoke test of MambaLM."""

import torch

from mamba.model import MambaLM


def test_forward_shape():
    model = MambaLM(vocab_size=100, d_model=64, n_layer=2, d_state=16).eval()
    input_ids = torch.randint(0, 100, (2, 32))
    logits = model(input_ids)
    assert logits.shape == (2, 32, 100)


def test_loss_finite():
    torch.manual_seed(0)
    model = MambaLM(vocab_size=100, d_model=64, n_layer=2, d_state=16)
    input_ids = torch.randint(0, 100, (2, 32))
    logits = model(input_ids)
    loss = torch.nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, 100), input_ids[:, 1:].reshape(-1)
    )
    assert torch.isfinite(loss)
