"""Test the LTI SSM reference: recurrent and convolutional modes must agree."""

import pytest
import torch

from mamba.ssm import SSM


@pytest.mark.parametrize("d_model,d_state,L", [(4, 8, 16), (8, 16, 64)])
def test_recurrent_equals_convolutional(d_model, d_state, L):
    torch.manual_seed(0)
    ssm = SSM(d_model=d_model, d_state=d_state).eval()
    x = torch.randn(2, L, d_model)
    y_rec = ssm.forward_recurrent(x)
    y_cnv = ssm.forward_convolutional(x)
    assert torch.allclose(y_rec, y_cnv, atol=1e-5)
