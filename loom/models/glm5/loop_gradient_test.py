from __future__ import annotations

import pytest
import torch
from torch import Tensor, nn

from loom.layers import mla
from loom.train import ActivationCheckpointing

from .checkpoint import Glm5Config, Loop
from .model import Glm5


def _attention(
    q: Tensor, kv: Tensor, indices: Tensor, sinks: Tensor, scale: float
) -> Tensor:
    rows = kv[indices.clamp_min(0).long()]
    scores = torch.bmm(q, rows.mT) * scale
    probs = scores.masked_fill(indices[:, None] == -1, -torch.inf).softmax(-1)
    return torch.bmm(probs, rows)


@pytest.mark.parametrize("checkpoint", [None, ActivationCheckpointing.LAYER])
def test_second_pass_reads_differentiable_first_pass_keys(
    checkpoint: ActivationCheckpointing | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mla, "sparse_mla", _attention)
    torch.manual_seed(54)
    config = Glm5Config(
        hidden_size=16,
        num_hidden_layers=1,
        intermediate_size=32,
        vocab_size=20,
        pad_token_id=19,
        num_attention_heads=2,
        q_lora_rank=8,
        kv_lora_rank=8,
        qk_nope_head_dim=8,
        qk_rope_head_dim=0,
        v_head_dim=8,
        loop=Loop(0, 1),
    )
    model = Glm5(config)
    model.checkpointing = checkpoint
    layer = model.decoder_layers()[0]
    gates = model.backbone.loop_damp_gates
    # Suppress the first residual update so both visits see the same keys.
    with torch.no_grad():
        for gate, bias in zip(gates, (-100.0, 100.0), strict=True):
            assert isinstance(gate, nn.Linear) and gate.bias is not None
            gate.weight.zero_()
            gate.bias.fill_(bias)
    states: list[Tensor] = []

    def save_kv(
        module: nn.Module, inputs: tuple, out: tuple[Tensor, Tensor, Tensor]
    ) -> None:
        states.append(out[2])

    with layer.self_attn.register_forward_hook(save_kv):
        y = model.forward_hidden(torch.arange(7)[None])
    first, second = states
    torch.testing.assert_close(first, second)
    probe = torch.randn_like(y)
    left, right = torch.autograd.grad(y, (first, second), probe)
    assert torch.count_nonzero(left) > 0
    torch.testing.assert_close(left, right, atol=1e-6, rtol=1e-5)
