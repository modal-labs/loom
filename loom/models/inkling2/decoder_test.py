from __future__ import annotations

from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from loom.kernels.attention.relative.relative_test import reference_attention
from loom.multimodal import ImageBatch
from loom.train import ActivationCheckpointing, TrainingConfig

from .checkpoint import Inkling2Config, LoopConfig
from .decoder import _Controller, _Norm
from .model import Inkling2
from .moe import MoE


@pytest.mark.gpu(sm_min=90)
def test_recurrent_gates_and_input_gradients() -> None:
    """Check both frozen gate projections and the FP32 residual against eager."""
    torch.manual_seed(19)
    width = 2304
    gate = _Controller(width, 64, 1e-6).to("cuda", torch.bfloat16).requires_grad_(False)
    norm = _Norm(width, gate.eps).to("cuda", torch.bfloat16).requires_grad_(False)
    norm.weight.normal_()
    x, message = torch.randn(
        2, 1, 257, width, device="cuda", requires_grad=True
    ).unbind()
    saved = []

    def record(t: torch.Tensor) -> torch.Tensor:
        saved.append((t.shape, t.dtype))
        return t

    with torch.autograd.graph.saved_tensors_hooks(record, lambda t: t):
        out = gate(x, message, norm)
    assert ((257, 64), torch.bfloat16) in saved
    assert ((257, 2 * width), torch.float32) not in saved
    pair = F.rms_norm(torch.stack((x, message), dim=-2), (width,), eps=gate.eps)
    latent = F.linear(pair.flatten(-2).bfloat16(), gate.down_weight).float()
    gain = F.linear(latent, gate.gain_weight.float()).tanh()
    forget = F.linear(latent, gate.forget_weight.float()).tanh()
    expected = F.rms_norm(
        x * (1 - forget) + message * gain, (width,), norm.weight.float(), norm.eps
    ).bfloat16()
    dy = torch.randn_like(out)
    actual_grads = torch.autograd.grad(out, (x, message), dy)
    replay = checkpoint(gate, x, message, norm, use_reentrant=False)
    torch.testing.assert_close(
        torch.autograd.grad(replay, (x, message), dy), actual_grads, atol=0, rtol=0
    )
    reference_grads = torch.autograd.grad(expected, (x, message), dy)
    for actual, ref in zip(
        (out, *actual_grads), (expected, *reference_grads), strict=True
    ):
        assert (actual.float() - ref.float()).norm() < 0.002 * ref.float().norm()


def test_loop_restarts_from_prefix_and_preserves_message_gradients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(71)
    config = Inkling2Config(
        vocab_size=64,
        unpadded_vocab_size=64,
        hidden_size=32,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        n_routed_experts=4,
        num_experts_per_tok=2,
        intermediate_size=32,
        n_layers_per_attn_res_block=2,
        loop_config=LoopConfig(core_start=2, core_end=6, num_passes=3, gate_rank=4),
    )
    model = Inkling2(config)
    decoder = model.backbone
    # Keep the MLP message active without requiring packed expert weights.
    monkeypatch.setattr(MoE, "forward", nn.Identity.forward)
    ids = torch.randint(config.vocab_size, (1, 7))
    positions = torch.tensor([[0, 1, 2, 0, 1, 2, 3]])
    queries = (
        decoder.middle_cycle_cross_pass_queries.requires_grad_(),
        decoder.middle_cycle_cross_pass_kv_queries.requires_grad_(),
    )
    with reference_attention():
        expected = decoder(ids, positions)
        # Features replace normalized text rows unchanged, including their scale.
        features = torch.full((2, config.hidden_size), 0.25)
        indices = torch.tensor([1, 4])
        images = ImageBatch(features, indices, positions.expand(3, -1, -1))
        first_layer = Mock(return_value=None)
        with decoder.layers[0].register_forward_pre_hook(first_layer):
            decoder(ids, positions, images=images)
        inputs = decoder.embed_norm(decoder.embed(ids))
        inputs[0, indices] = features
        torch.testing.assert_close(first_layer.call_args.args[1][0], inputs)

        dy = torch.randn_like(expected)
        gradients = torch.autograd.grad(expected, queries, dy)
        assert all((g.norm(dim=-1) > 0).all() for g in gradients)
        projection = model.decoder_layers()[3].attn.wq_du
        for policy in ActivationCheckpointing:
            model.configure_training(TrainingConfig(activation_checkpointing=policy))
            calls = Mock(return_value=None)
            with projection.register_forward_pre_hook(calls):
                actual = decoder(ids, positions)
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(
                    torch.autograd.grad(actual, queries, dy), gradients
                )
            # One projection per pass. Only whole-layer checkpointing replays it.
            if policy.whole_layer:
                assert calls.call_count > 3
            else:
                assert calls.call_count == 3

        # With gates off, repeating the core must give the single-pass answer.
        with torch.no_grad():
            for name, param in decoder.named_parameters():
                if name.endswith("down_weight"):
                    param.zero_()
            repeated = decoder(ids, positions)
            decoder.config = replace(config, loop_config=None)
            torch.testing.assert_close(repeated, decoder(ids, positions))
