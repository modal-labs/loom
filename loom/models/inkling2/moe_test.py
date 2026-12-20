from __future__ import annotations

from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch.utils.checkpoint import checkpoint

from loom.engine import _deterministic_training
from loom.kernels.moe.weights.inkling_quant import InklingPackedWeight
from loom.layers.lora_config import LoRAConfig
from loom.models.inkling2.checkpoint import Inkling2Config, LoopConfig
from loom.models.inkling2.model import Inkling2
from loom.models.inkling2.moe import MoE, _RouterProjection
from loom.train import TrainingConfig


@pytest.mark.gpu(sm_min=100)
@pytest.mark.parametrize(("width", "experts"), [(2304, 128), (4608, 384)])
@_deterministic_training()
def test_frozen_router_prefixes(width: int, experts: int) -> None:
    torch.manual_seed(771)
    x = torch.randn(774, width, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(experts, width, device="cuda", dtype=torch.bfloat16) * 0.02
    full = _RouterProjection.apply(x, weight)
    for tokens in (1, 34, 257):
        prefix = _RouterProjection.apply(x[:tokens], weight)
        torch.testing.assert_close(prefix, full[:tokens], rtol=0, atol=0)
    dy = torch.randn_like(full)
    (dx,) = torch.autograd.grad(full, x, dy)
    torch.testing.assert_close(dx, (dy @ weight.float()).bfloat16(), rtol=0, atol=0)


@pytest.mark.parametrize("layer_idx", [0, 5], ids=["nvfp4", "mxfp8"])
@pytest.mark.parametrize("lora", [False, True])
def test_split_checkpoint_and_routed_gradients(
    tmp_path: Path, layer_idx: int, lora: bool
) -> None:
    config = Inkling2Config(
        vocab_size=64,
        unpadded_vocab_size=64,
        hidden_size=64,
        head_dim=8,
        loop_config=LoopConfig(core_start=0, core_end=6, num_passes=2, gate_rank=4),
        num_hidden_layers=6,
        num_attention_heads=8,
        intermediate_size=32,
        n_routed_experts=4,
        num_experts_per_tok=2,
    )
    model = Inkling2(config)
    mlp = model.decoder_layers()[layer_idx].mlp
    owner = MoE(config, layer_idx, expert_range=(2, 4))
    rng = torch.Generator().manual_seed(53)
    mlp.gate.weight.normal_(std=0.05, generator=rng)
    mlp.gate.bias.normal_(std=0.15, generator=rng)
    dense = []
    for name, cols in (("w13_weight", 64), ("w2_weight", 32)):
        packed = InklingPackedWeight.quantize(
            torch.randn(4, 64, cols, generator=rng) * 0.05,
            config.expert_dtype(layer_idx),
        )
        dense.append(packed.dequantize().float())
        key = f"experts.{name}"
        parts = {key: packed.values, f"{key}_scale": packed.block_scales}
        if packed.expert_scales is not None:
            parts[f"{key}_amax"] = packed.expert_scales * 2048
            parts[f"{key}_outer_scale_denominator"] = torch.tensor([2048.0])
        save_file(parts, tmp_path / name)
        with safe_open(tmp_path / name, framework="pt") as reader:
            mlp.load_experts(reader, "experts")
            owner.load_experts(reader, "experts")
    for key, part in mlp.experts.state_dict().items():
        local = owner.experts.state_dict()[key]
        assert torch.equal(local.view(torch.uint8), part[2:].view(torch.uint8))

    x = torch.randn(2, 5, 64, generator=rng, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        routed = mlp.gate(x)
    torch.testing.assert_close(routed, mlp.gate(x), atol=0, rtol=0)
    if lora:
        torch.manual_seed(17)
        model.attach_adapters((LoRAConfig(4, train_attn=False, train_unembed=False),))
        adapter = mlp.experts.expert_lora
        assert adapter is not None
        with torch.no_grad():
            for factor in (
                adapter.gate_B,
                adapter.up_B,
                adapter.down_A,
                adapter.down_B,
            ):
                factor.normal_(std=0.05, generator=rng)
    model.configure_training(TrainingConfig())
    actual = mlp(x, pass_index=1)
    probabilities = (x @ mlp.gate.weight.T).sigmoid()
    ids = (probabilities + mlp.gate.bias).topk(2).indices
    scores = probabilities.gather(-1, ids)
    scores = 8 * scores / scores.sum(-1, keepdim=True)
    w13, w2 = dense
    # Materialize the adapted projections as a reference for the routed path.
    if adapter := mlp.experts.expert_lora:
        gate = adapter.gate_B @ adapter.gate_A
        up = adapter.up_B @ adapter.up_A
        w13 = w13 + torch.stack((gate, up), dim=2).flatten(1, 2)
        w2 = w2 + adapter.down_B @ adapter.down_A
    gu = (w13[ids] @ x[:, :, None, :, None]).squeeze(-1)
    gate, up = gu[..., ::2], gu[..., 1::2]
    hidden = 4 * (gate / 4).tanh() * gate.sigmoid() * 25 * (up / 25).tanh()
    outputs = (w2[ids] @ hidden.unsqueeze(-1)).squeeze(-1)
    expected = (outputs * scores.unsqueeze(-1)).sum(-2)
    torch.testing.assert_close(actual, expected)
    dy = torch.randn(x.shape, generator=rng)
    leaves = (x, *(p for p in mlp.parameters() if p.requires_grad))
    grad = torch.autograd.grad(actual, leaves, dy)
    torch.testing.assert_close(grad, torch.autograd.grad(expected, leaves, dy))
    # The recurrent passes reuse one set of trainable factors.
    replay = checkpoint(mlp, x, pass_index=0, use_reentrant=False)
    torch.testing.assert_close(replay, actual, atol=0, rtol=0)
    torch.testing.assert_close(
        torch.autograd.grad(replay, leaves, dy), grad, atol=0, rtol=0
    )
