from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from torch.utils.checkpoint import checkpoint

from loom.engine import _deterministic_training
from loom.kernels.moe.weights.inkling_quant import InklingPackedWeight
from loom.layers.moe import build_moe_plan
from loom.layers.moe_graph_weights import ExpertWeights
from loom.models.inkling2.checkpoint import Inkling2Config
from loom.models.inkling2.loader import load_weights
from loom.models.inkling2.moe import MoE, _RouterProjection
from loom.numerics import DType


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
def test_split_checkpoint_and_routed_input_gradient(
    tmp_path: Path, layer_idx: int
) -> None:
    config = Inkling2Config(
        hidden_size=64,
        num_hidden_layers=6,
        num_attention_heads=8,
        intermediate_size=32,
        n_routed_experts=4,
        num_experts_per_tok=2,
    )
    mlp = MoE(config, layer_idx)
    owner = MoE(config, layer_idx, expert_range=(2, 4))
    rng = torch.Generator().manual_seed(53)
    mlp.gate.weight.normal_(std=0.05, generator=rng)
    mlp.gate.bias.normal_(std=0.15, generator=rng)
    gate = {f"gate.{key}": value for key, value in mlp.gate.state_dict().items()}
    save_file(gate, tmp_path / "gate")
    mapping = dict.fromkeys(gate, "gate")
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
        mapping.update(dict.fromkeys(parts, name))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": mapping})
    )
    load_weights(mlp, tmp_path, torch.device("cpu"))
    load_weights(owner, tmp_path, torch.device("cpu"))
    torch.testing.assert_close(owner.gate.weight, mlp.gate.weight)
    mlp.experts.forward_dtype = DType.BF16
    mlp.experts.moe_plan = build_moe_plan("cpu", activation=mlp.experts.activation)
    # Graph replay binds the packed storage, even with fresh projection wrappers.
    captured = ExpertWeights(*mlp.experts.operands(), None, None)
    assert captured.matches(ExpertWeights(*mlp.experts.operands(), None, None))
    x = torch.randn(2, 5, 64, generator=rng, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        routed = mlp.gate(x)
    torch.testing.assert_close(routed, mlp.gate(x), atol=0, rtol=0)
    actual = mlp(x)
    probabilities = (x @ mlp.gate.weight.T).sigmoid()
    ids = (probabilities + mlp.gate.bias).topk(2).indices
    scores = probabilities.gather(-1, ids)
    scores = 8 * scores / scores.sum(-1, keepdim=True)
    w13, w2 = dense
    gu = (w13[ids] @ x[:, :, None, :, None]).squeeze(-1)
    gate, up = gu[..., ::2], gu[..., 1::2]
    hidden = 4 * (gate / 4).tanh() * gate.sigmoid() * 25 * (up / 25).tanh()
    outputs = (w2[ids] @ hidden.unsqueeze(-1)).squeeze(-1)
    expected = (outputs * scores.unsqueeze(-1)).sum(-2)
    torch.testing.assert_close(actual, expected)
    dy = torch.randn(x.shape, generator=rng)
    grad = torch.autograd.grad(actual, x, dy)
    torch.testing.assert_close(grad, torch.autograd.grad(expected, x, dy))
    replay = checkpoint(mlp, x, use_reentrant=False)
    torch.testing.assert_close(replay, actual, atol=0, rtol=0)
    torch.testing.assert_close(torch.autograd.grad(replay, x, dy), grad, atol=0, rtol=0)

    # Loading just this rank's experts and sharding after load must agree.
    full = mlp.experts.state_dict()
    mlp.experts.shard(2, 4)
    assert not captured.matches(ExpertWeights(*mlp.experts.operands(), None, None))
    for local in (owner.experts, mlp.experts):
        for key, part in local.state_dict().items():
            assert torch.equal(part.view(torch.uint8), full[key][2:].view(torch.uint8))
