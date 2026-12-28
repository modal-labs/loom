from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import Tensor
from torch.nn import functional as F

from loom import BlockScaledTensor, DType, LoRAConfig
from loom.flops import FlopBatch, FlopCount
from loom.layers.expert_lora import ExpertLoRA
from loom.layers.kda import KDA
from loom.layers.linear import Linear, LoRALinear
from loom.layers.mla import MLA, mla_flops
from loom.models import build_model
from loom.models.moe import ExpertBank, LayerRouting
from loom.models.mxfp8 import configure_mxfp8_training
from loom.parameter_policy import configure_parameter_numerics
from loom.train import ActivationCheckpointing

from .._testing import check_packed_flops, dense_weights, frozen_numel, write_snapshot
from .checkpoint import Glm5Config
from .loader import load_weights
from .model import Glm5, MoE


@pytest.mark.parametrize(
    ("name", "parameters"),
    [
        ("glm-5.3", 743_377_019_904),
        ("glm-5.3-flash", 313_326_811_966),
        ("glm-5.4", 743_377_032_194),
    ],
)
def test_text_layout_and_adapter_coverage(name: str, parameters: int) -> None:
    flash = name == "glm-5.3-flash"
    adapter = LoRAConfig(rank=17)
    model = build_model(name, device="meta", lora_adapters=[adapter])
    assert isinstance(model, Glm5)
    precision = model.expert_precision(pretrained=True)
    loop = name == "glm-5.4"
    assert model.config.index_fp8 == loop
    assert precision["resident_dtype"] == (DType.MXFP8 if loop else DType.FP8_BLOCK)
    assert precision["forward_arithmetic"] == (DType.MXFP8 if loop else DType.BF16)
    layers = model.decoder_layers()
    assert len(layers) == (45 if flash else 78)
    assert frozen_numel(model) == parameters
    if loop:
        visits = [i for region, _ in model._regions() for i in region]
        assert visits == [*range(54), *range(26, 78)]
        assert model.config.loop_swa_window == 128
        assert model.config.mla_norm_eps == 1e-5
        # A repeat skips indexing and adds 1 + 2 + 3 + 3 visible window keys.
        batch = FlopBatch(lengths=(4,))
        repeat = mla_flops(batch, model.config, 26, True, 0, window=3)
        shared = mla_flops(batch, model.config, 27, True, 0)
        extra = 2 * 9 * 64 * (256 + 256)
        assert repeat == shared + FlopCount(
            forward=extra, backward_activation=2 * extra
        )
    attention = [layer.self_attn for layer in layers]
    assert sum(isinstance(m, KDA) for m in attention) == (34 if flash else 0)
    sources = [
        i
        for i, m in enumerate(attention)
        if isinstance(m, MLA) and m.indexer is not None
    ]
    assert sources == (list(range(3, 45, 4)) if flash else [0, 1, *range(2, 78, 4)])
    dense = {k for k, m in model.named_modules() if isinstance(m, LoRALinear)}
    experts = {k for k, m in model.named_modules() if isinstance(m, ExpertLoRA)}
    prefix = "model" if name == "glm-5.3" else "model.language_model"
    shared = f"{prefix}.layers.3.mlp.shared_experts.up_proj"
    assert shared in dense and f"{prefix}.layers.0.mlp.down_proj" in dense
    if loop:
        policy = configure_parameter_numerics(model)[f"{shared}.weight"]
        assert policy.storage == policy.forward == policy.backward == DType.MXFP8
        assert policy.gradient is None
    assert len(experts) == len(layers) - 3
    assert all(".indexer." not in k and ".gate." not in k for k in dense)
    model.validate_adapter_snapshot(experts, dense)
    with pytest.raises(ValueError, match="adapters"):
        model.validate_adapter_snapshot(experts, dense - {shared})
    with pytest.raises(ValueError, match="adapters"):
        model.validate_adapter_snapshot(set(), dense)
    check_packed_flops(model, adapter, 2003, 3073)


def test_fp8_index_rejects_key_pooling() -> None:
    config = Glm5Config(index_fp8=True, index_kpool=4)
    with torch.device("meta"), pytest.raises(ValueError, match="index_kpool=1"):
        MLA(config, 0)


def test_checkpointed_loop_matches_expanded_attention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Keep the full loop and checkpoint path on CPU, replacing only the
    # sparse attention kernel. All tokens fit inside the indexer's top-k.
    def sparse(
        q: Tensor, kv: Tensor, ids: Tensor, sinks: Tensor, scale: float, *, unique: bool
    ) -> Tensor:
        selected = kv[ids.long()]
        logits = torch.einsum("thd,tkd->thk", q, selected) * scale
        prob = logits.masked_fill(ids[:, None] < 0, -torch.inf).softmax(-1)
        return torch.einsum("thk,tkd->thd", prob, selected)

    monkeypatch.setattr("loom.layers.mla.sparse_mla", sparse)
    torch.manual_seed(538)
    config = Glm5Config(
        vocab_size=16,
        hidden_size=8,
        intermediate_size=12,
        num_hidden_layers=4,
        first_k_dense_replace=4,
        num_attention_heads=2,
        q_lora_rank=4,
        kv_lora_rank=4,
        qk_nope_head_dim=4,
        qk_rope_head_dim=0,
        v_head_dim=4,
        loop_prelude_layers=1,
        loop_layers=2,
        loop_cycles=2,
        loop_coda_layers=1,
        loop_swa_window=2,
    )
    model = Glm5(config).requires_grad_(False)
    model.checkpointing = ActivationCheckpointing.LAYER
    layers = model.decoder_layers()
    weight = (
        layers[1].get_parameter("self_attn.kv_a_proj_with_mqa.weight").requires_grad_()
    )
    ids = torch.arange(6)[None]
    actual = model.forward_hidden(ids)
    dy = torch.randn_like(actual)
    (grad,) = torch.autograd.grad(actual, weight, dy)

    def step(i: int, x: Tensor, prefix: Tensor | None = None) -> tuple[Tensor, Tensor]:
        layer = layers[i]
        attn = layer.self_attn
        assert isinstance(attn, MLA)
        hidden = layer.input_layernorm(x)
        q = attn.q_b_proj(attn.q_a_layernorm(attn.q_a_proj(hidden))).view(1, 6, 2, 4)
        kv = attn.kv_b_proj(attn.kv_a_layernorm(attn.kv_a_proj_with_mqa(hidden)))
        bank = kv if prefix is None else torch.cat((prefix, kv), 1)
        k, v = bank.view(1, -1, 2, 8).chunk(2, -1)
        mask = torch.ones(6, 6, dtype=torch.bool).tril()
        if prefix is not None:
            mask = torch.cat((mask, mask.triu(-1)), -1)
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask
        )
        x = x + attn.o_proj(y.transpose(1, 2).flatten(2))
        return x + layer.mlp(layer.post_attention_layernorm(x)), kv

    x, _ = step(0, model.backbone.embed_tokens(ids))
    for cycle in range(2):
        gate = getattr(model, f"loop_region_gate_1_{cycle}")
        beta = F.linear(F.rms_norm(x, (8,)), gate.weight, gate.bias).sigmoid()
        if cycle == 0:
            y, first = step(1, x)
            y, second = step(2, y)
        else:
            y, _ = step(1, x, first)
            y, _ = step(2, y, second)
        x = x + beta * (y - x)
    expected = model.backbone.norm(step(3, x)[0])
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(grad, torch.autograd.grad(expected, weight, dy)[0])


@pytest.mark.parametrize("loop", [False, True])
def test_attention_hooks_and_sparse_selection_reuse(
    monkeypatch: pytest.MonkeyPatch,
    loop: bool,
) -> None:
    visits: list[Tensor] = []

    def select(q: Tensor, *_: object, topk: int, **__: object) -> tuple[Tensor, None]:
        ids = torch.rand(len(q), len(q)).tril().topk(topk).indices.int()
        return ids.masked_fill(ids > torch.arange(len(q))[:, None], -1), None

    def sparse(
        q: Tensor, kv: Tensor, ids: Tensor, sinks: Tensor, scale: float, *, unique: bool
    ) -> Tensor:
        visits.append(ids)
        return q.new_zeros(*q.shape[:2], kv.size(1))

    monkeypatch.setattr("loom.layers.mla.select_indices", select)
    monkeypatch.setattr("loom.layers.mla.sparse_mla", sparse)
    torch.manual_seed(538)
    config = Glm5Config(
        vocab_size=16,
        hidden_size=8,
        intermediate_size=12,
        num_hidden_layers=11,
        first_k_dense_replace=11,
        num_attention_heads=2,
        q_lora_rank=4,
        kv_lora_rank=4,
        qk_nope_head_dim=4,
        qk_rope_head_dim=0,
        v_head_dim=4,
        index_topk=3,
        loop_prelude_layers=2 if loop else 0,
        loop_layers=8 if loop else 0,
        loop_cycles=2,
        loop_coda_layers=1 if loop else 0,
        loop_swa_window=2 if loop else 0,
    )
    model = Glm5(config)
    hooks: list[int] = []

    def record(module: torch.nn.Module, inputs: tuple, output: tuple) -> None:
        hooks.append(len(output))

    model.decoder_layers()[2].self_attn.register_forward_hook(record)
    model.forward_hidden(torch.arange(9)[None])
    if not loop:
        assert hooks == [3]
        return
    assert hooks == [3, 3]
    first, second = visits[2:10], visits[10:18]
    assert not torch.equal(first[0], first[4])
    for before, after in zip(first, second, strict=True):
        assert torch.equal(after[:, 2:], before)


def test_flash_full_finetuning(monkeypatch: pytest.MonkeyPatch) -> None:
    model = build_model("glm-5.3-flash", device="meta", weights="pretrained")
    assert isinstance(model, Glm5)
    assert model.expert_precision(pretrained=True)["resident_dtype"] == DType.BF16
    for name, param in model.named_parameters():
        selector = ".indexer." in name or name.endswith(".e_score_correction_bias")
        assert param.requires_grad != selector, name

    monkeypatch.setattr("loom.models.mxfp8.training_gpu_family", lambda _: "blackwell")
    configure_mxfp8_training(model, enabled=True)
    assert all(
        bank.forward_dtype == DType.MXFP8 and bank.grad_key is not None
        for bank in model.expert_banks()
    )
    proj = model.decoder_layers()[0].self_attn.o_proj
    assert (
        isinstance(proj, Linear) and proj.mxfp8_training and proj.grad_key is not None
    )
    model.lm_head.weight.requires_grad_(False)
    with pytest.raises(ValueError, match="fully trainable"):
        configure_mxfp8_training(model, enabled=True)
    with pytest.raises(ValueError, match="requires LoRA"):
        build_model("glm-5.3", device="cpu")


@pytest.mark.parametrize("storage", [DType.BF16, DType.FP8_BLOCK, DType.MXFP8])
def test_fp8_checkpoint_local_experts_and_router(
    tmp_path: Path, storage: DType
) -> None:
    loop = storage == DType.MXFP8
    c = Glm5Config(
        expert_dtype=storage,
        linear_dtype=DType.MXFP8 if loop else None,
        hidden_size=128,
        vocab_size=64,
        num_hidden_layers=1,
        first_k_dense_replace=0,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        q_lora_rank=64,
        kv_lora_rank=128,
        num_attention_heads=2,
        index_n_heads=2,
        loop_layers=1 if loop else 0,
        loop_cycles=2 if loop else 1,
        loop_swa_window=128 if loop else 0,
    )
    with torch.device("meta"):
        model = Glm5(c, (2, 4)).bfloat16().requires_grad_(False)
    tensors = dense_weights(model, fill=0)
    if loop:
        for name, param in model.named_parameters():
            if isinstance(param, BlockScaledTensor) and param.ndim == 2:
                tensors[name] = torch.ones_like(param.blocks, device="cpu")
                tensors[name + "_scale_inv"] = torch.full_like(
                    param.scales, 127, device="cpu"
                )
    prefix = "model.language_model.layers.0" if loop else "model.layers.0"
    key = f"{prefix}.self_attn.kv_a_proj_with_mqa.weight"
    tensors[key] = torch.ones(192, 128).to(torch.float8_e4m3fn)
    if loop:
        scales = torch.tensor([126, 127, 128, 129], dtype=torch.uint8).repeat(192, 1)
        scales[128:, 0] = 128
        tensors[key + "_scale_inv"] = scales
    else:
        # The rotary tail occupies a partial 128-row scale block.
        tensors[key + "_scale_inv"] = torch.tensor([[0.5], [2.0]])
    for e in (2, 3):
        for i, projection in enumerate(("gate", "up", "down")):
            key = f"{prefix}.mlp.experts.{e}.{projection}_proj.weight"
            tensors[key] = torch.full((128, 128), e).to(torch.float8_e4m3fn)
            tensors[key + "_scale_inv"] = (
                torch.full((128, 4), 127 + i, dtype=torch.uint8)
                if loop
                else torch.tensor([[2.0**i]])
            )
    write_snapshot(tmp_path, model=tensors)
    load_weights(model, tmp_path, torch.device("cpu"))
    (layer,) = model.decoder_layers()
    assert isinstance(layer.self_attn, MLA)
    weight = layer.self_attn.kv_a_proj_with_mqa.weight
    if loop:
        assert isinstance(weight, BlockScaledTensor) and weight.format == DType.MXFP8
        assert torch.equal(weight.scales, scales)
        weight = weight.dequantize()
        assert weight[0, ::32].tolist() == [0.5, 1.0, 2.0, 4.0]
    assert weight[::128, 0].tolist() == [0.5, 2.0]
    assert isinstance(layer.mlp, MoE)
    bank = layer.mlp.experts
    assert bank.weight_format == storage
    if storage == DType.FP8_BLOCK:
        from loom.kernels.moe.weights.fp8_block import FP8BlockWeight
        from loom.layers.moe_graph_weights import ExpertStaging, ExpertWeights

        def weights() -> ExpertWeights:
            return ExpertWeights(*bank.operands(), None, None)

        assert weights().matches(weights())
        gate_up, proj = bank.operands()
        assert isinstance(gate_up, FP8BlockWeight)
        assert isinstance(proj, BlockScaledTensor) and proj is bank.down_proj
        gu, down = gate_up.dequantize(), proj.dequantize()
        bank.prepare_for_fsdp()
        assert weights().matches(weights())
        stage = ExpertStaging(weights())
        reload = stage.stage(weights())
        staged = stage.weights.gate_up
        assert isinstance(staged, FP8BlockWeight)
        assert torch.equal(staged.dequantize(), gu)
        assert isinstance(stage.weights.down, BlockScaledTensor)
        assert torch.equal(stage.weights.down.dequantize(), down)
        # Backward must read the new all-gather, including the separate up scales.
        bank.register_parameter("up_proj", bank.get_parameter("gate_proj"))
        reload()
        assert torch.equal(staged.dequantize()[:, 1::2], gu[:, ::2])
    else:
        gu, down = bank.gate_up_proj, bank.down_proj
    if loop:
        assert isinstance(gu, BlockScaledTensor) and isinstance(down, BlockScaledTensor)
        assert gu.format == down.format == DType.MXFP8
        assert gu.blocks[:, :4, 0].float().tolist() == [[2] * 4, [3] * 4]
        assert gu.scales[:, :4, 0].tolist() == [[127, 128] * 2] * 2
        assert down.blocks[:, 0, 0].float().tolist() == [2, 3]
        assert down.scales.eq(129).all()
    else:
        assert gu[:, :4, 0].tolist() == [[2, 4, 2, 4], [3, 6, 3, 6]]
        assert down[:, 0, 0].tolist() == [8, 12]
    gate = layer.mlp.gate
    gate.weight[:, 0].copy_(torch.tensor([-2.0, -1.0, 0.0, 1.0]))
    gate.weight.requires_grad_(True)
    gate.e_score_correction_bias[0] = 10
    x = torch.ones(1, 128, requires_grad=True)
    routes = LayerRouting()
    scores, ids = gate(x, routes)
    assert sorted(ids[0].tolist()) == [0, 3]
    chosen = gate.weight[ids, 0].float().sigmoid()
    torch.testing.assert_close(scores, 2.5 * chosen / chosen.sum())
    gate.e_score_correction_bias.zero_()
    replay, _ = gate(x, routes)
    torch.testing.assert_close(replay, scores)
    dx, dw = torch.autograd.grad(replay[0, 0], (x, gate.weight))
    assert dx[0, 0] != 0
    assert dw[:, 0].nonzero().flatten().tolist() == [0, 3]


def test_loop_expert_rounding_and_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """The repeated visit reuses packed data but has its own reproducible dY cast."""
    from unittest.mock import Mock

    from loom.kernels.moe.weights.blockscaled import NativePeerWeight
    from loom.kernels.rounding import RoundingKey

    # Only packing requires a Blackwell device. Keep the real operand and keys.
    monkeypatch.setattr(
        "loom.kernels.moe.weights.blockscaled.training_gpu_family",
        lambda device: "blackwell",
    )
    monkeypatch.setattr(
        "loom.kernels.moe.weights.blockscaled._weight_operand",
        lambda bank, *, padding: Mock(qdata=bank.blocks, scale=bank.scales.clone()),
    )
    bank = ExpertBank(128, 128, 2, weight_format=DType.MXFP8)
    bank.grad_key = RoundingKey(3)

    def operand(pass_index: int) -> NativePeerWeight:
        value = bank.operands(pass_index)[0]
        assert isinstance(value, NativePeerWeight)
        assert value.weight_format == value.activation_format == DType.MXFP8
        assert value.adjoint_rounding() is None
        return value

    first, second = operand(0), operand(1)
    assert first.forward_operand is second.forward_operand
    assert operand(1) is second
    a, b = first.activation_rounding(), second.activation_rounding()
    assert a and b and a.stream_id != b.stream_id

    weight = bank.gate_up_proj
    assert isinstance(weight, BlockScaledTensor)
    weight.scales.zero_()
    assert operand(1).forward_operand is not first.forward_operand

    updated = ExpertBank(128, 128, 2, weight_format=DType.MXFP8)
    updated.gate_up_proj_scales.fill_(127)
    bank.load_state_dict(updated.state_dict())
    for visit in (0, 1):
        assert operand(visit).forward_operand.scale.eq(127).all()
    updated.gate_up_proj_scales.fill_(130)
    weight.copy_(updated.gate_up_proj)
    for visit in (0, 1):
        assert operand(visit).forward_operand.scale.eq(130).all()

    bank.prepare_for_fsdp()
    reloaded = operand(1).for_backward()()
    draws = reloaded.activation_rounding()
    assert draws and draws.stream_id == b.stream_id
    bank.grad_key = None
    assert operand(1).activation_rounding() is None
