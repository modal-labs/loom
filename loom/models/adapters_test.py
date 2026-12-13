from __future__ import annotations

from copy import deepcopy

import pytest
import torch
from torch import nn

from loom._testing import build_test_gpt_oss
from loom.layers.linear import LoRALinear


def _randomize_adapters(model: nn.Module) -> None:
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.normal_(std=0.05)


def test_decoder_checkpoint_captures_slots_for_each_forward() -> None:
    from loom.models.gpt_oss import configure_gpt_oss_training

    torch.manual_seed(2248)
    model = build_test_gpt_oss(lora_rank=2, num_adapters=3)
    _randomize_adapters(model)
    checkpointed = deepcopy(model)
    configure_gpt_oss_training(checkpointed, attention="eager", checkpoint_layers=True)
    docs = torch.randint(model.vocab_size, (2, 6))
    slots = torch.tensor([[0, 0, 0, 1, 1, 1], [1, 1, 2, 2, 2, 2]])
    second_slots = torch.tensor([[0, 1, 1, 1, 1, 1], [2, 2, 2, 2, 2, 2]])

    def run(module: nn.Module) -> None:
        first = module(docs, adapter_slots=slots)
        second = module(docs.flip(1), adapter_slots=second_slots)
        second.sum().backward()
        first.sum().backward(retain_graph=True)
        first.sum().backward()

    run(model)
    run(checkpointed)
    for name, p in model.named_parameters():
        torch.testing.assert_close(p.grad, checkpointed.get_parameter(name).grad)


def test_model_slot_operand_precision_is_independent() -> None:
    from loom.parameter_policy import configure_parameter_numerics

    model = build_test_gpt_oss(lora_rank=2, num_adapters=2)
    named = "model.layers.0."
    configure_parameter_numerics(
        model,
        {
            named + "self_attn.q_proj.extra_adapters.0.lora_A.weight": {
                "forward": "bf16"
            },
            named + "mlp.experts.extra_adapters.0.gate_proj.lora_A.weight": {
                "forward": "bf16"
            },
        },
    )
    q = model.model.layers[0].self_attn.q_proj
    experts = model.model.layers[0].mlp.experts.expert_lora
    assert isinstance(q, LoRALinear)
    assert q.compute_dtypes == experts.compute_dtypes == {}
    assert q.adapter_for_slot(1).compute_dtypes == {"lora_A": torch.bfloat16}
    assert experts.adapter_for_slot(1).compute_dtypes == {"gate_A": torch.bfloat16}


def test_mixed_packed_expert_rows_recover_source_token_slots() -> None:
    from transformers import GptOssConfig

    from loom.layers.adapter_routing import AdapterRouting, use_adapter_routing
    from loom.models.gpt_oss.experts import attach_expert_lora
    from loom.models.gpt_oss.packed import PackedExperts

    torch.manual_seed(74)
    cfg = GptOssConfig(num_local_experts=3, hidden_size=32, intermediate_size=32)
    bank = PackedExperts(cfg)
    with torch.no_grad():
        bank.gate_up_proj_bias.zero_()
        bank.down_proj_bias.zero_()
        for weight in (bank.gate_up_proj, bank.down_proj):
            weight.blocks.random_(0, 256)
            weight.scales.fill_(122)
    attach_expert_lora(bank, 4, num_adapters=3)
    _randomize_adapters(bank)
    reference = deepcopy(bank)
    states = torch.randn(6, 32, dtype=torch.bfloat16, requires_grad=True)
    other = states.detach().clone().requires_grad_()
    slots = torch.tensor([0, 0, 0, 2, 2, 2])
    ids = torch.tensor([[0, 1], [1, 2], [2, 0], [2, 1], [0, 1], [0, 1]])
    scores = torch.rand(ids.shape, dtype=torch.bfloat16)
    with use_adapter_routing(AdapterRouting.from_tokens(slots, slots, 3)):
        actual = bank(states, ids, scores)
    expected = torch.zeros_like(actual)
    for slot in (2, 0):
        rows = (slots == slot).nonzero().flatten()
        local = slots.index_select(0, rows)
        with use_adapter_routing(AdapterRouting.from_tokens(local, local, 3)):
            part = reference(other[rows], ids[rows], scores[rows])
        expected = expected.index_copy(0, rows, part)
    torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.004)
    dy = torch.randn_like(actual)
    actual.backward(dy)
    expected.backward(dy)
    torch.testing.assert_close(states.grad, other.grad, rtol=0.02, atol=0.008)
    for name, p in bank.named_parameters():
        torch.testing.assert_close(
            p.grad, reference.get_parameter(name).grad, rtol=0.02, atol=0.008
        )


@pytest.mark.parametrize("amp", [False, True])
def test_contiguous_dense_slots_match_independent_slots_with_partial_coverage(
    amp: bool,
) -> None:
    from loom.layers.adapter_routing import AdapterRouting, use_adapter_routing

    torch.manual_seed(144)
    model = LoRALinear(nn.Linear(7, 12), 3, num_adapters=3, slot_ranks=(3, 0, 2))
    _randomize_adapters(model)
    model.compute_dtypes.update(lora_A=torch.bfloat16, lora_B=torch.float32)
    ref = deepcopy(model)
    x = torch.randn(3, 3, 7, requires_grad=True)
    ref_x = x.detach().clone().requires_grad_()
    slots = torch.tensor([0] * 4 + [1] * 2 + [2] * 3)
    routing = AdapterRouting.from_tokens(slots, slots, num_adapters=3)
    assert routing.spans == ((0, 0, 4), (1, 4, 6), (2, 6, 9))
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        with use_adapter_routing(routing):
            out = model(x)
        # The shared base is computed on the entire token block. Individual
        # adapters can have different operand overrides under ambient AMP.
        base = torch.nn.functional.linear(ref_x, ref.weight, ref.bias)
        a, disabled, b = ref_x.flatten(0, 1).split([4, 2, 3])
        with torch.autocast("cpu", enabled=False):
            reduced = torch.nn.functional.linear(
                a.bfloat16(), ref.lora_A.weight.bfloat16()
            )
            first = ref.lora_B(reduced.float())
        last = ref.adapter_for_slot(2)
        pieces = (first, disabled.new_zeros((2, 12)), last.lora_B(last.lora_A(b)))
        expected = base + torch.cat(pieces).view_as(base)
    torch.testing.assert_close(out, expected)
    dy = torch.randn_like(expected)
    out.backward(dy)
    expected.backward(dy)
    torch.testing.assert_close(x.grad, ref_x.grad)
    for name, param in model.named_parameters():
        torch.testing.assert_close(param.grad, ref.get_parameter(name).grad)


@pytest.mark.parametrize("ids", [[1, 1, 0], [0, 1, 0]])
def test_dense_routing_rejects_unsorted_slots(ids: list[int]) -> None:
    from loom.layers.adapter_routing import AdapterRouting

    slots = torch.tensor(ids)
    with pytest.raises(ValueError, match="sorted by adapter ID"):
        AdapterRouting.from_tokens(slots, slots, 2)


def test_sorted_spans_survive_head_trimming_and_chunks() -> None:
    from loom.layers.adapter_routing import AdapterRouting

    slots = torch.tensor([[0, 0, 1], [2, 2, 2], [2, 3, 3]])
    routing = AdapterRouting.from_tokens(slots, slots, 4).without_last_column(3)
    assert routing.spans == ((0, 0, 2), (2, 2, 5), (3, 5, 6))
    chunks = list(routing.chunks(4))
    assert chunks[0].spans == ((0, 0, 2), (2, 2, 4))
    assert chunks[1].spans == ((2, 0, 1), (3, 1, 2))
    assert torch.equal(
        torch.cat([chunk.slots for chunk in chunks]), slots[:, :-1].flatten()
    )
