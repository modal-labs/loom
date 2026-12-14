from __future__ import annotations

import pytest
import torch

from loom.layers.expert_lora import ExpertLoRA
from loom.numerics import DType


def test_ungated_bank_names_two_projections_and_rejects_the_gated_api() -> None:
    gated = ExpertLoRA(8, 6, 3, 2, "cpu")
    assert gated.expert_factor_names == ("gate_B", "up_B", "down_A")
    lora = ExpertLoRA(8, 6, 3, 2, "cpu", num_adapters=2, slot_ranks=(2, 0), gated=False)
    assert lora.factor_names == ("up_A", "up_B", "down_A", "down_B")
    assert lora.expert_factor_names == ("up_B", "down_A")
    assert not hasattr(lora, "gate_A") and not hasattr(
        lora.adapter_for_slot(1), "gate_B"
    )
    factors, slots = ExpertLoRA(8, 6, 3, 2, "cpu", gated=False).routed_factors(
        torch.zeros(4, 1, dtype=torch.long), None
    )
    assert slots is None and factors is not None
    assert [tuple(w.shape) for w in factors] == [(2, 8), (3, 6, 2), (3, 2, 6), (8, 2)]

    x, ids, ends = torch.zeros(4, 8), torch.arange(4), torch.tensor([2, 3, 4])
    pre = torch.zeros(4, 6)
    calls = (
        lambda: lora.source_gate_up(x),
        lambda: lora.gate_up(x, ids, ends),
        # An empty slot must not fall through to a missing gate factor either.
        lambda: lora.adapter_for_slot(1).gate_up(x, ids, ends),
        # Even widths would otherwise be read as interleaved gate/up halves.
        lambda: lora.checkpointed_down(pre, pre, pre, ends, None, "swiglu", DType.BF16),
    )
    for call in calls:
        with pytest.raises(ValueError, match="requires gated experts"):
            call()
