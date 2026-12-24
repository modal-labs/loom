from __future__ import annotations

import pytest
import torch

from loom.block_scaled_tensor import BlockScaledTensor

from .packed import MXFP8ExpertBank


@pytest.mark.gpu(sm=(100, 103))
def test_reloaded_expert_scales_reach_both_passes() -> None:
    def bank(scale: int) -> MXFP8ExpertBank:
        with torch.device("cuda"):
            experts = MXFP8ExpertBank(128, 128, 2, None)
        for weight in experts.parameters():
            assert isinstance(weight, BlockScaledTensor)
            weight.blocks.fill_(1)
            weight.scales.fill_(scale)
        return experts

    experts = bank(127)
    x = torch.ones(32, 128, device="cuda", dtype=torch.bfloat16)
    cu = torch.tensor([0, 12, 32], device=x.device, dtype=torch.int32)
    before = experts.operands()[1].project(x, cu)
    assert torch.all(before == 128)
    experts.load_state_dict(bank(130).state_dict())
    for repeat in (False, True):
        after = experts.operands(repeat=repeat)[1].project(x, cu)
        assert torch.equal(after, before * 8)
