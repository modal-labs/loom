from __future__ import annotations

import pytest
import torch

from loom.block_scaled_tensor import BlockScaledTensor
from loom.kernels.moe.weights.blockscaled import NativeMXFP8Weight
from loom.models.glm5.experts import MXFP8ExpertBank


@pytest.mark.gpu(sm=(100, 103))
def test_mxfp8_experts_round_up_only_forward_scales() -> None:
    from loom.kernels.moe.peer.blockscaled_scatter import scatter_down
    from loom.kernels.moe.peer.gate import local_gate_up
    from loom.kernels.moe.peer.pipeline import stage_waves

    with torch.device("cuda"):
        bank = MXFP8ExpertBank(128, 128, 3, None)
        eye = torch.eye(128)
        x = torch.zeros(131, 128, dtype=torch.bfloat16)
        cu = torch.tensor([0, 17, 17, len(x)], dtype=torch.int32)
    for w in (bank.gate_up_proj, bank.down_proj):
        assert isinstance(w, BlockScaledTensor)
        w.blocks.copy_(eye.repeat(w.size(1) // 128, 1))
        w.scales.fill_(127)
    gate_up, down = bank.operands()

    # At scale two the smallest E4M3 value at scale one ties to zero.
    x[1:, ::32] = x.new_tensor([448, 456, -464, 466])
    x[1:, 1::32] = 2**-9
    x[0, 32] = 2**-120
    expected = torch.zeros_like(x)
    expected[1:, ::32] = x.new_tensor([448, 448, -448, 480])
    expected[1:, 1] = 2**-9
    expected[0, 32] = 2**-120
    y = down.project(x.requires_grad_(), cu)
    assert torch.equal(y, expected)
    pre = expected.repeat(1, 2)
    waves = stage_waves(cu, len(x), 47, torch.cuda.Stream(), lambda *_: None)
    assert torch.equal(gate_up.project(x.detach(), cu, waves=waves), pre)
    order = torch.arange(len(x), device=x.device)
    assert torch.equal(local_gate_up(x.detach(), order, cu, gate_up, 1), pre)
    out = torch.empty_like(x)
    reload_down = down.for_backward()
    packed = scatter_down(x.detach(), cu, reload_down(), None, out)
    assert packed is not None and torch.equal(out, expected)
    sf = packed[1].view(torch.uint8)
    assert sf[0, 0, 0, 0, 0].tolist() == [127, 1, 127, 127]
    assert sf[0, 0, 0, 1, 0].tolist() == [127, 128, 128, 128]

    nearest = expected.clone()
    nearest[1:, 33] = nearest[1:, 65] = 2**-9
    w = bank.down_proj
    assert isinstance(w, BlockScaledTensor)
    default = NativeMXFP8Weight.from_checkpoint(w.blocks, w.scales)
    assert torch.equal(default.project(x.detach(), cu), nearest)
    (dx,) = torch.autograd.grad(y, x, x.detach())
    assert torch.equal(dx, nearest)
