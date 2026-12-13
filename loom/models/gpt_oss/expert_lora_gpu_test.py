"""B300 packed-expert LoRA backward against ordinary per-expert PyTorch autograd."""

from __future__ import annotations

from copy import deepcopy

import pytest
import torch

from loom._testing import small_gpt_oss_config
from loom.numerics import DType


@pytest.mark.gpu(sm_min=90)
@pytest.mark.parametrize(("rank", "tiles"), [(8, False), (5, True)])
def test_packed_fused_expert_lora_backward(rank: int, tiles: bool) -> None:
    from loom.kernels.moe.mxfp4_mlp import fused_forward, tile_fused_forward
    from loom.models.gpt_oss.experts import attach_expert_lora

    from .expert_lora_test import reference_forward
    from .packed_test import make_packed

    if not tiles and not hasattr(torch.nn.functional, "grouped_mm"):
        pytest.skip("the native grouped GEMM path requires Torch grouped_mm")
    packed_forward = tile_fused_forward if tiles else fused_forward
    torch.manual_seed(842)
    config = small_gpt_oss_config()
    config.hidden_size, config.intermediate_size = 128, 96
    bank = make_packed(config).to("cuda")
    attach_expert_lora(bank, rank)
    with torch.no_grad():
        for p in bank.expert_lora.parameters():
            p.normal_(std=0.065)
    reference = deepcopy(bank)
    bank.save_preactivation = DType.BF16

    # Expert 0 is always routed, expert 2 is empty, and token-local expert order varies.
    rows = 73
    indices = torch.tensor(
        [[0, 1] if i % 5 == 0 else [3, 0] for i in range(rows)], device="cuda"
    )
    gates = torch.randn(rows, 2, device="cuda").softmax(-1).to(torch.bfloat16)
    states = torch.randn(rows, 128, device="cuda", dtype=torch.bfloat16) * 0.35
    # Strided signed cotangent, including masked contributions.
    upstream = torch.randn(128, rows, device="cuda", dtype=torch.bfloat16).T
    upstream[::11, :] = 0
    runs = []
    for model, forward in ((reference, reference_forward), (bank, packed_forward)):
        x = states.detach().clone().requires_grad_()
        w = gates.detach().clone().requires_grad_()
        y = forward(model, x, indices, w)
        if model is bank:
            # The checkpointed activation owns the third projection (down A).
            assert y.grad_fn is not None
            pending, seen = [y.grad_fn], set()
            while pending:
                node = pending.pop()
                if node not in seen:
                    seen.add(node)
                    pending.extend(n for n, _ in node.next_functions if n is not None)
            grouped_nodes = sum(
                type(n).__name__ == "_GroupedLinearBackward" for n in seen
            )
            assert grouped_nodes == 2
            assert any(
                type(n).__name__ == "_CheckpointedActivationBackward" for n in seen
            )
        y.backward(upstream)
        assert x.grad is not None and w.grad is not None
        values = {
            "output": y.detach(),
            "hidden_gradient": x.grad,
            "routing_gradient": w.grad,
        }
        for name, p in model.expert_lora.named_parameters():
            assert p.grad is not None, name
            assert p.dtype == p.grad.dtype == torch.float32
            assert p.grad.norm().item() > 0, name
            if name in {"gate_B", "up_B", "down_A"}:
                assert (p.grad[2] == 0).all(), name
            values[name] = p.grad
        assert all(
            p.grad is None
            for name, p in model.named_parameters()
            if not p.requires_grad
        )
        runs.append(values)
    expected, actual = runs
    for name in expected:
        a, b = expected[name].float(), actual[name].float()
        error = (b - a).norm() / a.norm()
        assert error < 0.03, (name, error.item())
