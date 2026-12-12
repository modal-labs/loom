"""B300 packed-expert LoRA backward against ordinary per-expert PyTorch autograd."""

from copy import deepcopy

import pytest
import torch


def compare_fused_expert_lora(rank: int) -> dict[str, object]:
    from loom.kernels.mxfp4_moe import fused_forward
    from loom.models.gpt_oss.experts import attach_expert_lora

    from .expert_lora_test import reference_forward
    from .packed_test import make_packed, tiny_config

    torch.manual_seed(842)
    config = tiny_config()
    config.hidden_size, config.intermediate_size = 128, 96
    bank = make_packed(config).to("cuda")
    attach_expert_lora(bank, rank)
    with torch.no_grad():
        for p in bank.expert_lora.parameters():
            p.normal_(std=0.065)
    reference = deepcopy(bank)

    # Expert 0 is always routed, expert 2 is empty, and token-local expert order varies.
    rows = 73
    indices = torch.tensor(
        [[0, 1] if i % 5 == 0 else [3, 0] for i in range(rows)], device="cuda"
    )
    selected = torch.randn(rows, 2, device="cuda").softmax(-1).to(torch.bfloat16)
    gates = selected.new_zeros(rows, 4).scatter_(1, indices, selected)
    states = torch.randn(1, rows, 128, device="cuda", dtype=torch.bfloat16) * 0.35
    # Strided signed cotangent, including masked contributions.
    upstream = torch.randn(128, rows, device="cuda", dtype=torch.bfloat16).T.unsqueeze(
        0
    )
    upstream[:, ::11, :] = 0
    runs = []
    for model, forward in ((reference, reference_forward), (bank, fused_forward)):
        x = states.detach().clone().requires_grad_()
        w = gates.detach().clone().requires_grad_()
        y = forward(model, x, indices, w)
        if model is bank:
            # The packed base also has its own grouped GEMMs. Verify all three
            # trainable expert-local projections specifically used the CUDA path.
            pending, seen = [y.grad_fn], set()
            while pending:
                node = pending.pop()
                if node not in seen:
                    seen.add(node)
                    pending.extend(n for n, _ in node.next_functions if n is not None)
            grouped_nodes = sum(
                type(n).__name__ == "_GroupedLinearBackward" for n in seen
            )
            assert grouped_nodes == 3
        y.backward(upstream)
        values = {
            "output": y.detach(),
            "hidden_gradient": x.grad,
            "routing_gradient": w.grad,
        }
        for name, p in model.expert_lora.named_parameters():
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
        assert (w.grad.masked_select(gates == 0) == 0).all()
        runs.append(values)
    expected, actual = runs
    errors = {}
    for name in expected:
        a, b = expected[name].float(), actual[name].float()
        errors[name] = ((b - a).norm() / a.norm()).item()
        assert errors[name] < 0.03, (name, errors[name])
    return {
        "rank": rank,
        "rows": rows,
        "grouped_adapter_projections": grouped_nodes,
        "routing_counts": indices.flatten().bincount(minlength=4).tolist(),
        "relative_l2_errors": errors,
    }


@pytest.mark.parametrize("rank", [8, 5])
def test_packed_fused_expert_lora_backward(rank: int) -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("BF16 grouped GEMMs require Hopper or Blackwell CUDA")
    if not hasattr(torch.nn.functional, "grouped_mm"):
        pytest.skip("the native grouped GEMM path requires Torch grouped_mm")
    compare_fused_expert_lora(rank)
