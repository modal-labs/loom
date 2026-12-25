from __future__ import annotations

import pytest
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from loom.block_scaled_tensor import BlockScaledTensor
from loom.engine import _deterministic_training
from loom.layers.adapter_routing import AdapterRouting, use_adapter_routing
from loom.layers.gated_mlp import gated_mlp
from loom.layers.linear import Linear, LoRALinear, trainable_bf16_weight
from loom.numerics import DType


def test_replay_respects_down_projection_hooks_and_precision() -> None:
    down = Linear(16, 8, dtype=torch.bfloat16)
    assert trainable_bf16_weight(down) is down.weight
    with down.register_forward_hook(lambda module, args, out: out):
        assert trainable_bf16_weight(down) is None
    assert trainable_bf16_weight(down.requires_grad_(False)) is None
    assert trainable_bf16_weight(Linear(16, 8, dtype=torch.float32)) is None


def _projection(k: int, n: int, fmt: DType | None) -> nn.Linear:
    base = Linear(k, n, device="cuda", dtype=torch.bfloat16, weight_format=fmt)
    if isinstance(base.weight, BlockScaledTensor):
        base.weight.blocks.copy_(torch.randn(n, k, device="cuda"))
        base.weight.scales.fill_(122 if fmt == DType.MXFP8 else 0.04)
    return base


_MXFP8 = pytest.param(DType.MXFP8, marks=pytest.mark.gpu(sm=(100, 103)))


@pytest.mark.gpu(sm_min=90)
@pytest.mark.parametrize(
    "ranks,sizes,fmt",
    [
        pytest.param((), (), None, id="full"),
        pytest.param((32,), (), None, id="lora"),
        pytest.param((32,), (), DType.FP8_BLOCK, id="lora-fp8"),
        pytest.param((0, 8, 32), (137,), None, id="one-local"),
        pytest.param((0, 8, 32), (93, 44), None, id="mixed"),
        pytest.param((0, 8, 32), (44, 23, 70), None, id="mixed-disabled"),
        pytest.param(
            (0, 8, 32), (44, 23, 70), DType.FP8_BLOCK, id="mixed-disabled-fp8"
        ),
        pytest.param(
            (0, 8, 32),
            (44, 23, 70),
            DType.MXFP8,
            marks=pytest.mark.gpu(sm=(100, 103)),
            id="mixed-disabled-mxfp8",
        ),
    ],
)
def test_dense_swiglu_replay(
    ranks: tuple[int, ...], sizes: tuple[int, ...], fmt: DType | None
) -> None:
    """Check saved activations and gradients for full tuning and LoRA."""
    torch.manual_seed(29)
    width, inner, rows = 128, 256 if fmt else 288, 137
    routing = None
    if sizes:
        # CP can see just the last adapter, or a mix of different ranks.
        ids = torch.cat(
            [
                torch.full((n,), i, device="cuda")
                for i, n in enumerate(sizes, len(ranks) - len(sizes))
            ]
        )
        routing = AdapterRouting.from_tokens(ids, ids, len(ranks))

    def projection(k: int, n: int) -> nn.Linear | LoRALinear:
        base = _projection(k, n, fmt)
        if not ranks:
            return base
        layer = LoRALinear(base.requires_grad_(False), rank=32, num_adapters=len(ranks))
        for slot, rank in enumerate(ranks):
            factors = layer.adapter_for_slot(slot)
            factors.rank = rank
            nn.init.normal_(factors.lora_B.weight, std=0.05)
        return layer

    gate, up = projection(width, inner), projection(width, inner)
    down = projection(inner, width)
    x = torch.randn(
        1, rows, width, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    dy = torch.randn_like(x)
    params = (
        x,
        *(p for p in nn.ModuleList([gate, up, down]).parameters() if p.requires_grad),
    )
    with use_adapter_routing(routing):
        # Match the fused SwiGLU's single rounding before the down projection.
        expected = down((F.silu(gate(x).float()) * up(x)).to(x.dtype))
    grads = torch.autograd.grad(expected, params, dy, allow_unused=True)
    saved = []

    def record(value: Tensor) -> Tensor:
        saved.append((value.shape[-2:], value.dtype))
        return value

    for dtype in (DType.BF16, DType.MXFP8):
        saved.clear()
        with (
            use_adapter_routing(routing),
            torch.autograd.graph.saved_tensors_hooks(record, lambda x: x),
        ):
            out = gated_mlp(x, gate, up, down, save_preactivation=dtype)
        if dtype == DType.MXFP8:
            assert ((rows, 2 * inner), torch.float8_e4m3fn) in saved
            assert ((rows, inner // 16), torch.uint8) in saved
        assert saved.count(((rows, inner), torch.bfloat16)) == (
            2 if dtype == DType.BF16 else 0
        )
        # A saved view of any span would retain the whole wide activation.
        assert not any(((n, inner), torch.bfloat16) in saved for n in sizes if n < rows)
        assert (out - expected).float().norm() < 0.01 * expected.float().norm()
        actual = torch.autograd.grad(out, params, dy, allow_unused=True)
        tolerance = 0.015 if dtype == DType.BF16 else 0.065
        for got, ref in zip(actual, grads, strict=True):
            if ref is None:
                assert got is None
            else:
                assert got is not None
                assert (got - ref).float().norm() < tolerance * ref.float().norm()


@pytest.mark.gpu(sm_min=90)
@pytest.mark.parametrize("fmt", [None, DType.FP8_BLOCK, _MXFP8])
@_deterministic_training()
def test_grouped_mlp_matches_single_adapter(fmt: DType | None) -> None:
    """Grouping changes how projections launch, including the replayed down-A adjoint."""
    torch.manual_seed(43)
    widths = (37, 113, 26, 4158, 48, 79, 12, 63)
    ids = torch.cat(
        [torch.full((width,), i, device="cuda") for i, width in enumerate(widths)]
    )
    target = 3
    span = slice(sum(widths[:target]), sum(widths[: target + 1]))

    def projection(k: int, n: int) -> LoRALinear:
        base = _projection(k, n, fmt)
        layer = LoRALinear(
            base.requires_grad_(False),
            rank=8,
            num_adapters=len(widths),
            slot_ranks=(8, 8, 8, 8, 16, 8, 8, 8),
        )
        for i in range(len(widths)):
            nn.init.normal_(layer.adapter_for_slot(i).lora_B.weight, std=0.05)
        return layer

    gate, up, down = projection(512, 1024), projection(512, 1024), projection(1024, 512)
    params = tuple(
        p
        for layer in (gate, up, down)
        for p in layer.adapter_for_slot(target).active_weights()
    )
    x = torch.randn(ids.numel(), 512, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn_like(x)

    def run(part: slice) -> tuple[Tensor, ...]:
        slots = ids[part]
        rows = x[part].requires_grad_()
        with use_adapter_routing(AdapterRouting.from_tokens(slots, slots, len(widths))):
            out = gated_mlp(rows, gate, up, down, save_preactivation=DType.MXFP8)
        return out, *torch.autograd.grad(out, (rows, *params), dy[part])

    expected = run(span)
    for ranks in ((8,) * len(widths), (3, 8, 0, 8, 16, 5, 8, 8)):
        for layer in (gate, up, down):
            for i, rank in enumerate(ranks):
                layer.adapter_for_slot(i).rank = rank
        full = run(slice(None))
        torch.testing.assert_close(run(slice(None)), full, rtol=0, atol=0)
        torch.testing.assert_close(full[0][span], expected[0], rtol=0, atol=0)
        for got, ref in zip((full[1][span], *full[2:]), expected[1:], strict=True):
            assert (got - ref).float().norm() < 0.01 * ref.float().norm()
