from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F

from loom.kernels.attention.relative.attention_test import reference_attention

from .attention import Attention, Sequence, normalize_projections
from .checkpoint import PRESETS, Inkling2Config


@pytest.mark.gpu(sm_min=90)
@pytest.mark.parametrize("local", [True, False])
def test_packed_attention_matches_independent_documents(local: bool) -> None:
    """Reset the convolution, attention, relative logits and log scale together."""
    torch.manual_seed(9)
    config = Inkling2Config(
        hidden_size=16,
        num_hidden_layers=6,
        num_attention_heads=6,
        num_key_value_heads=2,
        intermediate_size=16,
        n_routed_experts=8,
        log_scaling_n_floor=3,
        rel_extent=4,
        sliding_window_size=3,
        qk_l2_clip_threshold=1.2,
        rel_l2_clip_threshold=0.9,
    )
    layer = Attention(config, local=local).cuda()
    layer.q_l2_clip.requires_grad_(False)
    layer.rel_l2_clip.requires_grad_(False)
    widths = (8, 2, 5)
    picks = [torch.arange(n, device="cuda")[None] for n in widths]
    inputs = tuple(
        torch.randn(
            1, sum(widths), config.hidden_size, device="cuda", requires_grad=True
        )
        for _ in range(3)
    )
    variables = (*inputs, *(p for p in layer.parameters() if p.requires_grad))
    with reference_attention():
        offsets = torch.cat(picks, dim=1)
        packed = layer(*inputs, Sequence(offsets + 7, offsets))
        if not local:
            assert not torch.equal(packed, layer(*inputs, Sequence(offsets, offsets)))
        outputs = [
            layer(*xyz, Sequence(pos + 7, pos))
            for xyz, pos in zip(
                zip(*(x.split(widths, 1) for x in inputs), strict=True),
                picks,
                strict=True,
            )
        ]
        expected = torch.cat(outputs, dim=1)
        torch.testing.assert_close(packed, expected)
        grad = torch.randn_like(packed)
        torch.testing.assert_close(
            torch.autograd.grad(packed, variables, grad),
            torch.autograd.grad(expected, variables, grad),
        )


@pytest.mark.gpu(sm_min=90)
@pytest.mark.parametrize("local", [True, False])
def test_projection_normalization(local: bool) -> None:
    config = PRESETS["inkling-2-small"].config
    torch.manual_seed(4)

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

    inputs = tuple(
        (rand(1, 257, width) * 2).requires_grad_() for width in (6144, 1024, 1024, 768)
    )
    q_gain, r_gain = rand(48, 128), rand(48, 16)
    positions = None if local else torch.arange(257, device="cuda")[None] + 10000
    packed = normalize_projections(*inputs, q_gain, r_gain, positions, config)

    # Inductor changed the 16-wide relative clip reduction for row 162
    # when it was decoded alone. Exercise the actual singleton shape.
    row = slice(162, 163)
    with torch.no_grad():
        single = normalize_projections(
            *(x[:, row] for x in inputs),
            q_gain,
            r_gain,
            None if positions is None else positions[:, row],
            config,
        )
    for x, y in zip(packed, single, strict=True):
        assert torch.equal(x[:, row].view(torch.int16), y.view(torch.int16))

    def clip(x: torch.Tensor, limit: float) -> torch.Tensor:
        norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
        return (x * (limit / (norm + 1e-6)).clamp_max(1)).bfloat16()

    q, k, v, r = (x.view_as(y).float() for x, y in zip(inputs, packed, strict=True))
    q = clip(q * q_gain, config.qk_l2_clip_threshold)
    k = clip(k, config.qk_l2_clip_threshold)
    v = F.rms_norm(v, (config.head_dim,), eps=config.rms_norm_eps).bfloat16()
    r = clip(r * r_gain, config.rel_l2_clip_threshold)
    if positions is not None:
        ratio = (positions + 1).float() / config.log_scaling_n_floor
        tau = (1 + config.log_scaling_alpha * ratio.clamp_min(1).log())[..., None, None]
        q, r = (q * tau).bfloat16(), (r * tau).bfloat16()
    ref = (q, k, v, r)
    dy = tuple(torch.randn_like(x) for x in packed)
    for x, y in zip(
        (*packed, *torch.autograd.grad(packed, inputs, dy)),
        (*ref, *torch.autograd.grad(ref, inputs, dy)),
        strict=True,
    ):
        assert (x.float() - y.float()).norm() < 0.001 * y.float().norm()


@pytest.mark.gpu(sm_min=90)
def test_sink_gate_gradients() -> None:
    from loom.kernels.attention.gated import gated_attention

    torch.manual_seed(31)
    shape = (1, 131, 3)
    x = torch.randn(
        *shape, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    gate = torch.randn_like(x.flatten(-2), requires_grad=True)
    lse = torch.randn(*shape, device="cuda", requires_grad=True)
    sink = torch.randn_like(lse, dtype=x.dtype, requires_grad=True)
    inputs = x, lse, sink, gate
    actual = gated_attention(*inputs)
    mass = (lse - sink.float()).sigmoid()
    expected = (
        (x.float() * mass[..., None]).flatten(-2) * gate.float().sigmoid()
    ).bfloat16()
    dy = torch.randn_like(actual)
    for result, ref in zip(
        (actual, *torch.autograd.grad(actual, inputs, dy)),
        (expected, *torch.autograd.grad(expected, inputs, dy)),
        strict=True,
    ):
        assert (result.float() - ref.float()).norm() <= 0.001 * ref.float().norm()
