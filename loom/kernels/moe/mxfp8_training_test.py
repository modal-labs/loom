"""Compare native F/dX/dW against independently rounded MXFP8 operands."""

from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F

pytestmark = pytest.mark.gpu(sm=(100, 103), shared=True)


def rounded(x: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """Dense FP32 oracle with per-block E8M0 scales and nearest-even E4M3."""
    m, k = x.shape
    if not m:
        return x.float()
    padded = F.pad(x.float(), (0, -k % cols, 0, -m % rows))
    blocks = padded.reshape(padded.size(0) // rows, rows, padded.size(1) // cols, cols)
    amax = blocks.abs().amax((1, 3), keepdim=True)
    mantissa, exponent = torch.frexp(amax)
    e = (exponent - 9 + (mantissa > 464 / 512)).clamp(-127, 127)
    scale = torch.where(amax > 0, torch.exp2(e.float()), 1)
    return (
        (blocks / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale
    ).reshape_as(padded)[:m, :k]


@pytest.mark.parametrize(
    "requires_x,requires_w,dtype",
    [
        (True, True, torch.float32),
        (True, True, torch.bfloat16),
        (False, True, torch.float32),
        (True, False, torch.float32),
    ],
)
def test_projection_matches_quantized_operands(
    requires_x: bool, requires_w: bool, dtype: torch.dtype
) -> None:
    from loom.kernels.moe.mxfp8_training import MXFP8TrainingWeight

    pytest.importorskip("quack")
    torch.manual_seed(18)
    n, k = 160, 96
    counts = [0, 1, 31, 32, 33, 97, 0]
    cu = torch.tensor([0, *counts], dtype=torch.int32, device="cuda").cumsum(
        0, dtype=torch.int32
    )
    # Include high- and low-amplitude neighbors across expert boundaries.
    x = torch.randn(sum(counts), k, device="cuda", dtype=torch.bfloat16)
    x[::7] *= 16
    x.requires_grad_(requires_x)
    w = (
        torch.randn(len(counts), k, n, device="cuda", dtype=dtype)
        .mT.detach()
        .requires_grad_(requires_w)
    )
    dy = torch.randn(sum(counts), n, device="cuda", dtype=torch.bfloat16)
    bank = MXFP8TrainingWeight(w)
    y = bank.project(x, cu)
    leaves = [t for t in (x, w) if t.requires_grad]
    actual = torch.autograd.grad(y, leaves, dy)
    refs = []
    refy = []
    refdx = []
    refdw = []
    # The reference multiplies dequantized E4M3 values. Their three fraction
    # bits remain exactly representable even if the FP32 GEMM uses TF32.
    for xe, ge, we in zip(
        x.detach().split(counts), dy.split(counts), w.detach(), strict=True
    ):
        qw = rounded(we, 32, 32)
        refy.append((rounded(xe, 1, 32) @ qw.T).bfloat16())
        refdx.append((rounded(ge, 1, 32) @ qw).bfloat16())
        refdw.append(rounded(ge, 32, 1).T @ rounded(xe, 32, 1))
    wanted = torch.cat(refy)
    if requires_x:
        refs.append(torch.cat(refdx))
    if requires_w:
        refs.append(torch.stack(refdw).to(dtype))
    for got, want in zip([y, *actual], [wanted, *refs], strict=True):
        assert got.dtype == want.dtype
        delta = (got.float() - want.float()).norm() / want.float().norm()
        assert delta < (1e-3 if got.dtype == torch.bfloat16 else 3e-5), delta.item()
    if requires_w:
        assert (
            actual[-1][0].count_nonzero() == 0 and actual[-1][-1].count_nonzero() == 0
        )


def test_stochastic_gradient_casts_replay_independently() -> None:
    from loom.kernels.moe.mxfp8_training import MXFP8TrainingWeight
    from loom.kernels.rounding_rng import SeedGenerator

    # Identity weights and inputs expose the two dY casts directly in dX and dW.
    x = torch.eye(128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = x.detach().repeat(2, 1, 1).requires_grad_()
    cu = torch.tensor([0, 0, len(x)], device=x.device, dtype=torch.int32)
    rng = SeedGenerator(43, x.device)
    state = rng.state_dict()
    y = MXFP8TrainingWeight(w, grad_rng=rng).project(x, cu)
    assert rng.state_dict() == state
    # RNE rounds 456 to 448. SR needs a larger scale to also represent 480.
    dy = torch.full_like(x, 456.0)

    def gradients() -> tuple[torch.Tensor, torch.Tensor]:
        dx, dw = torch.autograd.grad(y, (x, w), dy, retain_graph=True)
        assert dw[0].count_nonzero() == 0
        return dx, dw[1].T

    first = gradients()
    second = gradients()
    rng.load_state_dict(state)
    assert not torch.equal(*first)
    for a, b, replay in zip(first, second, gradients(), strict=True):
        assert torch.equal(a, replay) and not torch.equal(a, b)
        assert torch.all((a == 448) | (a == 480))
        assert (a == 480).float().mean().item() == pytest.approx(0.25, abs=0.015)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_empty_master_gradient_and_updates(dtype: torch.dtype) -> None:
    from loom.kernels.moe.mxfp8_training import MXFP8TrainingWeight

    pytest.importorskip("quack")
    w = torch.ones(2, 64, 64, device="cuda", dtype=dtype, requires_grad=True)
    bank = MXFP8TrainingWeight(w)
    x = torch.empty(0, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    cu = torch.zeros(3, device=x.device, dtype=torch.int32)
    y = bank.project(x, cu)
    gx, gw = torch.autograd.grad(y.sum(), (x, w))
    assert gx.shape == x.shape and gw.shape == w.shape and gw.dtype == w.dtype
    assert gw.count_nonzero() == 0
    # Reuse the descriptor over an optimizer mutation of its master.
    x = torch.ones(12, 64, device=w.device, dtype=torch.bfloat16)
    cu = torch.tensor([0, 0, 12], device=w.device, dtype=torch.int32)
    y = bank.project(x, cu)
    with torch.no_grad():
        w.mul_(2)
    torch.testing.assert_close(bank.project(x, cu), 2 * y, rtol=0, atol=0)


def test_weight_reuses_codes_and_tile_scale_in_both_orientations() -> None:
    from loom.kernels.moe.mxfp8_training import _weight_parts

    torch.manual_seed(94)
    w = torch.randn(2, 128, 192, device="cuda")
    w[0, 0, 0], w[0, 0, 32] = 464, -465  # Last RNE midpoint and next scale.
    q, s, qt, st = _weight_parts(w, True)
    assert qt is not None and st is not None
    assert torch.equal(q.view(torch.uint8).mT, qt.view(torch.uint8))
    n, k = w.shape[1:]

    # Undo the 128x4 scale-atom swizzle, checking each expanded row.
    def undo(sf: torch.Tensor, height: int, width: int) -> torch.Tensor:
        return sf.permute(0, 3, 2, 1, 4).reshape(sf.size(0) * 128, sf.size(1) * 4)[
            :height, : width // 32
        ]

    for e in range(2):
        f = undo(s[e], n, k)
        t = undo(st[e], k, n)
        decoded = q[e].float() * f.view(torch.float8_e8m0fnu).float().repeat_interleave(
            32, dim=1
        )
        torch.testing.assert_close(decoded, rounded(w[e], 32, 32), rtol=0, atol=0)
        assert torch.equal(f, f[::32].repeat_interleave(32, dim=0))
        assert torch.equal(t, f[::32].T.repeat_interleave(32, dim=0))


def test_frozen_master_saves_only_weight_transpose_and_offsets() -> None:
    from loom.kernels.moe.mxfp8_training import MXFP8TrainingWeight

    pytest.importorskip("quack")
    x = torch.randn(17, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    cu = torch.tensor([0, 3, 17], device=x.device, dtype=torch.int32)
    w = torch.randn(2, 96, 128, device=x.device)
    saved = []

    def pack(tensor: torch.Tensor) -> torch.Tensor:
        saved.append(tensor)
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        MXFP8TrainingWeight(w).project(x, cu).sum().backward()
    assert x.grad is not None and w.grad is None
    assert [t.dtype for t in saved] == [torch.int32, torch.float8_e4m3fn, torch.uint8]
    assert saved[1].shape == (2, 128, 96)


def test_public_routed_layer_master_and_lora_grads() -> None:
    from loom.kernels.moe.mxfp8_training import MXFP8TrainingWeight

    pytest.importorskip("quack")
    from loom.layers import build_moe_plan, run_moe

    torch.manual_seed(29)
    e, n, k, r = 3, 128, 96, 8

    def rand(*shape: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return (torch.randn(*shape, device="cuda", dtype=dtype) * 0.1).requires_grad_()

    gate, down = (
        MXFP8TrainingWeight(rand(e, 2 * n, k)),
        MXFP8TrainingWeight(rand(e, k, n)),
    )
    lora = tuple(
        rand(*s) for s in [(r, k), (e, n, r), (r, k), (e, n, r), (e, r, n), (k, r)]
    )
    x = rand(71, k, dtype=torch.bfloat16)
    ids = torch.tensor([[0, 2], [2, 0]], device=x.device).repeat(36, 1)[:71]
    scores = rand(71, 2)
    plan = build_moe_plan(x.device, backend="cute")
    y = run_moe(plan, x, ids, scores, gate, down, lora=lora)
    grads = torch.autograd.grad(
        y, (x, scores, gate.master, down.master, *lora), torch.randn_like(y)
    )
    for g in grads:
        assert g.isfinite().all() and g.count_nonzero() > 0
    assert all(g.dtype == torch.float32 for g in grads[1:])
    assert grads[2][1].count_nonzero() == 0 and grads[3][1].count_nonzero() == 0


def test_rowwise_weight_and_adjoint_match_separate_casts() -> None:
    from loom.kernels.moe.inkling_dequant_cuda import cast_mxfp8_rows
    from loom.kernels.moe.mxfp8_training import _weight_parts

    torch.manual_seed(18)
    w = torch.randn(2, 128, 384, device="cuda", dtype=torch.bfloat16)
    w[:, 4, :] = 0
    w[:, :, 7] *= 100
    q, sf, qt, st = _weight_parts(w, adjoint=True, tiled=False)
    assert qt is not None and st is not None
    for raw, codes, scales in ((w, q, sf), (w.mT, qt, st)):
        experts, n, k = raw.shape
        bounds = torch.tensor([0, experts * n], dtype=torch.int32, device=w.device)
        rc, rs = cast_mxfp8_rows(raw.contiguous().view(-1, k), bounds)
        assert torch.equal(codes.view(torch.uint8), rc.view_as(codes).view(torch.uint8))
        assert torch.equal(scales, rs.view_as(scales).view(torch.uint8))
