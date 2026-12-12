"""Check merged expert weights, both GEMM directions and shared LoRA gradients."""

import pytest
import torch


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="Blackwell MXFP8 weight packing",
)


def test_rowwise_weight_and_adjoint_match_separate_casts():
    from loom.kernels.inkling_dequant_cuda import cast_mxfp8_rows
    from loom.kernels.mxfp8_training import _weight_parts

    torch.manual_seed(18)
    w = torch.randn(2, 128, 384, device="cuda", dtype=torch.bfloat16)
    w[:, 4, :] = 0
    w[:, :, 7] *= 100
    q, sf, qt, st = _weight_parts(w, adjoint=True, tiled=False)
    for raw, codes, scales in ((w, q, sf), (w.mT, qt, st)):
        experts, n, k = raw.shape
        bounds = torch.tensor([0, experts * n], dtype=torch.int32, device=w.device)
        rc, rs = cast_mxfp8_rows(raw.contiguous().view(-1, k), bounds)
        assert torch.equal(codes.view(torch.uint8), rc.view_as(codes).view(torch.uint8))
        assert torch.equal(scales, rs.view_as(scales).view(torch.uint8))


@pytest.mark.parametrize(
    "precision,limit,trainable",
    [
        ("mxfp8", 0.13, "all"),
        *(("bf16", 0.02, group) for group in ("all", "states", "gate", "down")),
    ],
)
def test_prepared_shared_factors_across_chunks(precision, limit, trainable):
    pytest.importorskip("quack")
    from loom.kernels.merged_moe import prepare_merged
    from loom.layers.moe import routed_moe

    torch.manual_seed(712)
    e, h, i, r = 3, 256, 128, 16
    device = torch.device("cuda", torch.cuda.current_device())

    shapes = ((r, h), (e, i, r), (r, h), (e, i, r), (e, r, i), (h, r))
    factors = tuple(
        (0.05 * torch.randn(shape, device=device)).requires_grad_(
            trainable in ("all", "gate" if n < 4 else "down")
        )
        for n, shape in enumerate(shapes)
    )
    banks = tuple(
        torch.randn(*s, device=device, dtype=torch.bfloat16) * s[-1] ** -0.5
        for s in ((e, 2 * i, h), (e, h, i))
    )
    x = torch.randn(
        67,
        h,
        device=device,
        dtype=torch.bfloat16,
        requires_grad=trainable in ("all", "states"),
    )
    dy = torch.randn_like(x)
    # One empty expert, differing per-chunk sizes, and nonzero route gradients.
    ids = torch.randint(0, 2, (x.size(0), 1), device=device)
    scores = torch.rand(x.size(0), 1, device=device, requires_grad=True)
    leaves = tuple(t for t in (x, scores, *factors) if t.requires_grad)
    baseline = routed_moe(x, ids, scores, *banks, lora=factors, backend="torch")
    expected = torch.autograd.grad(baseline, leaves, dy)
    local = prepare_merged(
        *banks, factors=factors, precision=precision, stream=torch.cuda.Stream(device)
    )
    outputs = [
        routed_moe(xx, ii, ss, *banks, local_mlp=local)
        for xx, ii, ss in zip(
            x.tensor_split(2), ids.tensor_split(2), scores.tensor_split(2), strict=True
        )
    ]
    y = torch.cat(outputs)
    actual = torch.autograd.grad(y, leaves, dy)
    for v, ref in zip((y, *actual), (baseline, *expected), strict=True):
        assert (v.float() - ref.float()).norm() <= limit * ref.float().norm()
    if trainable == "all":
        assert actual[3][2].count_nonzero() == 0
