from __future__ import annotations

import pytest
import torch

from loom.numerics import DType

pytestmark = pytest.mark.gpu(sm=(100, 103))


@pytest.mark.parametrize("n,k", [(32, 32), (160, 224), (256, 384)])
def test_requantized_nvfp4_adjoint_matches_cached_bytes(n: int, k: int) -> None:
    from loom.kernels.moe.blockscaled import _weight_operand
    from loom.kernels.moe.inkling_quant import InklingPackedWeight
    from loom.kernels.moe.nvfp4_weight_cast import requantize_nvfp4_adjoint

    gen = torch.Generator(device="cuda").manual_seed(6583)
    values = torch.randint(
        256, (3, n, k // 2), generator=gen, device="cuda", dtype=torch.uint8
    )
    # Include zero scale groups, both signed zeros and very different expert scales.
    scales = torch.randint(
        127, (3, n, k // 16), generator=gen, device="cuda", dtype=torch.uint8
    ).view(torch.float8_e4m3fn)
    outer = torch.tensor([0.0, 0.000341, 2.75], device="cuda")
    bank = InklingPackedWeight(DType.NVFP4, values, scales, outer)
    cached = _weight_operand(
        InklingPackedWeight.quantize(bank.dequantize().mT, DType.MXFP8)
    )
    actual = requantize_nvfp4_adjoint(_weight_operand(bank), outer)
    assert actual.shape == cached.shape
    assert actual.qdata.stride() == cached.qdata.stride()
    assert torch.equal(actual.qdata.view(torch.uint8), cached.qdata.view(torch.uint8))
    assert torch.equal(actual.scale.view(torch.uint8), cached.scale.view(torch.uint8))
    # Both nibbles must preserve E2M1 negative zero through the E4M3 conversion.
    codes = torch.stack((values & 15, values >> 4), dim=-1).flatten(-2)
    assert (actual.qdata.view(torch.uint8)[codes == 8] == 0x80).all()


def test_weight_stochastic_rounding_replay_and_probability() -> None:
    from quack.blockscaled.quantize import unpack_scale_blocked_to_2d

    from loom.kernels.moe.blockscaled import _weight_operand
    from loom.kernels.moe.inkling_quant import InklingPackedWeight
    from loom.kernels.moe.nvfp4_weight_cast import requantize_nvfp4_adjoint
    from loom.kernels.rounding_rng import SeedGenerator

    n, k = 64, 4096
    values = torch.full((1, n, k // 2), 0x22, dtype=torch.uint8, device="cuda")
    values[:, 1::2] = 0xAA
    scales = torch.ones((1, n, k // 16), device="cuda").to(torch.float8_e4m3fn)
    # This value is off the BF16 grid: using BF16 decoded weights before SR
    # would give the wrong upper-neighbor frequency (0.5625 instead of 0.536).
    outer = torch.tensor([1.067], device="cuda")
    bank = _weight_operand(InklingPackedWeight(DType.NVFP4, values, scales, outer))
    rng = SeedGenerator(0xA987654398765432, device="cuda")
    rng.reserve_rounding(16 * (2**33 + 13))
    before = rng.state_dict()
    first = requantize_nvfp4_adjoint(bank, outer, rounding=rng.reserve_rounding(k * n))
    second = requantize_nvfp4_adjoint(bank, outer, rounding=rng.reserve_rounding(k * n))
    assert not torch.equal(
        first.qdata.view(torch.uint8), second.qdata.view(torch.uint8)
    )
    rng.load_state_dict(before)
    replay = requantize_nvfp4_adjoint(bank, outer, rounding=rng.reserve_rounding(k * n))
    assert torch.equal(first.qdata.view(torch.uint8), replay.qdata.view(torch.uint8))
    assert torch.equal(first.scale.view(torch.uint8), replay.scale.view(torch.uint8))
    exp = unpack_scale_blocked_to_2d(first.scale.view(torch.uint8), k, n // 32)
    assert (exp == 119).all()
    z = first.qdata.mT.float() / 256
    assert (z[:, :, ::2] > 0).all() and (z[:, :, 1::2] < 0).all()
    for magnitudes in (z[:, :, ::2], z[:, :, 1::2].abs()):
        assert ((magnitudes == 1.0) | (magnitudes == 1.125)).all()
        assert (magnitudes == 1.125).float().mean().item() == pytest.approx(
            0.536, abs=0.007
        )


def test_stochastic_adjoint_uses_covering_scale_and_replays_in_cuda_graph() -> None:
    from quack.blockscaled.quantize import unpack_scale_blocked_to_2d

    from loom.kernels.moe.blockscaled import _weight_operand
    from loom.kernels.moe.inkling_quant import InklingPackedWeight
    from loom.kernels.moe.nvfp4_weight_cast import requantize_nvfp4_adjoint
    from loom.kernels.rounding_rng import SeedGenerator

    n, k = 64, 128
    values = torch.full((1, n, k // 2), 0x22, device="cuda", dtype=torch.uint8)
    scales = torch.ones((1, n, k // 16), device="cuda").to(torch.float8_e4m3fn)
    outer = torch.tensor([456.0], device="cuda")
    bank = _weight_operand(InklingPackedWeight(DType.NVFP4, values, scales, outer))
    rng = SeedGenerator(47321, device="cuda")
    count = k * n
    nearest = requantize_nvfp4_adjoint(bank, outer)
    assert (nearest.qdata.float() == 448).all()
    assert (
        unpack_scale_blocked_to_2d(nearest.scale.view(torch.uint8), k, n // 32) == 127
    ).all()
    state = rng.state_dict()
    reference = requantize_nvfp4_adjoint(
        bank, outer, rounding=rng.reserve_rounding(count)
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = requantize_nvfp4_adjoint(
            bank, outer, rounding=rng.reserve_rounding(count)
        )
    rng.load_state_dict(state)
    graph.replay()
    assert torch.equal(
        replay.qdata.view(torch.uint8), reference.qdata.view(torch.uint8)
    )
    assert (
        unpack_scale_blocked_to_2d(replay.scale.view(torch.uint8), k, n // 32) == 128
    ).all()
    first = replay.qdata.float() * 2
    assert ((first == 448) | (first == 480)).all()
    assert (first == 480).float().mean().item() == pytest.approx(0.25, abs=0.025)
    graph.replay()
    assert not torch.equal(
        replay.qdata.view(torch.uint8), reference.qdata.view(torch.uint8)
    )
    assert rng.state_dict()["block_offset"] == 2 * count // 16


@pytest.mark.parametrize("n,k", [(96, 160), (128, 256)])
def test_adjoint_packed_philox_words_match_cute_cast(n: int, k: int) -> None:
    from loom.kernels.blockscaled_cast import cast_mxfp8_rows
    from loom.kernels.moe.blockscaled import _weight_operand
    from loom.kernels.moe.inkling_quant import InklingPackedWeight
    from loom.kernels.moe.nvfp4_weight_cast import requantize_nvfp4_adjoint
    from loom.kernels.rounding_rng import SeedGenerator

    e = 3
    g = torch.Generator(device="cuda").manual_seed(8991)
    codes = torch.randint(16, (e, n, k), device="cuda", dtype=torch.uint8, generator=g)
    # Every quartet contains a 6, so reordering quartets preserves each MX scale.
    codes[:, ::4] = 7
    values = codes[..., ::2] | (codes[..., 1::2] << 4)
    scales = torch.ones((e, n, k // 16), device="cuda").to(torch.float8_e4m3fn)
    outer = torch.tensor([1.0625, 1.03125, 2.125], device="cuda")
    bank = InklingPackedWeight(DType.NVFP4, values, scales, outer)
    generator = SeedGenerator(0xFEDCBA9876543210, device="cuda")
    generator.reserve_rounding(16 * (2**40 + 3))
    rounding = generator.reserve_rounding(e * k * n)
    actual = requantize_nvfp4_adjoint(_weight_operand(bank), outer, rounding=rounding)

    # CuTe consumes four words across consecutive quartets. The weight cast
    # consumes the same four words across alternating rows of each eight-row group.
    def in_counter_order(matrix: torch.Tensor) -> torch.Tensor:
        return (
            matrix.reshape(e, k // 8, 4, 2, n // 4, 4)
            .permute(0, 1, 3, 4, 2, 5)
            .reshape(e * k, n)
            .contiguous()
        )

    rows = in_counter_order(bank.dequantize().mT)
    ends = torch.arange(0, (e + 1) * k, k, device="cuda", dtype=torch.int32)
    expected, _ = cast_mxfp8_rows(rows, ends, rounding=rounding)
    assert torch.equal(
        in_counter_order(actual.qdata.mT.view(torch.uint8)),
        expected.view(torch.uint8),
    )


@pytest.mark.parametrize("k,n", [(128, 256), (224, 160)])
def test_routed_adjoint_matches_document_transposes(
    k: int, n: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    from loom.kernels.blockscaled_cast import cast_mxfp8_rows
    from loom.kernels.moe import nvfp4_routed_adjoint
    from loom.kernels.moe.blockscaled import NativeNVFP4Weight, _project
    from loom.kernels.moe.inkling_quant import InklingPackedWeight
    from loom.kernels.rounding_rng import SeedGenerator

    # Force multiple workspace tiles and a partially occupied final tile.
    monkeypatch.setattr(nvfp4_routed_adjoint, "_WORKSPACE_BYTES", 4 * k * n)
    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device=device).manual_seed(3837)
    rng = SeedGenerator(1023, device)
    w = torch.randn(3, k, n, device=device, generator=generator)
    data = InklingPackedWeight.quantize(w, DType.NVFP4)
    bank = NativeNVFP4Weight.prepare(data)
    cu = torch.tensor([0, 182, 182, 356], device=device, dtype=torch.int32)
    routes = torch.arange(356, device=device)
    # The executor has three guest slots from a different rank.
    expert = 47 + (routes >= 182).long() * 2
    seeds = rng.document_seeds(routes[:3], 43)
    keys = torch.stack((seeds[routes // 120], (expert << 42) | routes), 1)
    grad = torch.randn(356, k, device=device, dtype=torch.bfloat16, generator=generator)
    q, scales = cast_mxfp8_rows(grad, cu)
    slots = torch.randperm(len(grad), device=device, dtype=torch.int32)
    unused = slots[-1].clone()
    slots[-1] = -1
    for gate in (False, True):
        dst = grad.new_full((len(grad), n), 17) if gate else None

        def project() -> torch.Tensor:
            return nvfp4_routed_adjoint.routed_nvfp4_adjoint(
                q,
                scales,
                cu,
                bank,
                rng.for_routes(keys, max_runs_per_expert=5),
                gate=gate,
                slots=slots if gate else None,
                out=dst,
            )

        project()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = project()
        # Replay with different run boundaries, short runs at partial tiles
        # and one document spanning multiple complete rows of tiles.
        keys[:, 0] = seeds[((routes % 178 - 134).clamp_min(0) // 17 + gate) % 3]
        if gate:
            keys[-1] = 0  # EP padding has a zero key and no scatter destination.
        graph.replay()
        if gate:
            assert (actual[unused] == 17).all()
            actual = actual[slots]
        for seed in seeds:
            ref_rng = SeedGenerator(int(seed.item()) % (1 << 64), device)
            ref_rng.reserve_rounding(16 * ((2 + gate) << 62) + 47 * k * n)
            reference = _project(
                grad, cu, bank.materialize_adjoint(rounding_rng=ref_rng)
            )
            pick = keys[:, 0] == seed
            torch.testing.assert_close(actual[pick], reference[pick], rtol=0, atol=0)
