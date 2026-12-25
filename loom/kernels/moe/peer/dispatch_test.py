"""Check gate/up dispatch, source row packing and replay across expert boundaries."""

from __future__ import annotations

from unittest.mock import Mock

import pytest
import torch

from loom.block_scaled_tensor import BlockScaledTensor
from loom.kernels.moe.weights.blockscaled import prepare_weight
from loom.numerics import DType


@pytest.mark.gpu
def test_gate_waves_clip_boundaries_during_ramp() -> None:
    from loom.kernels.moe.peer.pipeline import DEFAULT_GATE_CHUNK_ROWS, stage_waves

    stream = torch.cuda.Stream()
    default = DEFAULT_GATE_CHUNK_ROWS
    for rows, chunk, first in (
        (4 * default, default, default),
        (8 * default + 1, default, default // 4),
        (8 * default + 1, default // 2, default // 2),
    ):
        cu = torch.tensor(
            [0, 0, chunk // 4 + 1, chunk - 3, rows, rows],
            device="cuda",
            dtype=torch.int32,
        )
        start = 0
        waves = stage_waves(cu, rows, chunk, stream, lambda _, offsets: offsets.clone())
        for wave, offsets in waves:
            wave.ready.wait()
            assert wave.rows.start == start
            stop = wave.rows.stop
            if start == 0:
                assert stop == first
            assert torch.equal(offsets, (cu - start).clamp(0, stop - start))
            start = stop
        assert start == rows


@pytest.mark.gpu(sm=(100, 103))
@pytest.mark.parametrize(
    ("fmt", "activation_format", "h"),
    [
        (DType.NVFP4, DType.NVFP4, 352),
        (DType.MXFP8, DType.MXFP8, 2272),
        (DType.MXFP4, DType.MXFP4, 384),
        (DType.MXFP4, DType.MXFP8, 384),
    ],
)
def test_staged_gate_replays_changing_routes_and_offsets(
    fmt: DType, activation_format: DType, h: int
) -> None:
    from loom.kernels.moe.peer.dispatch import gather_gate_up, pack_source_rows
    from loom.kernels.moe.peer.nvlink import PeerPlan

    torch.manual_seed(652)
    # Two full waves and a two-row tail below QuACK's small-M threshold.
    e, t, n, topk = 5, 257, 256, 4
    m = t * topk
    x = torch.randn((t, h), device="cuda", dtype=torch.bfloat16)
    if fmt == DType.MXFP4:
        shape = (e, n, h // 32)
        codes = torch.randint(256, (*shape, 16), dtype=torch.uint8, device=x.device)
        scales = torch.randint(120, 124, shape, dtype=torch.uint8, device=x.device)
        bank = prepare_weight(
            BlockScaledTensor(codes, scales, format=DType.MXFP4),
            activation_format=activation_format,
        )
    else:
        w = torch.randn((e, n, h), device=x.device, dtype=x.dtype) * h**-0.5
        packed = BlockScaledTensor.quantize(w, fmt)
        bank = prepare_weight(packed)
    if fmt == DType.MXFP8:
        bias = torch.randn((e, n), device=x.device, dtype=x.dtype)
        # Dispatch and the local cast must agree on both sides of the scale boundary.
        x[0, 0], x[1, -1] = 448, 450
    else:
        bias = None
    width = 32
    features = torch.randn(t, width, device=x.device, dtype=x.dtype)
    records = x.new_empty(t * (h + width))
    records[t * h :].copy_(features.reshape(-1))
    local_low = x.new_empty(m, width)
    plan = Mock(
        spec=PeerPlan,
        buffers=[(records, None)],
        pointers=torch.tensor([records.data_ptr()], device=x.device),
        max_rows=t,
    )
    source = torch.randperm(m, device=x.device)
    source[-11:] = -1
    cu = torch.tensor([0, 0, 9, 9, 186, m], dtype=torch.int32, device=x.device)
    producer = torch.cuda.Stream(x.device)

    def gate() -> torch.Tensor:
        pack_source_rows(x, bank.activation_format, plan)
        return gather_gate_up(
            source,
            cu,
            bank,
            plan,
            topk,
            local_low=local_low,
            bias=bias,
            gather_stream=producer,
            chunk_rows=513,
        )

    gate()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = gate()
    for offsets in ([0, 0, 9, 9, 186, m], [0, 56, 66, 183, m, m]):
        cu.copy_(torch.tensor(offsets, device=cu.device, dtype=cu.dtype))
        source.copy_(source.roll(31))
        x.neg_()
        graph.replay()
        rows = x[source.clamp_min(0) // topk].masked_fill((source < 0)[:, None], 0)
        expected = bank.project(rows, cu)
        if bias is not None:
            expected += bias.repeat_interleave(cu.diff(), 0, output_size=m)
        assert torch.equal(actual, expected)
        expected_low = features[source.clamp_min(0) // topk].masked_fill(
            (source < 0)[:, None], 0
        )
        assert torch.equal(local_low, expected_low)


@pytest.mark.gpu(sm=(100, 103))
@pytest.mark.parametrize("width", [32, 352, 4128])
def test_nvfp4_peer_record_matches_local_cast(width: int) -> None:
    from quack.blockscaled.quantize import unpack_scale_blocked_to_2d

    from loom.kernels.blockscaled.rows import cast_nvfp4_rows
    from loom.kernels.moe.peer.dispatch import pack_source_rows

    rng = torch.Generator(device="cuda").manual_seed(734)
    x = torch.randn((9, width), dtype=torch.bfloat16, device="cuda", generator=rng)
    x[0].zero_()
    x[1] = x.new_tensor([0.25, -0.75, 1.75, -3.5, 5, -6, 0, -0.0]).repeat(width // 8)
    cu = torch.tensor([0, len(x)], dtype=torch.int32, device=x.device)
    codes, scales, outer = cast_nvfp4_rows(x, cu, None)
    scales = unpack_scale_blocked_to_2d(scales, len(x), width // 16)[0]
    records = pack_source_rows(x, DType.NVFP4)
    assert torch.equal(records[:, : width // 2], codes.view(torch.uint8))
    assert torch.equal(
        records[:, width // 2 : width // 2 + width // 16], scales.view(torch.uint8)
    )
    assert torch.equal(records[:, -4:], outer[:, None].view(torch.uint8))
