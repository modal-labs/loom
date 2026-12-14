"""Check chunked W13 graph replay across expert boundaries and padded scales."""

from __future__ import annotations

from unittest.mock import Mock

import pytest
import torch


@pytest.mark.gpu
def test_gate_waves_clip_boundaries_during_ramp() -> None:
    from loom.kernels.moe.peer_pipeline import DEFAULT_GATE_CHUNK_ROWS, stage_waves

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
@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
def test_staged_gate_replays_changing_routes_and_offsets(fmt: str) -> None:
    from loom.kernels.moe.blockscaled import NativeMXFP8Weight, NativeNVFP4Weight
    from loom.kernels.moe.inkling_quant import InklingPackedWeight
    from loom.kernels.moe.nvfp4_peer_gather import (
        publish_mxfp8_rows,
        publish_nvfp4_rows,
    )
    from loom.kernels.moe.nvlink import PeerPlan
    from loom.kernels.moe.peer_gate import gather_gate_up

    torch.manual_seed(652)
    # Two full waves and a two-row tail below QuACK's small-M threshold.
    e, t, n, topk = 5, 257, 256, 4
    h = 2272 if fmt == "mxfp8" else 352
    m = t * topk
    x = torch.randn((t, h), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((e, n, h), device=x.device, dtype=x.dtype) * h**-0.5
    packed = InklingPackedWeight.quantize(w, fmt)
    if fmt == "mxfp8":
        bank = NativeMXFP8Weight.prepare(packed)
        publish = publish_mxfp8_rows
        bias = torch.randn((e, n), device=x.device, dtype=x.dtype)
        # RNE rounds 464 to the top finite code, then raises the scale above it.
        x[0, 0], x[1, -1] = 464, 466
    else:
        bank = NativeNVFP4Weight.prepare(packed)
        publish = publish_nvfp4_rows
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
        publish(x, plan)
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
