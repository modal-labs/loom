"""Check chunked W13 graph replay across expert boundaries and padded NVFP4 scales."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="requires Blackwell blockscaled matrix multiply",
)
def test_staged_gate_replays_changing_routes_and_offsets() -> None:
    from loom.kernels.blockscaled_moe import NativeNVFP4Weight
    from loom.kernels.inkling_quant import InklingPackedWeight
    from loom.kernels.nvfp4_peer_gather import publish_nvfp4_rows
    from loom.kernels.peer_gate import gather_gate_up

    torch.manual_seed(652)
    e, t, h, n, topk = 5, 59, 352, 128, 4
    m = t * topk
    x = torch.randn((t, h), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((e, n, h), device=x.device, dtype=x.dtype) * h**-0.5
    bank = NativeNVFP4Weight.prepare(InklingPackedWeight.quantize(w, "nvfp4"))
    width = 32
    features = torch.randn(t, width, device=x.device, dtype=x.dtype)
    records = x.new_empty(t * (h + width))
    records[t * h :].copy_(features.reshape(-1))
    local_low = x.new_empty(m, width)
    plan = SimpleNamespace(
        buffers=[(records, None)],
        pointers=torch.tensor([records.data_ptr()], device=x.device),
        max_rows=t,
    )
    publish_nvfp4_rows(x, plan)
    source = torch.randperm(m, device=x.device)
    source[-11:] = -1
    cu = torch.tensor([0, 0, 9, 9, 186, m], dtype=torch.int32, device=x.device)
    producer = torch.cuda.Stream(x.device)

    def gate() -> torch.Tensor:
        return gather_gate_up(
            source,
            cu,
            bank,
            plan,
            topk,
            local_low=local_low,
            gather_stream=producer,
            chunk_rows=47,
        )

    gate()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = gate()
    for offsets in ([0, 0, 9, 9, 186, m], [0, 56, 66, 183, m, m]):
        cu.copy_(torch.tensor(offsets, device=cu.device, dtype=cu.dtype))
        source.copy_(source.roll(31))
        graph.replay()
        rows = x[source.clamp_min(0) // topk].masked_fill((source < 0)[:, None], 0)
        assert torch.equal(actual, bank.project(rows, cu))
        expected_low = features[source.clamp_min(0) // topk].masked_fill(
            (source < 0)[:, None], 0
        )
        assert torch.equal(local_low, expected_low)
