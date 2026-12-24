from __future__ import annotations

import pytest
import torch


@pytest.mark.gpu(sm=(100, 103))
def test_single_row_add_rounds_once() -> None:
    from .sampler_linear import SamplerLinear

    x = torch.zeros(1, 128, device="cuda", dtype=torch.bfloat16)
    x[0, 0] = 1
    values = x.new_zeros(128, 128, dtype=torch.float8_e4m3fn)
    values[:, 0] = -1
    scales = x.new_full((128, 4), 127, dtype=torch.uint8)
    a = x.new_zeros(1, 8, 128)
    a[0, :2, 0] = 1
    b = x.new_zeros(1, 128, 8)
    b[:, :, 0] = 1
    b[:, :, 1] = 2**-9
    y = SamplerLinear.apply(x, values, scales, a, b, None, 1, True)
    assert torch.equal(y, torch.full_like(y, 2**-9))


@pytest.mark.gpu(sm=(100, 103))
@pytest.mark.parametrize(
    ("shards", "reduce", "rank"),
    [(1, True, 32), (8, True, 32), (8, False, 32), (8, True, 512)],
)
def test_sampler_replay_changes_adapter_boundaries(
    shards: int, reduce: bool, rank: int
) -> None:
    from .sampler_linear import SamplerLinear

    x = torch.zeros(131, 1024, device="cuda", dtype=torch.bfloat16)
    x[:, ::128] = (torch.arange(131, device=x.device) % 3 - 1)[:, None]
    values = x.new_zeros(128, 1024, dtype=torch.float8_e4m3fn)
    scales = x.new_full((128, 32), 127, dtype=torch.uint8)
    a = x.new_zeros(4, rank, 1024)
    a[:, -1, ::128] = torch.arange(1, 9, device=x.device)
    b = x.new_zeros(4, 128, rank)
    b[:, :, -1] = torch.arange(1, 5, device=x.device)[:, None]
    b[:, 1::2, -1].neg_()
    ends = x.new_tensor([1, 64, 66, 131], dtype=torch.int32)

    def project() -> torch.Tensor:
        return SamplerLinear.apply(x, values, scales, a, b, ends, shards, reduce)

    project()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = project()
    for widths in ([0, 65, 66, 0], [64, 0, 1, 66], [1, 63, 2, 65]):
        counts = ends.new_tensor(widths)
        ends.copy_(counts.cumsum(0))
        x.neg_()
        graph.replay()
        right = b[:, :, -1].repeat_interleave(counts, dim=0, output_size=131)
        left = x[:, ::128] * a[0, -1, ::128]
        expected = left.T[:, :, None] * right
        if reduce:
            expected = expected.sum(0)
        assert torch.equal(actual, expected)
