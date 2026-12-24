from __future__ import annotations

import pytest
import torch
from torch import Tensor
from torch.nn import functional as F

from .index_quant import (
    quantize_index_keys,
    quantize_index_queries,
    unpack_index_keys,
)


def _fma(a: Tensor, b: Tensor, c: Tensor) -> Tensor:
    return (a.double() * b.double() + c.double()).float()


def _mix(x: Tensor, table: Tensor) -> Tensor:
    cos, sin = table.view(len(x), 1, 32, 2).unbind(-1)
    a, b = x[..., :64].unflatten(-1, (32, 2)).unbind(-1)
    pairs = torch.stack((_fma(cos, a, -(sin * b)), _fma(sin, a, cos * b)), -1)
    x = torch.cat((pairs.flatten(-2), x[..., 64:]), -1)
    for stage in range(7):
        a, b = x.unflatten(-1, (-1, 2, 1 << stage)).unbind(-2)
        x = torch.stack((a + b, a - b), -2).flatten(-3)
    return x * 128**-0.5


def _normalize(x: Tensor, weight: Tensor, bias: Tensor, eps: float) -> Tensor:
    def total(quads: Tensor) -> Tensor:
        for _ in range(5):
            a, b = quads.chunk(2, -1)
            quads = a + b
        return quads

    a, b, c, d = x.unflatten(-1, (32, 4)).unbind(-1)
    x = x - total(a + b + c + d) / 128
    a, b, c, d = x.unflatten(-1, (32, 4)).unbind(-1)
    squares = _fma(d, d, _fma(c, c, _fma(b, b, a * a)))
    scale = (total(squares) / 128 + eps).rsqrt()
    return _fma(weight.float(), x * scale, bias.float())


@pytest.mark.gpu(sm_min=90)
def test_index_values_match_sampler_cache() -> None:
    torch.manual_seed(12)
    with torch.device("cuda"):
        phase = torch.randn(13, 32) * 1e4
        table = torch.stack((phase.cos(), phase.sin()), -1).flatten(1)
        keys = torch.randn(13, 128, dtype=torch.bfloat16) * 3
        queries = torch.randn(13, 32, 128, dtype=torch.bfloat16) * 3
        weight = torch.rand(128, dtype=torch.bfloat16)
        bias = torch.randn(128, dtype=torch.bfloat16)
        queries[2, 5] = 0
        keys[4] = 0

    codes, scale = quantize_index_queries(queries, table)
    mixed = _mix(queries.float(), table)
    wanted = mixed.abs().amax(-1).clamp_min(1e-4) / torch.full_like(scale, 448)
    assert torch.equal(scale, wanted)
    values = (mixed * wanted.reciprocal()[..., None]).to(torch.float8_e4m3fn)
    assert torch.equal(codes.float(), values.float())

    for beta in (bias, torch.zeros_like(bias)):
        normal = _normalize(keys.float(), weight, beta, 1e-6)
        mixed = _mix(normal[:, None], table).squeeze(1).bfloat16().float()
        peak = mixed.abs().amax(-1, keepdim=True).clamp_min(1e-4)
        step = (peak / 448).log2().ceil().exp2()
        values = (mixed / step).to(torch.float8_e4m3fn)
        packed = quantize_index_keys(keys, table, weight, beta, 1e-6)
        codes, scale = unpack_index_keys(packed)
        assert torch.equal(codes.float(), values.float())
        assert torch.equal(scale.float(), step.squeeze(-1))
    torch.testing.assert_close(
        normal, F.layer_norm(keys.float(), (128,), weight.float(), eps=1e-6)
    )


@pytest.mark.parametrize("table_rows", [0, 2, 8])
def test_rotary_table_has_one_row_per_token(table_rows: int) -> None:
    table = torch.empty(table_rows, 64)
    x = torch.empty(4, 32, 128, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="one row per token"):
        quantize_index_queries(x, table)
    with pytest.raises(ValueError, match="one row per token"):
        quantize_index_keys(x[:, 0], table, torch.ones(128), torch.zeros(128), 1e-6)


def test_index_rejects_short_norm_weights() -> None:
    x = torch.empty(2, 128, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="per key channel"):
        quantize_index_keys(
            x, torch.empty(2, 64), torch.ones(127), torch.zeros(128), 1e-6
        )
