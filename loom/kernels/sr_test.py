"""Compare CuTe and Triton stochastic casts at the byte level."""

import pytest
import torch

from .rounding import RoundingDraws


@pytest.mark.gpu(sm=(100, 103))
@pytest.mark.parametrize("offset", [48, (1 << 36) + 48])
def test_stochastic_casts(offset: int) -> None:
    import cutlass as c
    import triton
    import triton.language as tl
    from cuda.bindings import driver as cuda
    from cutlass import cute

    from . import sr_cute, sr_triton
    from .blockscaled.common import dispatch, loadvec, view

    @cute.kernel
    def _cast(buffers: tuple) -> None:
        x, bf16, fp8, fp4, key, start = buffers
        seed = c.Uint64(key)
        i = c.Int64(cute.arch.thread_idx()[0]) * 16
        for j in c.range_constexpr(2):
            pos = i + 8 * j
            b = sr_cute.round_to_bf16_sr(loadvec(x, pos, 8), seed, start + pos)
            assert b.element_type == c.BFloat16
            cute.autovec_copy(b, view(bf16, pos, 8))
        values = loadvec(x, i, 16)
        f = sr_cute.round_to_fp8_sr(values, seed, start + i)
        p = sr_cute.round_to_fp4_sr(values, seed, start + i)
        assert f.element_type == c.Float8E4M3FN and p.element_type == c.Uint8
        cute.autovec_copy(f, view(fp8, i, 16))
        cute.autovec_copy(p, view(fp4, i // 2, 8))

    @cute.jit
    def _launch(
        buffers: tuple, n: c.Int32, config: c.Constexpr, stream: cuda.CUstream
    ) -> None:
        _cast(buffers).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)

    @triton.jit
    def _tile(
        x: tl.tensor,
        bf16: tl.tensor,
        fp8: tl.tensor,
        fp4: tl.tensor,
        key: tl.tensor,
        start: tl.tensor,
    ) -> None:
        i = tl.arange(0, 512)
        values = tl.load(x + i).reshape(32, 16)
        seed = key.to(tl.uint64)
        offsets = start + tl.arange(0, 32) * 16
        b = sr_triton.round_to_bf16_sr(values, seed, start + tl.arange(0, 64) * 8)
        f = sr_triton.round_to_fp8_sr(values, seed, offsets)
        p = sr_triton.round_to_fp4_sr(values, seed, offsets)
        tl.static_assert(b.dtype == tl.bfloat16 and f.dtype == tl.float8e4nv)
        tl.static_assert(p.dtype == tl.uint8 and p.shape[-1] == 8)
        tl.store(bf16 + i, b.reshape(512))
        tl.store(fp8 + i, f.reshape(512))
        tl.store(fp4 + tl.arange(0, 256), p.reshape(256))

    seed = 0x12345678ABCDEF01
    x = torch.linspace(-5, 5, 512)
    x[:8] = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    x[9:14] = torch.tensor([-0.0, torch.inf, -torch.inf, 2.0**-10, -(2.0**-10)])
    bits = x.view(torch.int32)
    bits[8] = 0x7F800001  # NaN with the payload in discarded bits.
    src = x.cuda()
    out = [
        torch.empty_like(src, dtype=t) for t in (torch.bfloat16, torch.float8_e4m3fn)
    ]
    out.append(torch.empty(256, device="cuda", dtype=torch.uint8))
    other = [torch.empty_like(t) for t in out]
    dispatch(_launch, src, (src, *out, seed, offset), ())
    _tile[(1,)](src, *other, seed, offset)
    for a, b in zip(out, other, strict=True):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))

    words = RoundingDraws(torch.tensor(seed), 0).words((256,), offset=offset // 2)
    draws = torch.stack((words & 0xFFFF, words >> 16), dim=1).flatten()
    expected = (bits >> 16) + ((bits & 0xFFFF) > draws)
    expected[x.isnan()] = 0x7FC0
    assert torch.equal(out[0].view(torch.int16).cpu(), expected.short())
    assert out[2][:4].tolist() == [0x10, 0x32, 0x54, 0x76]
