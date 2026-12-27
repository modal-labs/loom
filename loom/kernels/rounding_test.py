import torch

from loom.kernels.rounding import (
    RoundingDraws,
    RoundingKey,
    RoundingStream,
    bind_rounding_seed,
    model_rounding_key,
)


def test_philox4x32_7_zero_vector() -> None:
    words = (0x5F6FB709, 0x0D893F64, 0x4F121F81, 0x4F730A48)
    expected = torch.tensor([(w >> 8) * 2**-24 for w in words])
    draws = RoundingDraws(torch.zeros(1, dtype=torch.uint64), 0)
    assert torch.equal(draws.uniform((4,)), expected)
    assert torch.equal(draws.uniform((1, 3)), expected[:3].view(1, 3))


def test_microbatch_rounding_is_stateless() -> None:
    model = torch.nn.Linear(1, 1)
    key = model_rounding_key(model)
    ids = {
        root.site(name).draws(op).stream_id
        for root in (key, RoundingKey(0, rank=1))
        for name in ("layer.1", "layer.2")
        for op in RoundingStream
    }
    assert len(ids) == 4 * len(RoundingStream)
    draws = key.site("layer.1").draws(RoundingStream.GRAD_REDUCE_SCATTER)
    bind_rounding_seed(model, 2**64 - 1)
    expected = draws.uniform((127,))
    assert torch.equal(draws.uniform((4, 3), offset=7), expected[7:19].view(4, 3))
    bind_rounding_seed(model, None)
    first = draws.uniform((127,))
    bind_rounding_seed(model, None)
    assert not torch.equal(first, draws.uniform((127,)))
    bind_rounding_seed(model, 2**64 - 1)
    assert torch.equal(expected, draws.uniform((127,)))
    assert set(model.state_dict()) == {"weight", "bias"}
