import pytest
import torch

from loom.kernels.rounding_rng import RoundingGenerator


def test_known_philox4x32_10_vector_and_recomputation():
    # Random123's Philox4x32-10 known-answer test for zero counter and key.
    words = (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)
    expected = torch.tensor([(w >> 8) * 2**-24 for w in words])
    gen = RoundingGenerator(0)
    token = gen.reserve(4)
    assert torch.equal(token.uniform(), expected)
    saved = gen.state_dict()
    gen.reserve(3)
    assert torch.equal(token.uniform((2, 2)).flatten(), expected)
    assert gen.state_dict()["block_offset"] == 2
    gen.load_state_dict(saved)
    assert gen.state_dict()["block_offset"] == 1
    assert token.block_offset.item() == 0
    with pytest.raises(ValueError):
        token.uniform((3,))


def test_unsigned_state_partial_blocks_and_empty_requests():
    last = (1 << 64) - 1
    gen = RoundingGenerator(last)
    gen.load_state_dict({"seed": last, "block_offset": last})
    assert gen.reserve(0).uniform().numel() == 0
    a = gen.reserve(3)
    b = gen.reserve(5)
    assert a.block_offset.item() == last
    assert b.block_offset.item() == 0
    assert gen.state_dict() == {"seed": last, "block_offset": 2}
    assert b.uniform().min() >= 0 and b.uniform().max() < 1
    with pytest.raises(ValueError):
        gen.load_state_dict({"seed": 0, "block_offset": -1})
    with pytest.raises(ValueError):
        gen.reserve(-1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph replay")
def test_cuda_graph_reservation_advances_and_checkpoint_replays_exactly():
    device = torch.device("cuda", torch.cuda.current_device())
    start = {"seed": (1 << 64) - 7, "block_offset": (1 << 32) - 2}
    gen, reference = RoundingGenerator(0, device), RoundingGenerator(0)
    # Prime both Triton kernels outside CUDA stream capture.
    gen.reserve(17).uniform()
    gen.load_state_dict(start)
    reference.load_state_dict(start)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        token = gen.reserve(17)
        output = token.uniform()
    graph.replay()
    first = output.clone()
    retained = token.snapshot()
    checkpoint = gen.state_dict()
    assert torch.equal(first.cpu(), reference.reserve(17).uniform())
    assert checkpoint == reference.state_dict()
    graph.replay()
    second = output.clone()
    assert torch.equal(second.cpu(), reference.reserve(17).uniform())
    assert gen.state_dict() == reference.state_dict()
    assert not torch.equal(first, second)
    assert torch.equal(retained.uniform(), first)
    # The original graph and addresses survive state restoration.
    gen.load_state_dict(checkpoint)
    graph.replay()
    assert torch.equal(output, second)
    assert gen.state_dict() == reference.state_dict()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA streams")
def test_concurrent_streams_reserve_disjoint_blocks():
    gen = RoundingGenerator(19, "cuda")
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    tokens = []
    for i in range(48):
        with torch.cuda.stream(streams[i % 2]):
            tokens.append(gen.reserve(5))
    assert gen.state_dict()["block_offset"] == 96
    starts = sorted(t.block_offset.item() for t in tokens)
    assert starts == list(range(0, 96, 2))
