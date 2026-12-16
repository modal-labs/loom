from __future__ import annotations

import pytest
import torch

from loom import SeedGenerator


def test_known_philox4x32_10_vector_and_recomputation() -> None:
    # Random123's Philox4x32-10 known-answer test for zero counter and key.
    words = (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)
    expected = torch.tensor([(w >> 8) * 2**-24 for w in words])
    gen = SeedGenerator(0)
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


def test_unsigned_state_partial_blocks_and_empty_requests() -> None:
    last = (1 << 64) - 1
    gen = SeedGenerator(last)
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


def test_packed_rounding_and_full_word_draws_share_disjoint_blocks() -> None:
    gen = SeedGenerator(37)
    for n, blocks in [(0, 0), (1, 1), (15, 1), (16, 1), (17, 2)]:
        token = gen.reserve_rounding(n)
        assert token.num_values == n and token.num_blocks == blocks
    assert gen.state_dict() == {"seed": 37, "block_offset": 5}
    with pytest.raises(ValueError, match="one reserved word per value"):
        token.snapshot().uniform()
    regular = gen.reserve(17)
    assert regular.block_offset.item() == 5 and regular.num_blocks == 5
    assert regular.uniform().shape == (17,)
    assert gen.reserve_rounding(16).block_offset.item() == 10
    with pytest.raises(ValueError):
        gen.reserve_rounding(-1)
    with pytest.raises(ValueError):
        gen.reserve_rounding(16 * ((1 << 64) - 1) + 1)


def test_rounding_prefix_matches_unpadded_cast_offsets() -> None:
    gen, ref = SeedGenerator(13), SeedGenerator(13)
    live = torch.tensor(0)
    for n in (8, 2, 0, 5, 8):
        live.fill_(n)
        for width in (4 * 2880, 4 * 5760):
            token = gen.reserve_rounding_prefix(8 * width, 8, live)
            assert token.num_values == 8 * width
            assert token.block_offset == ref.reserve_rounding(n * width).block_offset
        assert gen.state_dict() == ref.state_dict()
    with pytest.raises(ValueError, match="complete Philox blocks"):
        gen.reserve_rounding_prefix(8 * 17, 8, live)
    for bad in (-1, 9):
        with pytest.raises(RuntimeError, match="outside capacity"):
            gen.reserve_rounding_prefix(8 * 16, 8, live.fill_(bad))
    assert gen.state_dict() == ref.state_dict()


@pytest.mark.gpu
def test_cuda_graph_rounding_prefix_reads_each_replay() -> None:
    gen, ref = SeedGenerator(13, "cuda"), SeedGenerator(13)
    live = torch.tensor(8, device="cuda")
    gen.reserve_rounding_prefix(8 * 32, 8, live)
    gen.load_state_dict(ref.state_dict())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        token = gen.reserve_rounding_prefix(8 * 32, 8, live)
    for n in (8, 2, 0, 5, 8):
        live.fill_(n)
        graph.replay()
        assert (
            token.block_offset.item()
            == ref.reserve_rounding(n * 32).block_offset.item()
        )
        assert gen.state_dict() == ref.state_dict()


@pytest.mark.gpu
def test_cuda_graph_reservation_advances_and_checkpoint_replays_exactly() -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    start = {"seed": (1 << 64) - 7, "block_offset": (1 << 32) - 2}
    gen, reference = SeedGenerator(0, device), SeedGenerator(0)
    # Prime both Triton kernels outside CUDA stream capture.
    gen.reserve(17).uniform()
    gen.load_state_dict(start)
    reference.load_state_dict(start)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        packed = gen.reserve_rounding(17)
        token = gen.reserve(17)
        output = token.uniform()
    graph.replay()
    assert (
        packed.block_offset.item() == reference.reserve_rounding(17).block_offset.item()
    )
    first = output.clone()
    retained = token.snapshot()
    checkpoint = gen.state_dict()
    assert torch.equal(first.cpu(), reference.reserve(17).uniform())
    assert checkpoint == reference.state_dict()
    graph.replay()
    assert (
        packed.block_offset.item() == reference.reserve_rounding(17).block_offset.item()
    )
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


@pytest.mark.gpu
def test_concurrent_streams_reserve_disjoint_blocks() -> None:
    gen = SeedGenerator(19, "cuda")
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    tokens = []
    for i in range(48):
        with torch.cuda.stream(streams[i % 2]):
            tokens.append(gen.reserve(5))
    assert gen.state_dict()["block_offset"] == 96
    starts = sorted(t.block_offset.item() for t in tokens)
    assert starts == list(range(0, 96, 2))
