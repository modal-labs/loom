"""Document positions must survive CP zigzag and changes to the rest of a pack."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from loom._testing import run_cpu_workers
from loom.engine import Microbatch, PackedDocuments, prepare_microbatch
from loom.kernels.rounding_rng import SeedGenerator

from .adapter_routing import (
    AdapterRouting,
    ExpertDocuments,
    checkpoint_adapter_context,
    current_adapter_routing,
    use_adapter_routing,
)
from .context import contiguous_context


def test_expert_document_positions() -> None:
    rng = SeedGenerator(123)
    for rank, expected in enumerate(([0, 1, 6, 7], [2, 3, 4, 5])):
        keys = []
        for widths, slots in (((4,), (1,)), ((6, 4, 2), (0, 1, 1))):
            ids = torch.repeat_interleave(torch.tensor(slots), torch.tensor(widths))
            routing = AdapterRouting.from_documents(ids, widths, slots)
            target = slots.index(1)
            docs = ExpertDocuments.prepare(
                routing,
                None,
                cp=2,
                adapters=2,
                rounding_rng=rng,
                document_keys=torch.tensor([92] if target == 0 else [55, 92, 11]),
                cp_rank=rank,
            )
            assert torch.equal(docs.slots[docs.token_documents], ids)
            assert docs.slots.numel() > len(slots)
            seeds = docs.routes(None, 7).seeds
            assert seeds is not None
            rows = seeds[docs.token_documents == target]
            assert rows[:, 1].tolist() == expected
            keys.append(rows)
        assert torch.equal(*keys)


def _check_contiguous_positions(
    group: dist.ProcessGroup, lengths: tuple[int, ...], *, packed: bool
) -> None:
    slots = (0,) + (1,) * (len(lengths) - 1)
    ids = torch.arange(sum(lengths)).view(1 if packed else len(lengths), -1)
    batch = Microbatch(
        ids,
        adapter_slots=torch.tensor(slots),
        packed=PackedDocuments.from_lengths(lengths, "cpu") if packed else None,
    )
    local = prepare_microbatch(batch, group)
    cp = local["context_parallel"]
    widths = tuple(n // group.size() for n in lengths)
    routing = AdapterRouting.from_documents(local["adapter_slots"], widths, slots)
    docs = ExpertDocuments.prepare(
        routing,
        group,
        cp=group.size(),
        adapters=2,
        rounding_rng=SeedGenerator(123),
        document_keys=torch.arange(len(lengths)),
        cp_rank=group.rank(),
    )
    routing = replace(routing, experts=docs)
    seeds = docs.routes(None, 7).seeds
    assert seeds is not None
    zigzag = seeds.view(*cp.position_ids.shape, 2)
    calls = []
    with use_adapter_routing(routing):
        with contiguous_context(cp, per_document=packed) as layout:
            # The real exchange of per-token descriptors is the reference.
            expected = layout.to_contiguous(zigzag)

            def layer(x: torch.Tensor) -> torch.Tensor:
                current = current_adapter_routing()
                assert current is not None and current.experts is not None
                assert current.experts.token_documents is docs.token_documents
                keys = current.experts.routes(None, 7).seeds
                assert keys is not None and torch.equal(keys, expected.view(-1, 2))
                with layout.attention_input(expected) as (restored, original):
                    assert original is cp and current_adapter_routing() is routing
                    assert torch.equal(restored, zigzag)
                assert current_adapter_routing() is current
                calls.append(current)
                return x.square()

            loss = checkpoint(
                layer,
                torch.ones((), requires_grad=True),
                use_reentrant=False,
                context_fn=checkpoint_adapter_context,
            )
        assert current_adapter_routing() is routing
    loss.backward()
    assert len(calls) == 2 and calls[0] is calls[1]
    assert current_adapter_routing() is None


def _worker(rank: int, store: str) -> None:
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2)
    try:
        group = dist.group.WORLD
        assert group is not None
        _check_contiguous_positions(group, (8,), packed=True)
        _check_contiguous_positions(group, (12, 8, 4), packed=True)
        _check_contiguous_positions(group, (8, 8), packed=False)
    finally:
        dist.destroy_process_group()


def test_contiguous_positions_on_checkpoint_replay(tmp_path: Path) -> None:
    run_cpu_workers(_worker, (tmp_path / "gloo").as_uri())
