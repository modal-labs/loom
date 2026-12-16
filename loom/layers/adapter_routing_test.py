"""Expert-parallel shape agreement before routing."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.distributed as dist

from loom._testing import run_cpu_workers

from .adapter_routing import AdapterRouting, ExpertBatch, use_adapter_routing


def _worker(rank: int, store: Path) -> None:
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=store.as_uri())
    try:
        group = dist.group.WORLD
        assert group is not None
        # Different exact graph keys can have the same maximum.
        for lengths in ((3, 5), (5, 3), (5, 5)):
            n = lengths[rank]
            same = lengths[0] == lengths[1]
            rows = torch.empty(n)
            single = ExpertBatch.prepare(group, rows, n, same_pack=same, exact=True)
            assert single.source_lengths == lengths
            assert single.max_tokens == 5
            assert single.adapters == (0,) and single.slot_map is None

            slots = torch.full((n,), 1 + 2 * rank)
            routing = AdapterRouting.from_tokens(slots, rows, 4)
            with use_adapter_routing(routing):
                for exact in (False, True):
                    batch = ExpertBatch.prepare(
                        group, rows, n, num_adapters=4, same_pack=same, exact=exact
                    )
                    assert batch.source_lengths == (lengths if exact else ())
                    assert batch.max_tokens == 5
                    assert batch.adapters == (1, 3)
                    assert batch.slot_map is not None
                    assert batch.slot_map[slots].tolist() == [rank] * n
    finally:
        dist.destroy_process_group()


def test_exact_ep_lengths_preserve_active_slots(tmp_path: Path) -> None:
    run_cpu_workers(_worker, tmp_path / "store")
