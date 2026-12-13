from __future__ import annotations

from copy import deepcopy
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

from loom._testing import build_test_gpt_oss, run_cpu_workers
from loom.batch_order import order_adapter_microbatches, plan_adapter_packs
from loom.engine import Microbatch, PackedDocuments, prepare_microbatch, train_step
from loom.kernels.attention._testing import reference_attention
from loom.layers.lora_config import LoRAConfig


def test_stable_step_order_keeps_cap_even_when_it_requires_an_extra_call() -> None:
    lengths = [7, 3, 7, 3]
    slots = [0, 1, 0, 1]
    assert plan_adapter_packs(lengths, slots, max_tokens=10) == [(0,), (2, 1), (3,)]
    assert plan_adapter_packs([3, 4, 3], [1, 0, 0], max_tokens=9, alignment=4) == [
        (1, 2),
        (0,),
    ]


def test_sort_reorders_whole_packed_documents_with_positions_masks_and_slots() -> None:
    def packed(start: int) -> Microbatch:
        ids = torch.arange(start, start + 10).unsqueeze(0)
        layout = PackedDocuments.from_lengths((7, 3), "cpu")
        layout.position_ids.clamp_max_(3)
        mask = torch.ones_like(ids, dtype=torch.bool)
        mask[:, 2::3] = False
        return Microbatch(ids, mask, layout, torch.tensor([0, 1]))

    original = [packed(5), packed(25)]
    ordered, groups = order_adapter_microbatches(original)
    assert groups == [(0,), (2, 1), (3,)]
    slot_rows = []
    for b in ordered:
        assert b.adapter_slots is not None
        slot_rows.append(b.adapter_slots.flatten())
    token_slots = torch.cat(slot_rows)
    assert torch.equal(token_slots, token_slots.sort().values)
    fields = {"input_ids": [], "loss_mask": [], "position_ids": []}
    for source in original:
        assert source.packed is not None
        for k in fields:
            t = (
                source.packed.position_ids
                if k == "position_ids"
                else getattr(source, k)
            )
            fields[k].extend(t.flatten().split((7, 3)))
    for batch, indices in zip(ordered, groups, strict=True):
        assert batch.packed is not None
        assert batch.input_ids.numel() <= 10
        for key, chunks in fields.items():
            actual = (
                batch.packed.position_ids
                if key == "position_ids"
                else getattr(batch, key)
            )
            assert torch.equal(
                actual.flatten(), torch.cat([chunks[i] for i in indices])
            )
    before = sum(prepare_microbatch(b, None)["target_mask"].sum() for b in original)
    after = sum(prepare_microbatch(b, None)["target_mask"].sum() for b in ordered)
    assert before == after
    again, _ = order_adapter_microbatches(ordered)
    assert all(a is b for a, b in zip(ordered, again, strict=True))


def test_rectangular_model_keeps_independent_rows_and_ordered_per_token_adapters() -> (
    None
):
    ids = torch.tensor([[7, 8, 9], [11, 12, 13], [21, 22, 23]])
    slots = torch.tensor([[2, 2, 2], [0, 0, 1], [1, 1, 1]])
    mask = ids % 2 == 0
    reordered, idx = order_adapter_microbatches(
        [Microbatch(ids, mask, adapter_slots=slots)]
    )
    assert idx == [(1, 2, 0)]
    b = reordered[0]
    assert b.packed is None
    assert b.adapter_slots is not None and b.loss_mask is not None
    assert torch.equal(b.input_ids, ids[[1, 2, 0]])
    assert torch.equal(b.loss_mask, mask[[1, 2, 0]])
    assert torch.equal(b.adapter_slots, slots[[1, 2, 0]])
    with pytest.raises(ValueError, match="causal"):
        order_adapter_microbatches(
            [Microbatch(ids[:1], adapter_slots=torch.tensor([[1, 0, 1]]))]
        )
    with pytest.raises(ValueError, match="overlapping"):
        order_adapter_microbatches([Microbatch(ids[:2], adapter_slots=slots[[1, 1]])])


@reference_attention()
def _worker(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        world_size=2,
        rank=rank,
        timeout=timedelta(seconds=45),
    )
    try:
        torch.manual_seed(483)
        baseline = build_test_gpt_oss(
            lora_adapters=[LoRAConfig(2, train_mlp=False, train_unembed=False)] * 3
        )
        baseline.configure_context_parallel()
        with torch.no_grad():
            for p in baseline.parameters():
                if p.requires_grad:
                    p.normal_(std=0.02)
        parallel = DistributedDataParallel(
            deepcopy(baseline), find_unused_parameters=True
        )
        optimizer = torch.optim.AdamW(parallel.parameters(), lr=0.005)
        ref_opt = torch.optim.AdamW(baseline.parameters(), lr=0.005)
        batches = [
            Microbatch(
                torch.arange(2 + i * 10, 12 + i * 10).unsqueeze(0),
                packed=PackedDocuments.from_lengths((7, 3), "cpu"),
                adapter_slots=torch.tensor([0, 1]),
            )
            for i in range(2)
        ]
        short = [
            Microbatch(torch.tensor([[14, 15, 16]]), adapter_slots=torch.tensor([0])),
            Microbatch(torch.tensor([[17, 18, 23]]), adapter_slots=torch.tensor([0])),
        ]
        order, indices = order_adapter_microbatches(
            batches if rank == 0 else short, group=dist.group.WORLD
        )
        assert len(order) == 3
        if rank == 1:
            padding = order[-1].loss_mask
            assert indices[-1] == () and padding is not None and not padding.any()
        log = train_step(parallel, optimizer, batches if rank == 0 else short)
        total = 0
        losses = []
        for b in [*batches, *short]:
            assert b.adapter_slots is not None
            lengths = b.packed.physical_lengths if b.packed else (b.input_ids.numel(),)
            for doc, slots in zip(
                b.input_ids.split(lengths, dim=1),
                b.adapter_slots.split(lengths, dim=1),
                strict=True,
            ):
                logits = baseline(doc, adapter_slots=slots)
                losses.append(
                    F.cross_entropy(
                        logits[:, :-1].flatten(0, 1), doc[0, 1:], reduction="sum"
                    )
                )
                total += doc.numel() - 1
        loss = torch.stack(losses).sum() / total
        loss.backward()
        ref_opt.step()
        assert log.target_tokens == total
        assert log.loss == pytest.approx(loss.item(), abs=2e-6)
        for p, q in zip(
            parallel.module.parameters(), baseline.parameters(), strict=True
        ):
            if q.grad is None:
                assert p.grad is None and p not in optimizer.state
            else:
                torch.testing.assert_close(p.grad, q.grad, rtol=1e-4, atol=3e-6)
                torch.testing.assert_close(p, q, rtol=1e-4, atol=8e-6)
        invalid = [
            Microbatch(
                torch.tensor([[1, 2, 3]]), adapter_slots=torch.tensor([[0, 1, 0]])
            )
        ]
        with pytest.raises(ValueError, match="decreasing"):
            train_step(parallel, optimizer, invalid if rank == 0 else short)
        overlapping = [
            Microbatch(
                torch.tensor([[1, 2], [2, 3]]),
                adapter_slots=torch.tensor([[0, 1], [0, 1]]),
            )
        ]
        with pytest.raises(ValueError, match="overlapping"):
            train_step(parallel, optimizer, overlapping if rank == 0 else short)
    finally:
        dist.destroy_process_group()


def test_ddp_aligned_calls_match_independent_document_adamw(tmp_path: Path) -> None:
    run_cpu_workers(_worker, (tmp_path / "gloo").as_uri())


@reference_attention()
def test_phase_trace_reports_repacked_documents(tmp_path: Path) -> None:
    import json

    from loom.tracing import capture_trace

    model = build_test_gpt_oss(
        lora_adapters=[LoRAConfig(2, train_mlp=False, train_unembed=False)] * 2
    )
    model.configure_context_parallel()
    batches = [
        Microbatch(
            torch.arange(1, 11).unsqueeze(0),
            packed=PackedDocuments.from_lengths((7, 3), "cpu"),
            adapter_slots=torch.tensor([0, 1]),
        )
        for _ in range(2)
    ]
    path = tmp_path / "repacked.json"
    capture_trace(
        model,
        torch.optim.SGD(model.parameters(), lr=0.0),
        batches,
        path=path,
        activities="cpu",
        mode="phases",
        sequence_lengths=[(7, 3), (7, 2)],
    )
    events = json.loads(path.read_text())["traceEvents"]
    phases = [e["args"] for e in events if e["name"] == "loom.forward"]
    assert len(phases) == 3
    assert [p["real_input_tokens"] for p in phases] == [7, 10, 2]

    dummy = Microbatch(
        torch.tensor([[1, 2]]),
        torch.tensor([[False, False]]),
        adapter_slots=torch.tensor([1]),
    )
    sorted_batches, _ = order_adapter_microbatches(batches)
    capture_trace(
        model,
        torch.optim.SGD(model.parameters(), lr=0),
        [*sorted_batches, dummy],
        path=path,
        activities="cpu",
        mode="phases",
        sequence_lengths=[(7,), (7, 3), (2,), (0,)],
    )
    events = json.loads(path.read_text())["traceEvents"]
    last = [e["args"] for e in events if e["name"] == "loom.forward"][-1]
    assert (last["sequences"], last["real_input_tokens"], last["processed_tokens"]) == (
        0,
        0,
        2,
    )
