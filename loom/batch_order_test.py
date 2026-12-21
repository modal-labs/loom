from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import torch

from loom import IGNORE_INDEX
from loom._testing import build_test_gpt_oss
from loom.batch_order import order_adapter_microbatches, plan_adapter_packs
from loom.engine import Microbatch, PackedDocuments, prepare_microbatch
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
        return Microbatch(ids, mask, layout, torch.tensor([0, 1]), sr_seed=8)

    original = [packed(5), packed(25)]
    separated, _ = order_adapter_microbatches(
        [original[0], replace(original[1], sr_seed=9)]
    )
    assert [b.sr_seed for b in separated] == [8, 9, 8, 9]
    ordered, groups = order_adapter_microbatches(original)
    assert groups == [(0,), (2, 1), (3,)]
    slot_rows = []
    for b in ordered:
        assert b._token_slots is not None
        slot_rows.append(b._token_slots.flatten())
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
        assert batch.sr_seed == 8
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


def test_rectangular_model_keeps_independent_rows_ordered_by_adapter() -> None:
    ids = torch.tensor([[7, 8, 9], [11, 12, 13], [21, 22, 23]])
    slots = torch.tensor([2, 0, 1])
    mask = ids % 2 == 0
    reordered, idx = order_adapter_microbatches(
        [Microbatch(ids, mask, adapter_slots=slots, sr_seed=9)]
    )
    assert idx == [(1, 2, 0)]
    b = reordered[0]
    assert b.packed is None
    assert b.sr_seed == 9
    assert b.adapter_slots is not None and b.loss_mask is not None
    assert torch.equal(b.input_ids, ids[[1, 2, 0]])
    assert torch.equal(b.loss_mask, mask[[1, 2, 0]])
    assert b.adapter_slots.tolist() == [0, 1, 2]


def test_repacking_separates_target_layouts() -> None:
    ids = torch.arange(4)[None]
    slots = torch.tensor([1, 0])
    layout = PackedDocuments.from_lengths((1, 3), "cpu")
    batches = [
        Microbatch(ids, packed=layout, adapter_slots=slots, target_ids=t)
        for t in (None, ids, ids[..., None])
    ]
    result, _ = order_adapter_microbatches(batches)
    assert [
        b.target_ids.ndim if b.target_ids is not None else None for b in result
    ] == [None, 2, 3, 2, 2, 3]
    assert (
        result[3].target_ids is not None and result[3].target_ids.item() == IGNORE_INDEX
    )


def test_padding_call_preserves_rounding_seed() -> None:
    batch = Microbatch(torch.arange(4)[None], sr_seed=42)
    # A peer needs a second call. This rank has no more documents to split.
    with patch(
        "torch.distributed.all_reduce", side_effect=lambda calls, **_: calls.fill_(2)
    ):
        batches, packs = order_adapter_microbatches([batch], group=Mock())
    assert packs == [(0,), ()]
    assert [b.sr_seed for b in batches] == [42, 42]
    assert batches[1].loss_mask is not None and not batches[1].loss_mask.any()


@reference_attention()
def test_phase_trace_reports_repacked_documents(tmp_path: Path) -> None:
    import json

    from loom.tracing import capture_trace

    model = build_test_gpt_oss(
        lora_adapters=[LoRAConfig(2, train_mlp=False, train_unembed=False)] * 2,
    )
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
