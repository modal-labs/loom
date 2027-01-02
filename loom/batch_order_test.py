from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import torch

from loom import IGNORE_INDEX
from loom._testing import build_test_gpt_oss
from loom.batch_order import order_adapter_microbatches
from loom.engine import Microbatch, PackedDocuments, prepare_microbatch
from loom.kernels.attention._testing import reference_attention
from loom.layers.lora_config import LoRAConfig


def test_adapter_packing_respects_cp_alignment() -> None:
    # The first pack sets a six-token cap, or eight after CP alignment.
    packed = PackedDocuments.from_lengths((3, 3), "cpu")
    batches = [
        Microbatch(
            torch.arange(6)[None], packed=packed, adapter_slots=torch.tensor([1, 0])
        ),
        Microbatch(torch.arange(4)[None], adapter_slots=torch.tensor([0])),
    ]
    assert order_adapter_microbatches(batches)[1] == [(1,), (2,), (0,)]
    assert order_adapter_microbatches(batches, cp_alignment=4)[1] == [(1, 2), (0,)]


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

    def token_rows(batch: Microbatch) -> torch.Tensor:
        assert batch.packed is not None and batch.loss_mask is not None
        assert batch._token_slots is not None
        return torch.cat(
            (
                batch.input_ids,
                batch.loss_mask,
                batch.packed.position_ids,
                batch._token_slots,
            )
        )

    docs = [doc for b in original for doc in token_rows(b).split((7, 3), dim=1)]
    for batch, indices in zip(ordered, groups, strict=True):
        assert batch.sr_seed == 8
        assert batch.input_ids.numel() <= 10
        expected = torch.cat([docs[i] for i in indices], dim=1)
        assert torch.equal(token_rows(batch), expected)
    slots = torch.cat([token_rows(b)[-1] for b in ordered])
    assert torch.equal(slots, slots.sort().values)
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


def test_rectangular_packing_separates_widths_before_cp_padding() -> None:
    batches = [
        Microbatch(torch.arange(2 * w).view(2, w), adapter_slots=torch.tensor([1, 0]))
        for w in (3, 4)
    ]
    # Both widths round to four, but stacking the original rows would fail.
    _, packs = order_adapter_microbatches(batches, cp_alignment=4)
    assert packs == [(1,), (3,), (0,), (2,)]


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

    from loom.optimizer import AdamW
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

    def trace(inputs: list[Microbatch], lengths: list[tuple[int, ...]]) -> list[dict]:
        capture_trace(
            model,
            AdamW(model.parameters(), lr=0.0),
            inputs,
            path=path,
            activities="cpu",
            mode="phases",
            sequence_lengths=lengths,
        )
        events = json.loads(path.read_text())["traceEvents"]
        return [e["args"] for e in events if e["name"] == "loom.forward"]

    phases = trace(batches, [(7, 3), (7, 2)])
    assert [p["real_input_tokens"] for p in phases] == [7, 10, 2]

    dummy = Microbatch(
        torch.tensor([[1, 2]]),
        torch.tensor([[False, False]]),
        adapter_slots=torch.tensor([1]),
    )
    sorted_batches, _ = order_adapter_microbatches(batches)
    last = trace([*sorted_batches, dummy], [(7,), (7, 3), (2,), (0,)])[-1]
    counts = last["sequences"], last["real_input_tokens"], last["processed_tokens"]
    assert counts == (0, 0, 2)
