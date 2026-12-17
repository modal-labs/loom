"""A packed adapter's gradients must depend only on its own documents."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import Tensor

from loom import DType, Microbatch, Parallelism, Trainer, TrainingConfig
from loom.engine import PackedDocuments
from loom.kernels.attention.cp_layout import aligned_document_lengths

from .base import Model

type ModelFactory = Callable[[torch.device], Model]


def _run(
    layout: Parallelism,
    *packs: tuple[tuple[int, int], ...],
    factory: ModelFactory,
    target: int = 1,
    head_chunk_size: int = 128,
    masked: tuple[int, int] | None = None,
    expert_compute: DType = DType.BF16,
) -> dict[str, Tensor]:
    device = torch.device("cuda", torch.cuda.current_device())
    model = factory(device)
    replica = torch.cuda.current_device() // layout.cp
    config = TrainingConfig(
        parallelism=layout,
        head_chunk_size=head_chunk_size,
        microbatch_tokens=4096,
        expert_compute=expert_compute,
    )
    with Trainer(model, config) as t:
        selected = []
        for docs in packs:
            slots, lengths = zip(*docs, strict=True)
            tokens = torch.cat(
                [
                    (torch.arange(n, device=device) * 19 + slot * 71 + replica * 173)
                    % 1024
                    for slot, n in docs
                ]
            )[None]
            loss_mask = tokens % 5 != 0
            for doc, mask in zip(docs, loss_mask.split(lengths, dim=1), strict=True):
                if doc == masked:
                    mask.zero_()
            batch = Microbatch(
                tokens,
                loss_mask=loss_mask,
                document_ids=tuple(
                    f"request-{replica}-{slot}-{n}/0" for slot, n in docs
                ),
                packed=PackedDocuments.from_lengths(lengths, device)
                if len(docs) > 1
                else None,
                adapter_slots=tokens.new_tensor(
                    slots, dtype=torch.int32 if replica else torch.int64
                )
                if any(slots)
                else None,
            )
            scores = t.forward(batch)
            if layout.cp > 1:
                lengths = aligned_document_lengths(lengths, 2 * layout.cp)
            elif head_chunk_size:
                # The final score is omitted, all other document ends are zero.
                scores = torch.nn.functional.pad(scores, (0, 1))
            widths = [n // layout.cp for n in lengths]
            pieces = zip(scores.split(widths, dim=1), docs, strict=True)
            selected.extend(
                s for s, doc in pieces if doc[0] == target and doc != masked
            )
            t.forward_backward(batch)
        names = {p: name for name, p in model.named_parameters()}
        results = {}
        for p in t._params[target]:
            assert p.grad is not None, names[p]
            results[f"grad/{names[p]}"] = p.grad.detach().clone()
        if layout.ep > 1:
            # Require gradients for each kind of trainable expert in this
            # architecture. Some have frozen experts or no shared MLP.
            for prefix in (".expert_lora.", ".shared_expert.", ".shared_experts."):
                if not any(
                    prefix in name and p.requires_grad for p, name in names.items()
                ):
                    continue
                grads = [g for key, g in results.items() if prefix in key]
                assert grads and torch.stack([g.any() for g in grads]).all(), prefix
        results["scores"] = torch.cat(selected, dim=1)
        t.optim_step(max_grad_norm=0.1)
        for p in t._params[target]:
            results[names[p]] = p.detach()
            assert t.optimizer.state[p], names[p]
            for key, value in t.optimizer.state[p].items():
                results[f"{key}/{names[p]}"] = value
        return results


def check_packing(
    layout: Parallelism, factory: ModelFactory, *, expert_compute: DType = DType.BF16
) -> None:
    run = partial(_run, layout, factory=factory, expert_compute=expert_compute)
    first, second, third = (1, 113), (1, 273), (1, 89)
    expected = run((first,), (second,), (third,))
    for packs in (
        ((first, second, third),),
        (((0, 41), first, (2, 207), second, (0, 75), third),),
        ((first, (0, 75), (0, 41)), (second, (2, 207), third)),
        (((2, 31), (0, 2049), first, second), (third,)),
    ):
        torch.testing.assert_close(run(*packs), expected, rtol=0, atol=0)

    # Even a document on the same adapter must leave the others alone
    # when it contributes no labels to the update.
    masked = (1, 67)
    torch.testing.assert_close(
        run((first, masked, second, third), masked=masked),
        expected,
        rtol=0,
        atol=0,
    )

    # Also cover the implicit slot, an unchunked head and a plain row.
    doc = (0, 99)
    torch.testing.assert_close(
        run(((2, 131), doc, (1, 219)), target=0, head_chunk_size=0),
        run((doc,), target=0, head_chunk_size=0),
        rtol=0,
        atol=0,
    )


def _check_ep(layout: Parallelism, rank: int, factory: ModelFactory) -> None:
    run = partial(_run, layout, factory=factory)
    # CP peers process the same pack. Independent EP sources may move
    # their own microbatch boundaries without moving any target across ranks.
    source = rank // layout.cp
    a, b, c = (1, 113 + 12 * source), (1, 273), (1, 89 + 24 * source)
    other = (0, 41 + source * 132)
    frozen = (2, 207 - source * 100)
    expected = run((a,), (b,), (c,))
    for packs in (
        ((other, a, frozen, b, c),),
        ((a, frozen), (b, other, c)) if source else ((a, b, other), (frozen, c)),
        ((other,), (a, b, c)) if source else ((a, b, c), (frozen,)),
    ):
        torch.testing.assert_close(run(*packs), expected, rtol=0, atol=0)


def _worker(
    rank: int, rendezvous: str, layout: Parallelism, factory: ModelFactory
) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", rank=rank, world_size=layout.num_gpus, init_method=rendezvous
    )
    try:
        if layout.ep > 1:
            _check_ep(layout, rank, factory)
        else:
            check_packing(layout, factory)
    finally:
        dist.destroy_process_group()


def check_distributed_packing(
    tmp_path: Path, layout: Parallelism, factory: ModelFactory
) -> None:
    mp.spawn(
        _worker,
        args=((tmp_path / "nccl").as_uri(), layout, factory),
        nprocs=layout.num_gpus,
    )
