"""Pack changes must preserve LoRA gradients, updates and prefix scores exactly."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import Tensor

from loom import DType, Microbatch, Parallelism, Trainer, TrainingConfig
from loom.engine import PackedDocuments
from loom.kernels.attention.cp_layout import (
    aligned_document_lengths,
    document_zigzag_spans,
)

from ._testing_batch_invariance import make_model

type _Check = Callable[[str, Parallelism], None]


def _worker(rank: int, url: str, layout: Parallelism, name: str, check: _Check) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", rank=rank, world_size=layout.num_gpus, init_method=url
    )
    try:
        check(name, layout)
    finally:
        dist.destroy_process_group()


def _distributed(tmp_path: Path, layout: Parallelism, name: str, check: _Check) -> None:
    mp.spawn(
        _worker,
        args=((tmp_path / "nccl").as_uri(), layout, name, check),
        nprocs=layout.num_gpus,
    )


def _run(
    name: str,
    layout: Parallelism,
    *packs: tuple[tuple[int, int], ...],
    target: int = 1,
    head_chunk_size: int = 128,
    masked: tuple[int, int] | None = None,
) -> dict:
    device = torch.device("cuda", torch.cuda.current_device())
    model = make_model(name, device)
    replica = dist.get_rank() // layout.cp if dist.is_initialized() else 0
    config = TrainingConfig(
        parallelism=layout,
        head_chunk_size=head_chunk_size,
        microbatch_tokens=4096,
        expert_compute=DType.MXFP4
        if name in ("gpt-oss-mxfp4", "gpt-oss-single")
        else DType.BF16,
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
                sr_seed=42 + replica,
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
        names = {p: key for key, p in model.named_parameters()}
        params = {names[p]: p for p in t._params[target]}
        grads = {}
        for key, p in params.items():
            assert p.grad is not None, key
            grads[key] = p.grad.detach().clone()
        if layout.ep > 1:
            # Each family of trainable experts should receive nonempty gradients.
            for prefix in (".expert_lora.", ".shared_expert.", ".shared_experts."):
                if any(prefix in key and p.requires_grad for p, key in names.items()):
                    active = [g.any() for key, g in grads.items() if prefix in key]
                    assert active and torch.stack(active).all(), prefix
        t.optim_step(max_grad_norm=0.1)
        state = {key: t.optimizer.state[p] for key, p in params.items()}
        assert all(state.values())
        return dict(
            scores=torch.cat(selected, dim=1), grads=grads, params=params, adam=state
        )


def _check_packing(name: str, layout: Parallelism) -> None:
    run = partial(_run, name, layout)
    source = dist.get_rank() // layout.cp if dist.is_initialized() else 0
    target = 0 if name == "gpt-oss-single" else 1
    a, b, c = (target, 113 + 12 * source), (target, 273), (target, 89 + 24 * source)
    expected = run((a,), (b,), (c,), target=target)

    # A masked document on the same adapter must not affect the update.
    if layout.ep == 1 or target == 0:
        masked = (target, 67)
        actual = run((a, masked, b, c), masked=masked, target=target)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    if target == 0:
        return

    other = (0, 41 + source * 132)
    frozen = (2, 207 - source * 100)
    if layout.ep > 1:
        # Independent EP sources may move their own microbatch boundaries.
        cases = (
            ((other, a, frozen, b, c),),
            ((a, frozen), (b, other, c)) if source else ((a, b, other), (frozen, c)),
            ((other,), (a, b, c)) if source else ((a, b, c), (frozen,)),
        )
    else:
        cases = (
            ((a, b, c),),
            ((other, a, frozen, b, (0, 75), c),),
            ((a, (0, 75), other), (b, frozen, c)),
            (((2, 31), (0, 2049), a, b), (c,)),
        )
        # Cover the implicit slot, an unchunked head and a plain row.
        doc = (0, 99)
        torch.testing.assert_close(
            run(((2, 131), doc, (1, 219)), target=0, head_chunk_size=0),
            run((doc,), target=0, head_chunk_size=0),
            rtol=0,
            atol=0,
        )
    for packs in cases:
        torch.testing.assert_close(run(*packs), expected, rtol=0, atol=0)


_CP2 = Parallelism(num_gpus=2, cp=2, fsdp=2)
_EP2 = Parallelism(num_gpus=2, ep=2, fsdp=2)
_CP_EP = Parallelism(num_gpus=2, cp=2, ep=2, fsdp=2)
_BLACKWELL = pytest.mark.gpu(sm=(100, 103))
_SM100 = pytest.mark.gpu(sm_min=100)
_FOUR = pytest.mark.gpu(count=4)

# Each prefix model also runs the gradient test with the same CP2 layout.
_PREFIX = [
    ("qwen3", _CP2),
    ("qwen3-fp8", _CP2),
    ("qwen3.5", _CP2),
    ("qwen3.5-moe", _CP_EP),
    ("gpt-oss", _CP_EP),
    pytest.param("qwen4", _CP_EP, marks=_SM100),
    pytest.param("inkling", Parallelism(num_gpus=2, cp=2, ep=2), marks=_SM100),
]


@pytest.mark.gpu(sm_min=90)
@pytest.mark.parametrize(
    "name",
    [
        "qwen3",
        "qwen3-fp8",
        "qwen3.5",
        "gpt-oss",
        pytest.param("inkling", marks=_SM100),
        pytest.param("gpt-oss-mxfp4", marks=_BLACKWELL),
        pytest.param("gpt-oss-single", marks=_BLACKWELL),
    ],
)
def test_packed_adapter_gradients(name: str) -> None:
    _check_packing(name, Parallelism())


@pytest.mark.gpu(count=2, dedicated=True, sm_min=90)
@pytest.mark.parametrize(
    ("name", "layout"),
    [
        *_PREFIX,
        pytest.param("qwen3.5", Parallelism(num_gpus=4, cp=4, fsdp=4), marks=_FOUR),
        pytest.param(
            "qwen3.5-moe",
            Parallelism(num_gpus=4, cp=2, ep=4, fsdp=4),
            marks=[_FOUR, _SM100],
        ),
        ("qwen3.5-reserved", _EP2),
        ("gpt-oss", _EP2),
        pytest.param("gpt-oss-single", _CP_EP, marks=_BLACKWELL),
        pytest.param("qwen4", _EP2, marks=_SM100),
        pytest.param("inkling", Parallelism(num_gpus=2, ep=2), marks=_SM100),
        pytest.param("kimi-k2", _EP2, marks=_BLACKWELL),
        *[
            pytest.param(model, _CP_EP, marks=_BLACKWELL)
            for model in ("kimi-k2", "kimi-k3", "glm-5.3", "glm-5.3-flash", "deepseek")
        ],
    ],
    ids=lambda arg: f"cp{arg.cp}-ep{arg.ep}" if isinstance(arg, Parallelism) else arg,
)
def test_distributed_packing(tmp_path: Path, name: str, layout: Parallelism) -> None:
    _distributed(tmp_path, layout, name, _check_packing)


def _check_prefix(name: str, layout: Parallelism) -> None:
    rank = dist.get_rank()
    device = torch.device("cuda", rank)
    config = TrainingConfig(
        parallelism=layout, head_chunk_size=128, microbatch_tokens=2048
    )
    with Trainer(make_model(name, device), config) as trainer:

        def scores(n: int) -> Tensor:
            ids = ((torch.arange(n, device=device) * 19 + 13) % 1024)[None]
            batch = Microbatch(ids, adapter_slots=ids.new_tensor([1]))
            output = trainer.forward(batch)
            lengths = aligned_document_lengths((n,), 4)
            spans = document_zigzag_spans(lengths, 2, rank)
            owned = torch.cat([torch.arange(i, j, device=device) for i, j in spans])
            full = output.new_zeros(sum(lengths))
            full[owned] = output[0]
            dist.all_reduce(full)
            return full[: n - 1]

        # Vary the cut inside a recurrent chunk, across an attention
        # tile and past the sliding window. Compare real predictions.
        expected = scores(1545)
        assert expected.isfinite().all() and expected.count_nonzero()
        for n in (65, 127, 129, 273, 513, 1031, 1438):
            torch.testing.assert_close(scores(n), expected[: n - 1], atol=0, rtol=0)


@pytest.mark.gpu(sm=(100, 103), count=2, dedicated=True)
@pytest.mark.parametrize(("name", "layout"), _PREFIX)
def test_prefix_scores(tmp_path: Path, name: str, layout: Parallelism) -> None:
    _distributed(tmp_path, layout, name, _check_prefix)


@pytest.mark.gpu(sm=(100, 103))
@pytest.mark.parametrize("rounding", ["stochastic", "nearest"])
@pytest.mark.parametrize("compute", [DType.MXFP4, DType.NVFP4])
def test_expert_rounding_seed_controls_only_gradients(
    rounding: str, compute: DType
) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    model = make_model("gpt-oss-mxfp4", device)
    config = TrainingConfig(
        expert_compute=compute, expert_grad_rounding=rounding, microbatch_tokens=256
    )
    ids = torch.arange(113, device=device)[None]
    with Trainer(model, config) as trainer:
        assert trainer.moe_cuda_graph_max_tokens == 256
        assert (
            model.precision_metrics(config, pretrained=False)["expert_grad_rounding"]
            == rounding
        )

        def gradients(batch: Microbatch) -> torch.Tensor:
            trainer.zero_grad()
            trainer.forward_backward(batch)
            return torch.cat(
                [p.grad.flatten() for p in trainer._params[0] if p.grad is not None]
            )

        first = Microbatch(ids, sr_seed=123)
        second = Microbatch(ids, sr_seed=124)
        mixed = Microbatch(
            torch.cat((ids, ids[:, :41]), dim=1),
            packed=PackedDocuments.from_lengths((113, 41), device),
            adapter_slots=ids.new_tensor([0, 1]),
            sr_seed=124,
        )
        assert torch.equal(trainer.forward(first), trainer.forward(mixed)[:, :113])
        target = gradients(first)
        assert torch.equal(target, gradients(second)) == (rounding == "nearest")
        assert torch.equal(target, gradients(first))
        if rounding == "stochastic":
            unseeded = Microbatch(ids)
            assert not torch.equal(gradients(unseeded), gradients(unseeded))
