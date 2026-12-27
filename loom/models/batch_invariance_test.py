"""Packed scoring and training must match standalone documents and causal prefixes."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import Tensor

from loom import DType, Microbatch, Parallelism, Trainer, TrainingConfig
from loom._testing import full_logits
from loom.engine import PackedDocuments
from loom.train import ActivationCheckpointing

from ._testing_batch_invariance import make_model


def _worker(
    rank: int,
    url: str,
    layout: Parallelism,
    name: str,
    prefix: bool,
    precision: DType | None,
) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", rank=rank, world_size=layout.num_gpus, init_method=url
    )
    try:
        if precision is None:
            _check_packing(name, layout, prefix=prefix)
        else:
            _check_full_finetuning(name, layout, precision)
    finally:
        dist.destroy_process_group()


def _distributed(
    tmp_path: Path,
    layout: Parallelism,
    name: str,
    *,
    prefix: bool = False,
    precision: DType | None = None,
) -> None:
    mp.spawn(
        _worker,
        args=((tmp_path / "nccl").as_uri(), layout, name, prefix, precision),
        nprocs=layout.num_gpus,
    )


def _check_packing(name: str, layout: Parallelism, *, prefix: bool = False) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    source = dist.get_rank() // layout.cp if dist.is_initialized() else 0
    single = name == "gpt-oss-single"
    target = 0 if single else 1
    config = TrainingConfig(
        parallelism=layout,
        head_chunk_size=128,
        microbatch_tokens=4096,
    )
    with Trainer(make_model(name, device), config) as trainer:

        def scores(
            *docs: tuple[int, int], check_training: bool = False
        ) -> tuple[Tensor, ...]:
            slots, lengths = zip(*docs, strict=True)
            tokens = torch.cat(
                [
                    (torch.arange(n, device=device) * 19 + slot * 71 + source * 173)
                    % 1024
                    for slot, n in docs
                ]
            )[None]
            batch = Microbatch(
                tokens,
                packed=PackedDocuments.from_lengths(lengths, device)
                if len(docs) > 1
                else None,
                adapter_slots=tokens.new_tensor(
                    slots, dtype=torch.int32 if source else torch.int64
                )
                if any(slots)
                else None,
            )
            result = trainer.forward(batch)
            if check_training:
                trained = trainer.forward_backward(batch)
                torch.testing.assert_close(
                    trained.logprobs, result.logprobs, rtol=0, atol=0
                )
            # Score masks zero internal boundaries. The last one is omitted.
            output = torch.nn.functional.pad(result.logprobs, (0, 1))
            return output.split(lengths, dim=1)

        a, b = (target, 113 + 12 * source), (target, 273)
        expected = (scores(a)[0], scores(b)[0])
        assert all(s.isfinite().all() and s.count_nonzero() for s in expected)
        torch.testing.assert_close(
            scores(a, b, check_training=single), expected, rtol=0, atol=0
        )
        if single:
            return
        # Each EP source changes lengths and moves its own microbatch boundary.
        other, frozen = (0, 41 + source * 132), (2, 207 - source * 100)
        mixed = scores(other, a, frozen, b, (0, 75), check_training=True)
        torch.testing.assert_close((mixed[1], mixed[3]), expected, rtol=0, atol=0)
        first = scores(a, frozen)[0] if source else scores((0, 2049), a)[1]
        last = scores((0, 75), b)[1] if source else scores(b, other)[0]
        torch.testing.assert_close((first, last), expected, rtol=0, atol=0)

        if prefix:
            _check_prefix(trainer, device)


def _check_prefix(trainer: Trainer, device: torch.device) -> None:
    def scores(n: int) -> Tensor:
        ids = ((torch.arange(n, device=device) * 19 + 13) % 1024)[None]
        batch = Microbatch(ids, adapter_slots=ids.new_tensor([1]))
        return trainer.forward(batch).logprobs[0]

    # Vary the cut inside a recurrent chunk, across an attention
    # tile and past the sliding window. Compare real predictions.
    expected = scores(1545)
    assert expected.isfinite().all() and expected.count_nonzero()
    for n in (65, 127, 129, 273, 513, 1031, 1438):
        torch.testing.assert_close(scores(n), expected[: n - 1], atol=0, rtol=0)


def _check_full_finetuning(name: str, layout: Parallelism, precision: DType) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    model = make_model(name, device, full_finetuning=True)
    # Score and train the individual documents with graphs and the pack eagerly.
    lengths = (512, 513)
    config = TrainingConfig(
        parallelism=layout,
        training_precision=precision,
        head_chunk_size=128,
        microbatch_tokens=sum(lengths),
        moe_cuda_graph_max_tokens=1024,
    )
    ids = torch.randint(1024, (1, sum(lengths)), device=device)
    batches = [Microbatch(doc) for doc in ids.split(lengths, dim=1)]
    batches.append(
        Microbatch(ids, packed=PackedDocuments.from_lengths(lengths, device))
    )
    with Trainer(model, config) as trainer:
        assert model.mxfp8_training == (precision == DType.MXFP8)
        scored = [full_logits(trainer, batch) for batch in batches]
        trained = [full_logits(trainer, batch, backward=True) for batch in batches]

    # Finish all EP collectives before reporting a mismatch on either rank.
    separate = torch.cat(scored[:-1], dim=1)
    assert separate.isfinite().all() and separate.count_nonzero()
    torch.testing.assert_close(scored[-1], separate, atol=0, rtol=0)
    torch.testing.assert_close(trained, scored, atol=0, rtol=0)


_CP2 = Parallelism(num_gpus=2, cp=2, fsdp=2)
_EP2 = Parallelism(num_gpus=2, ep=2, fsdp=2)
_CP_EP = Parallelism(num_gpus=2, cp=2, ep=2, fsdp=2)
_BLACKWELL = pytest.mark.gpu(sm=(100, 103))
_SM100 = pytest.mark.gpu(sm_min=100)
_FOUR = pytest.mark.gpu(count=4)


def _layout_id(arg: str | Parallelism) -> str:
    return f"cp{arg.cp}-ep{arg.ep}" if isinstance(arg, Parallelism) else arg


@pytest.mark.gpu(sm_min=90)
@pytest.mark.parametrize(
    "precision", [DType.BF16, pytest.param(DType.MXFP8, marks=_BLACKWELL)]
)
@pytest.mark.parametrize(
    "name",
    [
        "gpt-oss",
        "qwen3",
        "qwen3.5",
        "qwen3.5-moe",
        "muse-glimmer-1.5",
        "qwen4",
    ],
)
def test_full_finetuning_packing(name: str, precision: DType) -> None:
    # Different models and grad modes can exhaust Dynamo's per-function
    # cache for the shared attention gate in a single pytest worker.
    torch.compiler.reset()
    _check_full_finetuning(name, Parallelism(), precision)


@pytest.mark.gpu(count=2, dedicated=True, sm=(100, 103))
@pytest.mark.parametrize("precision", [DType.BF16, DType.MXFP8])
def test_glm_flash_full_finetuning_packing(tmp_path: Path, precision: DType) -> None:
    _distributed(
        tmp_path, Parallelism(num_gpus=2, ep=2), "glm-5.3-flash", precision=precision
    )


@pytest.mark.gpu(count=2, dedicated=True, sm_min=90)
@pytest.mark.parametrize(
    ("name", "layout"),
    [
        ("qwen3", _CP2),
        ("qwen3-fp8", _CP2),
        ("qwen3.5", _CP2),
        ("muse-glimmer-1.5", _CP2),
        ("qwen3.5-moe", _CP_EP),
        ("gpt-oss", _CP_EP),
        pytest.param("qwen4", _CP_EP, marks=_SM100),
        pytest.param("glm-5.4", _CP_EP, marks=_BLACKWELL),
        pytest.param("inkling", Parallelism(num_gpus=2, cp=2, ep=2), marks=_SM100),
    ],
    ids=_layout_id,
)
def test_distributed_packing_and_prefix(
    tmp_path: Path, name: str, layout: Parallelism
) -> None:
    # Blackwell can check causal prefixes on the same CP2 trainer and process group.
    _distributed(
        tmp_path,
        layout,
        name,
        prefix=torch.cuda.get_device_capability() in ((10, 0), (10, 3)),
    )


@pytest.mark.gpu(sm_min=90)
@pytest.mark.parametrize(
    "name",
    [
        "qwen3",
        "qwen3-fp8",
        "qwen3.5",
        "muse-glimmer-1.5",
        "gpt-oss",
        pytest.param("inkling", marks=_SM100),
        pytest.param("gpt-oss-mxfp4", marks=_BLACKWELL),
        pytest.param("mistral5", marks=_BLACKWELL),
        pytest.param("ergo", marks=_BLACKWELL),
        pytest.param("gpt-oss-single", marks=_BLACKWELL),
    ],
)
def test_packed_adapter_scores(name: str) -> None:
    _check_packing(name, Parallelism())


@pytest.mark.gpu(count=2, dedicated=True, sm_min=90)
@pytest.mark.parametrize(
    ("name", "layout"),
    [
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
        pytest.param(
            "glm-5.3",
            Parallelism(num_gpus=4, cp=2, ep=2, fsdp=4),
            marks=[_FOUR, _BLACKWELL],
        ),
        pytest.param("glm-5.4", _CP2, marks=_BLACKWELL),
        pytest.param("mistral5", _CP_EP, marks=_BLACKWELL),
        pytest.param("ergo", _CP_EP, marks=_BLACKWELL),
        *[
            pytest.param(model, _CP_EP, marks=_BLACKWELL)
            for model in ("kimi-k2", "kimi-k3", "glm-5.3", "glm-5.3-flash", "deepseek")
        ],
    ],
    ids=_layout_id,
)
def test_distributed_packing(tmp_path: Path, name: str, layout: Parallelism) -> None:
    _distributed(tmp_path, layout, name)


@pytest.mark.gpu(sm=(100, 103))
@pytest.mark.parametrize("rounding", ["stochastic", "nearest"])
@pytest.mark.parametrize("name", ["gpt-oss-mxfp4", "kimi-k2", "glm-5.4"])
def test_expert_rounding_seed_controls_only_gradients(rounding: str, name: str) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    model = make_model(name, device)
    config = TrainingConfig(expert_grad_rounding=rounding, microbatch_tokens=256)
    ids = torch.arange(113, device=device)[None]
    with Trainer(model, config) as trainer:
        assert trainer.moe_cuda_graph_max_tokens == 256
        assert (
            model.precision_metrics(config, pretrained=False)["expert_grad_rounding"]
            == rounding
        )
        if name == "glm-5.4":
            shared = model.get_submodule(
                "model.language_model.layers.0.mlp.shared_experts.up_proj"
            )
            assert (shared.grad_key is not None) == (rounding == "stochastic")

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
        assert torch.equal(
            full_logits(trainer, first), full_logits(trainer, mixed)[:, :113]
        )
        cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state(device)
        target = gradients(first)
        assert torch.equal(target, gradients(second)) == (rounding == "nearest")
        assert torch.equal(target, gradients(first))
        if rounding == "stochastic":
            unseeded = Microbatch(ids)
            assert not torch.equal(gradients(unseeded), gradients(unseeded))
        trainer.optim_step()
        assert torch.equal(torch.get_rng_state(), cpu_rng)
        assert torch.equal(torch.cuda.get_rng_state(device), cuda_rng)


@pytest.mark.gpu(sm=(100, 103))
@pytest.mark.parametrize("name", ["mistral5", "muse-glimmer-1.5", "glm-5.4", "ergo"])
@pytest.mark.parametrize(
    "policy",
    [
        ActivationCheckpointing.PREACT_MXFP8,
        ActivationCheckpointing.LAYER,
        ActivationCheckpointing.LAYER_OFFLOAD,
    ],
)
def test_packed_update_replay(name: str, policy: ActivationCheckpointing) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    batch = Microbatch(
        input_ids=(torch.arange(386, device=device) * 19 % 1024)[None],
        packed=PackedDocuments.from_lengths((113, 273), device),
        adapter_slots=torch.tensor([0, 1], device=device),
        sr_seed=123,
    )

    def run(checkpointing: ActivationCheckpointing) -> tuple[Tensor, ...]:
        config = TrainingConfig(
            microbatch_tokens=512, activation_checkpointing=checkpointing
        )
        model = make_model(name, device)
        with Trainer(model, config) as trainer:
            loss = trainer.forward_backward(batch).loss
            params = [p for p in model.parameters() if p.grad is not None]
            grads = torch.cat([p.grad.flatten() for p in params if p.grad is not None])
            before = torch.cat([p.detach().flatten() for p in params])
            trainer.optim_step()
            updated = torch.cat([p.detach().flatten() for p in params])
            assert torch.isfinite(grads).all()
            assert not torch.equal(before, updated)
            return loss, grads, updated

    # Moving layer inputs to the host must also preserve the on-device update.
    reference = (
        ActivationCheckpointing.LAYER
        if policy is ActivationCheckpointing.LAYER_OFFLOAD
        else policy
    )
    first, second = run(reference), run(policy)
    for a, b in zip(first, second, strict=True):
        assert torch.equal(
            a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8)
        )
