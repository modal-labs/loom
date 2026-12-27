"""Serial oracle for data, context and expert sharding in a single update."""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from unittest.mock import call, patch

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor

from loom._sft import train_step
from loom._testing import build_test_gpt_oss, reference_ep, run_cpu_workers
from loom.engine import Microbatch
from loom.kernels.attention._testing import reference_attention
from loom.layers import LoRALinear
from loom.layers.lora_config import LoRAConfig
from loom.models.gpt_oss.model import GptOss
from loom.models.gpt_oss.packed_test import make_packed
from loom.parallelism import ExpertParallel, Parallelism, expert_shards
from loom.parameter_policy import configure_parameter_numerics
from loom.train import temporary_update, training_optimizer
from loom.training_state import TrainingState


class _CustomModel(torch.nn.Module):
    """EP ownership is declared independently of module names or bank hooks."""

    def __init__(self, ep: ExpertParallel) -> None:
        super().__init__()
        self.expert_parallel = ep
        self.bank = torch.nn.Linear(2, 4, bias=False)
        self.dense = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        # Qwen3.5 keeps trainable FP32 vectors beside its BF16 matrices.
        self.gain = torch.nn.Parameter(torch.ones(4))
        torch.nn.init.constant_(self.bank.weight, ep.group.rank() + 1)
        torch.nn.init.eye_(self.dense.weight)

    def expert_sharded_parameters(self) -> tuple[torch.nn.Parameter, ...]:
        return tuple(self.bank.parameters())

    def forward(self, rows: torch.Tensor) -> torch.Tensor:
        return self.dense(self.bank(rows).bfloat16()).float() * self.gain


def _custom_owner(rank: int, root: Path) -> None:
    layout = Parallelism(num_gpus=2, ep=2, fsdp=2)
    dist.init_process_group(
        "gloo", init_method=(root / "store").as_uri(), rank=rank, world_size=2
    )
    try:
        ep = layout.create_expert_groups()
        assert ep is not None
        model = _CustomModel(ep)
        owner = model.bank.weight
        policies = configure_parameter_numerics(model, parallelism=layout)
        assert policies["bank.weight"].forward_all_gather is None
        layout.configure_fsdp(model)
        assert model.bank.weight is owner
        assert isinstance(model.dense.weight, DTensor)
        assert not isinstance(model.gain, DTensor)
        out = model(torch.ones(1, 2))
        torch.testing.assert_close(out, torch.full_like(out, 2 * (rank + 1)))
        out.sum().backward()
        torch.testing.assert_close(owner.grad, torch.ones_like(owner))
        torch.testing.assert_close(model.gain.grad, out.detach().squeeze(0))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_fsdp_does_not_combine_unrelated_expert_owners(tmp_path: Path) -> None:
    run_cpu_workers(_custom_owner, tmp_path)


@reference_attention()
def _input_embedding(rank: int, root: Path) -> None:
    layout = Parallelism(num_gpus=2, fsdp=2)
    dist.init_process_group(
        "gloo", init_method=(root / "store").as_uri(), rank=rank, world_size=2
    )
    try:
        for lora_rank, tied in ((4, False), (4, True), (0, False), (0, True)):
            torch.manual_seed(71)
            model = build_test_gpt_oss(lora_rank=lora_rank)
            if tied:
                model.backbone.config.tie_word_embeddings = True
                model.tie_weights()
            head = model.lm_head.weight
            layout.configure_fsdp(model)
            embedding = model.input_embedding()
            separate = not tied
            assert isinstance(embedding, FSDPModule) == separate
            if lora_rank:
                assert model.lm_head.weight is head
            else:
                assert isinstance(model.lm_head.weight, DTensor)
            assert isinstance(embedding.weight, DTensor) == (separate or not lora_rank)
            assert (embedding.weight is model.lm_head.weight) == tied

            def check_resharded(_module: torch.nn.Module, _args: tuple) -> None:
                assert isinstance(embedding.weight, DTensor) == separate

            # Look up only rows owned by the other rank so a local embedding
            # gradient must have come through reduce-scatter.
            ids = torch.arange(8).view(1, -1) + (1 - rank) * (
                embedding.num_embeddings // 2
            )
            with (
                model.decoder_layers()[0].register_forward_pre_hook(check_resharded),
                patch.object(
                    dist, "all_gather_single", wraps=dist.all_gather_single
                ) as gather,
            ):
                model(ids, head_chunk_size=4).sum().backward()
            # Only the standalone table has a gather of exactly this size.
            # The first block must not prefetch it again during backward.
            sizes = [c.args[0].nbytes for c in gather.call_args_list]
            assert sizes.count(embedding.weight.nbytes) == int(separate)
            if not lora_rank:
                grad = embedding.weight.grad
                assert isinstance(grad, DTensor)
                assert grad.to_local().count_nonzero()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_fsdp_gathers_untied_embedding_once(tmp_path: Path) -> None:
    run_cpu_workers(_input_embedding, tmp_path)


def _batches(replica: int) -> list[Microbatch]:
    # Different documents and target counts along the weight sharding axis.
    ids = torch.arange(16).view(1, -1) + 17 * replica
    return [
        Microbatch(ids[:, :9]),
        Microbatch(ids[:, 9:], ids[:, 9:] > 11),
    ]


def _check_expert_resume(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    mesh: Parallelism,
    root: Path,
) -> None:
    """Reuse the four-rank training oracle to reshard experts in both directions."""

    def experts(state: TrainingState) -> dict:
        def full(value: torch.Tensor) -> torch.Tensor:
            return value.full_tensor() if isinstance(value, DTensor) else value

        owned = expert_shards(state.model)
        return {
            name: (
                full(p),
                {k: full(t) for k, t in state.optimizer.state.get(p, {}).items()},
            )
            for name, p in state.model.named_parameters()
            if p in owned
        }

    source = TrainingState(model, optimizer, step=1)
    expected = experts(source)
    for layout in (replace(mesh, fsdp=1), mesh):
        path = root / f"restore-fsdp-{layout.fsdp}"
        dcp.save({"train": source}, checkpoint_id=path)
        target = build_test_gpt_oss(lora_rank=4)
        layout.configure_experts(target)
        restored = TrainingState(
            *training_optimizer(target, torch.device("cpu"), 0.001, parallelism=layout)
        )
        dcp.load({"train": restored}, checkpoint_id=path)
        assert restored.step == 1
        torch.testing.assert_close(experts(restored), expected, rtol=0, atol=0)
        source = restored


def _check_packed_resume(mesh: Parallelism, root: Path) -> None:
    """Restore packed components from E-FSDP into the corresponding EP owner."""

    def model() -> GptOss:
        # The training case above already round-trips expert AdamW moments.
        # Keep just attention adapters here to exercise the frozen packed weights.
        net = build_test_gpt_oss(
            lora_adapters=[LoRAConfig(4, train_mlp=False, train_unembed=False)]
        )
        for layer in net.backbone.layers:
            layer.mlp.experts = make_packed(net.backbone.config)
        return net

    def state(net: GptOss, layout: Parallelism) -> TrainingState:
        layout.configure_experts(net)
        job = TrainingState(
            *training_optimizer(net, torch.device("cpu"), 0.001, parallelism=layout)
        )
        for bank in net.expert_banks():
            assert bank.native.reload == (layout.efsdp > 1)
        return job

    torch.manual_seed(17)
    source = model()
    expected = {
        k: t.chunk(mesh.ep)[dist.get_rank() % mesh.ep]
        for k, t in source.state_dict().items()
        if k.endswith(("_blocks", "_scales"))
    }
    path = root / "packed"
    dcp.save({"train": state(source, mesh)}, checkpoint_id=path)
    restored = state(model(), replace(mesh, fsdp=1))
    dcp.load({"train": restored}, checkpoint_id=path)
    actual = restored.model.state_dict()
    assert expected
    for key, part in expected.items():
        torch.testing.assert_close(actual[key], part, rtol=0, atol=0)


@reference_attention()
@reference_ep()
def _compare(rank: int, root: Path) -> None:
    mesh = Parallelism(num_gpus=4, fsdp=4, cp=2, ep=2)
    dist.init_process_group(
        "gloo",
        init_method=(root / "store").as_uri(),
        rank=rank,
        world_size=mesh.num_gpus,
        timeout=timedelta(seconds=60),
    )
    try:
        cp = mesh.create_context_group()
        torch.manual_seed(71)
        model = build_test_gpt_oss(lora_rank=4)
        torch.manual_seed(71)
        reference = build_test_gpt_oss(lora_rank=4)
        # Make one EP owner empty in the first group while its E-FSDP peer
        # receives tokens, forcing a matching zero-gradient reduction.
        with torch.no_grad():
            for net in (model, reference):
                layer = net.backbone.layers[0]
                net.backbone.embed_tokens.weight[:16, 0] = 1
                net.backbone.embed_tokens.weight[16:, 0] = -1
                layer.self_attn.o_proj.weight.zero_()
                layer.mlp.router.weight.zero_()
                layer.mlp.router.weight[:2, 0] = 1
                layer.mlp.router.weight[2:, 0] = -1
        mesh.configure_experts(model, tokens_per_rank=16)
        assert model.expert_parallel is not None
        undeclared = _CustomModel(model.expert_parallel)
        with pytest.raises(ValueError, match="expert_banks"):
            mesh.configure_fsdp(undeclared)
        assert not any(isinstance(m, FSDPModule) for m in undeclared.modules())
        with patch.object(
            FSDPModule,
            "set_modules_to_forward_prefetch",
            autospec=True,
            side_effect=FSDPModule.set_modules_to_forward_prefetch,
        ) as prefetch:
            runner, optimizer = training_optimizer(
                model, torch.device("cpu"), 0.001, parallelism=mesh
            )
        first, second = model.decoder_layers()
        bank0, bank1 = model.expert_banks()
        assert prefetch.call_args_list == [
            call(first, [bank0]),
            call(bank0, [second]),
            call(second, [bank1]),
        ]
        assert isinstance(model.lm_head, LoRALinear)
        dense = model.lm_head.lora_B.weight
        assert isinstance(dense, DTensor)
        assert dense.to_local().numel() * mesh.fsdp == dense.numel()
        inputs = _batches(rank // mesh.cp)
        before = dense.to_local().detach().clone()
        with temporary_update(runner, optimizer) as scratch:
            train_step(runner, scratch, inputs, context_group=cp, head_chunk_size=3)
        torch.testing.assert_close(dense.to_local(), before, atol=0, rtol=0)
        assert not optimizer.state

        # Avoid magnifying tiny reduction differences in the first AdamW updates.
        for group in optimizer.param_groups:
            group["eps"] = 1e-4
        serial = torch.optim.AdamW(reference.parameters(), lr=0.001, eps=1e-4)
        # Two steps move per-expert factors off zero so shared expert gradients
        # are also nonzero when compared across EP, FSDP and CP.
        for _ in range(2):
            ref = train_step(
                reference, serial, _batches(0) + _batches(1), head_chunk_size=3
            )
            actual = train_step(
                runner, optimizer, inputs, context_group=cp, head_chunk_size=3
            )
        assert actual.target_tokens == ref.target_tokens
        assert actual.loss == pytest.approx(ref.loss, abs=2e-6)
        assert actual.grad_norm == pytest.approx(ref.grad_norm, rel=3e-5)
        assert isinstance(optimizer.state[dense]["exp_avg"], DTensor)
        adapter = model.backbone.layers[0].mlp.experts.expert_lora
        assert adapter is not None
        for name, param in adapter.named_parameters(recurse=False):
            assert param.grad is not None and param.grad.count_nonzero(), name
        expert = adapter.up_B
        assert isinstance(expert, DTensor)
        assert expert.to_local().numel() * mesh.efsdp == expert.numel()
        owners = set(model.expert_sharded_parameters())
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            full = reference.get_parameter(name)
            for value, expected in ((p.grad, full.grad), (p, full)):
                if isinstance(value, DTensor):
                    value = value.full_tensor()
                if p in owners:
                    assert expected is not None
                    expected = expected.chunk(mesh.ep)[rank % mesh.ep]
                torch.testing.assert_close(
                    value, expected, atol=2e-6, rtol=5e-5, msg=name
                )
        _check_expert_resume(model, optimizer, mesh, root)
        _check_packed_resume(mesh, root)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_fsdp_cp_ep_matches_serial_adamw(tmp_path: Path) -> None:
    run_cpu_workers(_compare, tmp_path, nprocs=4)


@reference_attention()
def _head_only_peer(rank: int, root: Path) -> None:
    from transformers import Qwen3Config

    from loom.models.qwen3.model import Qwen3
    from loom.train import Trainer, TrainingConfig

    torch.set_num_threads(1)
    torch.manual_seed(238)
    dist.init_process_group(
        "gloo",
        init_method=(root / "store").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        config = Qwen3Config(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            head_dim=16,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_hidden_layers=2,
        )
        model = Qwen3(config, device="cpu", dtype=torch.float32)
        model.attach_adapters(
            (LoRAConfig(4, train_attn=False, train_mlp=False), LoRAConfig(4))
        )
        layout = Parallelism(num_gpus=2, fsdp=2)
        with Trainer(model, TrainingConfig(parallelism=layout)) as trainer:
            # Rank zero trains only the head and has one fewer document.
            # Both ranks must join every decoder backward gather.
            ids = torch.arange(8 * (rank + 1)).view(-1, 8)
            batch = Microbatch(ids, adapter_slots=torch.full((len(ids),), rank))
            trainer.forward_backward(batch)
            for slot in range(2):
                assert trainer.optim_step(slot=slot).grad_norm > 0
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_fsdp_head_only_adapter_on_one_peer(tmp_path: Path) -> None:
    run_cpu_workers(_head_only_peer, tmp_path)
