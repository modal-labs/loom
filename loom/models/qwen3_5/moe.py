"""Qwen's routed SwiGLU experts and sigmoid-gated shared expert."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Protocol

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from loom.kernels.moe.router import gather_scores, softmax_topk
from loom.layers.expert_lora import ExpertLoRA
from loom.layers.moe import MoEPlan, MoEWorkspace, build_moe_plan, run_moe
from loom.numerics import DType

from ..base import Model, _count_expert_rows
from .mlp import MLP, MLPConfig

if TYPE_CHECKING:
    from loom.engine import PackedDocuments
    from loom.layers.lora_config import LoRAConfig
    from loom.parallelism import ContextShard, ExpertParallel
    from loom.train import TrainingConfig


class MoEConfig(MLPConfig, Protocol):
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int


class _ProjectionSlice(Protocol):
    def get_shape(self) -> list[int]: ...
    def __getitem__(self, index: slice) -> Tensor: ...


class _Router(nn.Module):
    def __init__(self, config: MoEConfig) -> None:
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.normalize = getattr(config, "norm_topk_prob", True)
        self.weight = nn.Parameter(
            torch.empty(config.num_experts, config.hidden_size), requires_grad=False
        )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        logits = F.linear(x, self.weight)
        scores, indices = softmax_topk(logits, self.top_k)
        if self.normalize:
            scores = scores / scores.sum(dim=-1, keepdim=True)
        return logits, scores.to(logits.dtype), indices


class Experts(nn.Module):
    """Each rank owns a contiguous range of experts. Gate and up alternate rows."""

    def __init__(
        self, config: MoEConfig, *, expert_range: tuple[int, int] | None = None
    ) -> None:
        super().__init__()
        self.total_experts = config.num_experts
        self.expert_range = expert_range or (0, config.num_experts)
        start, stop = self.expert_range
        if not 0 <= start < stop <= self.total_experts:
            raise ValueError("invalid Qwen expert range")
        self.hidden_size = h = config.hidden_size
        self.intermediate_size = i = config.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(
            torch.empty(stop - start, 2 * i, h), requires_grad=False
        )
        self.down_proj = nn.Parameter(
            torch.empty(stop - start, h, i), requires_grad=False
        )
        self.expert_lora: ExpertLoRA | None = None
        self.moe_plan: MoEPlan | None = None

    @property
    def num_experts(self) -> int:
        return self.down_proj.size(0)

    def load_projection(
        self, name: str, stored: _ProjectionSlice, *, device: torch.device
    ) -> None:
        """Read only the EP shard and interleave HF's [gate; up] once on load."""
        if name not in {"gate_up_proj", "down_proj"}:
            raise ValueError(f"unknown expert projection {name!r}")
        target = getattr(self, name)
        if tuple(stored.get_shape()) != (self.total_experts, *target.shape[1:]):
            raise ValueError(f"wrong checkpoint shape for expert projection {name}")
        shard = stored[slice(*self.expert_range)]
        if shard.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise ValueError(f"unsupported checkpoint dtype for {name}: {shard.dtype}")
        data = shard.to(device=device, dtype=target.dtype)
        if name == "gate_up_proj":
            data = (
                data.unflatten(1, (2, self.intermediate_size))
                .transpose(1, 2)
                .flatten(1, 2)
            )
        setattr(self, name, nn.Parameter(data, requires_grad=False))

    def sharded_leaves(self) -> Iterator[tuple[nn.Module, str]]:
        yield self, "gate_up_proj"
        yield self, "down_proj"
        if self.expert_lora is not None:
            for i in range(self.expert_lora.num_adapters):
                adapter = self.expert_lora.adapter_for_slot(i)
                for name in ("gate_B", "up_B", "down_A"):
                    yield adapter, name

    def shard(self, start: int, stop: int) -> None:
        if self.expert_range not in {(0, self.total_experts), (start, stop)}:
            raise ValueError("loaded Qwen expert range differs from the EP group")
        self.expert_range = start, stop
        for owner, name in self.sharded_leaves():
            param = getattr(owner, name)
            if param.size(0) == self.total_experts:
                local = param.detach()[start:stop].clone()
                setattr(
                    owner, name, nn.Parameter(local, requires_grad=param.requires_grad)
                )

    def forward(self, x: Tensor, indices: Tensor, scores: Tensor) -> Tensor:
        plan = self.moe_plan
        if plan is None:
            if self.num_experts != self.total_experts:
                raise RuntimeError(
                    "configure EP and its workspace before using sharded experts"
                )
            plan = build_moe_plan(
                x.device,
                ordered_bf16_sum=x.dtype == torch.bfloat16,
                save_preactivation=None,
            )
        factors, slots = (
            self.expert_lora.routed_factors(indices, plan.group)
            if self.expert_lora is not None
            else (None, None)
        )
        if plan.ordered_bf16_sum:
            # HF accumulates contributions in ascending expert order.
            indices, order = indices.sort(dim=1)
            scores = gather_scores(scores, order)
        return run_moe(
            plan,
            x,
            indices,
            scores,
            self.gate_up_proj,
            self.down_proj,
            lora=factors,
            adapter_slots=slots,
        )


def _add_shared(routed: Tensor, shared: Tensor, gate: Tensor) -> Tensor:
    if torch.compiler.is_compiling():
        for x in (routed, shared, gate):
            torch._dynamo.mark_static(x, -1)
    return routed + shared * gate


_compiled_add_shared = torch.compile(
    _add_shared, fullgraph=True, dynamic=True, options={"emulate_precision_casts": True}
)


class SparseMoE(nn.Module):
    def __init__(
        self, config: MoEConfig, *, expert_range: tuple[int, int] | None = None
    ) -> None:
        super().__init__()
        self.gate = _Router(config)
        self.experts = Experts(config, expert_range=expert_range)
        self.shared_expert = MLP(config, config.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(config.hidden_size, 1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        rows = x.reshape(-1, x.size(-1))
        shared = self.shared_expert(rows)
        # Keep sigmoid and the broadcast view outside the compiled multiply-add
        # to preserve PyTorch's sigmoid backward and gate-gradient reduction order.
        gate = self.shared_expert_gate(rows).sigmoid().expand_as(shared)
        _, scores, indices = self.gate(rows)
        routed = self.experts(rows, indices, scores)
        add_shared = _compiled_add_shared if x.is_cuda else _add_shared
        return add_shared(routed, shared, gate).reshape_as(x)


class SparseMoESupport(Model):
    """Share one execution plan and NVLink workspace across the sparse layers."""

    expert_adapter_format = "loom.expert_lora.v1"
    expert_parallel: ExpertParallel | None = None
    ep_backend: str | None = None
    peer_tokens_per_rank = 0
    _expert_backend = "auto"
    _expert_lora_capacity = 0

    def _moe_blocks(self) -> tuple[SparseMoE, ...]:
        return tuple(m for m in self.modules() if isinstance(m, SparseMoE))

    def expert_banks(self) -> tuple[Experts, ...]:
        return tuple(m.experts for m in self._moe_blocks())

    def expert_sharded_parameters(self) -> tuple[nn.Parameter, ...]:
        return tuple(
            getattr(owner, name)
            for bank in self.expert_banks()
            for owner, name in bank.sharded_leaves()
        )

    def attach_expert_lora(self, configs: tuple[LoRAConfig, ...]) -> None:
        ranks = tuple(c.rank if c.train_mlp else 0 for c in configs)
        if not any(ranks):
            return
        self._expert_lora_capacity = max(ranks)
        for bank in self.expert_banks():
            if bank.expert_lora is not None:
                raise ValueError("expert adapters already attached")
            # Initialize identically to EP1, then retain only this rank's expert rows.
            bank.expert_lora = ExpertLoRA(
                bank.hidden_size,
                bank.intermediate_size,
                bank.total_experts,
                self._expert_lora_capacity,
                bank.down_proj.device,
                num_adapters=len(ranks),
                slot_ranks=ranks,
            )
            if bank.num_experts != bank.total_experts:
                bank.shard(*bank.expert_range)
        self.lora_targets += (
            "experts.gate_proj",
            "experts.up_proj",
            "experts.down_proj",
        )

    def validate_adapter_snapshot(self, experts: set[str], dense: set[str]) -> None:
        blocks = [name for name, m in self.named_modules() if isinstance(m, SparseMoE)]
        if experts != {f"{p}.experts.expert_lora" for p in blocks} or not {
            f"{p}.shared_expert.{proj}_proj"
            for p in blocks
            for proj in ("gate", "up", "down")
        }.issubset(dense):
            raise ValueError("Qwen MLP adapters require every shared and routed expert")

    def configure_moe(self, config: TrainingConfig) -> None:
        if config.expert_compute != DType.BF16:
            raise ValueError("Qwen supports BF16 experts")
        backend = {"eager": "torch", "grouped": "torch"}.get(
            config.experts, config.experts
        )
        if backend not in {"auto", "torch", "cute"}:
            raise ValueError(f"unknown Qwen expert backend {config.experts!r}")
        self._expert_backend = backend
        policy = config.activation_checkpointing
        for m in self._moe_blocks():
            m.shared_expert.save_preactivation = (
                policy.preactivation if policy else None
            )
        if config.parallelism.ep == 1:
            self._prepare_experts()

    def _prepare_experts(self, peer: MoEWorkspace | None = None) -> None:
        blocks = self._moe_blocks()
        bank = blocks[0].experts
        group = self.expert_parallel.group if self.expert_parallel is not None else None
        plan = build_moe_plan(
            bank.down_proj.device,
            group=group,
            backend=self._expert_backend,
            ordered_bf16_sum=bank.down_proj.dtype == torch.bfloat16,
            save_preactivation=blocks[0].shared_expert.save_preactivation,
            schedule="packed" if group is not None and peer is None else "serial",
            peer=peer,
        )
        for m in blocks:
            m.experts.moe_plan = plan

    def configure_expert_parallel(
        self, ep: ExpertParallel, *, backend: str, tokens_per_rank: int | None = None
    ) -> None:
        if self.expert_parallel is not None:
            raise ValueError("expert parallelism is already configured")
        if backend not in {"torch", "peer"}:
            raise ValueError("Qwen EP requires torch or peer")
        if backend == "peer" and self._expert_backend == "torch":
            raise ValueError("peer EP requires the auto or cute expert backend")
        banks = self.expert_banks()
        count, remainder = divmod(banks[0].total_experts, ep.group.size())
        if remainder:
            raise ValueError("Qwen experts must divide evenly across EP ranks")
        start = ep.group.rank() * count
        for bank in banks:
            bank.shard(start, start + count)
            bank.moe_plan = None
        self.expert_parallel = ep
        self.ep_backend = backend
        if backend == "torch":
            self._prepare_experts()
        elif tokens_per_rank is not None:
            self.reserve_peer_workspace(tokens_per_rank)

    def reserve_peer_workspace(self, tokens_per_rank: int) -> None:
        if self.ep_backend != "peer" or tokens_per_rank < 1:
            raise ValueError("a positive capacity and peer EP are required")
        if tokens_per_rank <= self.peer_tokens_per_rank:
            return
        self.close_expert_parallel()
        m = self._moe_blocks()[0]
        bank = m.experts
        self._prepare_experts(
            MoEWorkspace(
                tokens_per_rank=tokens_per_rank,
                topk=m.gate.top_k,
                hidden=bank.hidden_size,
                experts_per_rank=bank.num_experts,
                lora_rank=self._expert_lora_capacity,
                compute=DType.BF16,
            )
        )
        self.peer_tokens_per_rank = tokens_per_rank

    def close_expert_parallel(self) -> None:
        if self.peer_tokens_per_rank:
            banks = self.expert_banks()
            plan = banks[0].moe_plan
            assert plan is not None
            plan.close()
            for bank in banks:
                bank.moe_plan = None
            self.peer_tokens_per_rank = 0

    def expert_precision(self, backend: str, pretrained: bool) -> dict[str, object]:
        return {
            "resident_dtype": DType.BF16,
            "forward_arithmetic": DType.BF16,
            "input_gradient_arithmetic": DType.BF16,
            "experts_per_rank": self.expert_banks()[0].num_experts,
            "expert_projection_weight_gradients": False,
        }

    def expert_row_counts(
        self,
        input_ids: Tensor,
        *,
        packed: PackedDocuments | None = None,
        context_parallel: ContextShard | None = None,
    ) -> Tensor:
        blocks = self._moe_blocks()
        return _count_expert_rows(
            self,
            input_ids,
            [m.gate for m in blocks],
            blocks[0].experts.total_experts,
            indices_slot=2,
            packed=packed,
            context_parallel=context_parallel,
        )
