"""Qwen's routed SwiGLU experts and sigmoid-gated shared expert."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from loom.kernels.moe.routing.router import softmax_topk
from loom.numerics import DType

from ..base import _count_expert_rows
from ..moe import ExpertBank, RoutedModel
from .mlp import MLP, MLPConfig

if TYPE_CHECKING:
    from loom.engine import PackedDocuments
    from loom.parallelism import ContextShard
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


class Experts(ExpertBank):
    def __init__(
        self, config: MoEConfig, *, expert_range: tuple[int, int] | None = None
    ) -> None:
        super().__init__(
            config.hidden_size,
            config.moe_intermediate_size,
            config.num_experts,
            expert_range,
        )
        h, i = self.hidden_size, self.intermediate_size
        start, stop = self.expert_range
        self.gate_up_proj = nn.Parameter(
            torch.empty(stop - start, 2 * i, h), requires_grad=False
        )
        self.down_proj = nn.Parameter(
            torch.empty(stop - start, h, i), requires_grad=False
        )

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


@torch.compile(fullgraph=True, dynamic=True)
def _gate_dot(rows: Tensor, weight: Tensor) -> Tensor:
    # GEMV may change its reduction order with the number of rows. Fix the
    # reduction width and fuse the FP32 product to avoid a wide temporary.
    torch._dynamo.mark_static(rows, -1)
    return (rows.float() * weight.float()).sum(-1, keepdim=True).to(rows.dtype)


class _SharedGate(nn.Linear):
    def forward(self, input: Tensor) -> Tensor:
        if input.is_cuda and input.dtype == self.weight.dtype == torch.bfloat16:
            return _gate_dot(input, self.weight)
        return super().forward(input)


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
        self.shared_expert_gate = _SharedGate(config.hidden_size, 1, bias=False)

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


class SparseMoESupport(RoutedModel):
    def _moe_blocks(self) -> tuple[SparseMoE, ...]:
        return tuple(m for m in self.modules() if isinstance(m, SparseMoE))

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
        policy = config.activation_checkpointing
        blocks = self._moe_blocks()
        self._save_preactivation = policy.preactivation if policy else None
        for block in blocks:
            block.shared_expert.save_preactivation = self._save_preactivation
        self._top_k = blocks[0].gate.top_k
        self._ordered_sum = blocks[0].experts.down_proj.dtype == torch.bfloat16
        if config.parallelism.ep == 1:
            self._prepare_experts()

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
