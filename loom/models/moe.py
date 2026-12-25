"""Shared expert ownership, LoRA sharding and execution plans for routed decoders."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import AbstractContextManager, ExitStack, nullcontext
from dataclasses import replace
from fnmatch import fnmatchcase
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from loom.block_scaled_tensor import BlockScaledModule
from loom.flops import FlopBatch, FlopCount
from loom.hardware import training_gpu_family
from loom.kernels.moe.routing.router import sigmoid_topk
from loom.layers.adapter_routing import AdapterRouting, ExpertBatch, use_expert_batch
from loom.layers.expert_lora import ExpertLoRA
from loom.layers.gated_mlp import gated_mlp, mlp_flops
from loom.layers.linear import Linear, LoRALinear, attach_configured_lora
from loom.layers.moe import (
    MoEPlan,
    MoEWorkspace,
    build_moe_plan,
    gated_moe_flops,
    run_moe,
)
from loom.layers.moe_config import MoEActivation
from loom.numerics import DType

from .base import Model

if TYPE_CHECKING:
    from loom.engine import PackedDocuments
    from loom.kernels.attention.recurrent.kda import KDAState
    from loom.kernels.moe import cute_mlp
    from loom.kernels.rounding import RoundingKey
    from loom.layers.lora_config import LoRAConfig
    from loom.layers.moe_graphs import MoEGraphs
    from loom.parallelism import ContextShard, ExpertParallel
    from loom.train import ActivationCheckpointing


class LayerRouting:
    """Save routing decisions and recurrent boundary states for layer replay."""

    experts: tuple[Tensor, Tensor] | None = None

    def __init__(self, attention: Tensor | None = None) -> None:
        self.attention = attention
        self.recurrent: list[KDAState] = []


class GatedMLP(nn.Module):
    """Three independent projections for a dense layer or a shared expert."""

    save_preactivation: DType | None = None

    def __init__(
        self,
        hidden: int,
        intermediate: int,
        activation: MoEActivation = MoEActivation.SWIGLU,
        *,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.activation = activation
        self.gate_proj = Linear(hidden, intermediate, bias=False, dtype=dtype)
        self.up_proj = Linear(hidden, intermediate, bias=False, dtype=dtype)
        self.down_proj = Linear(intermediate, hidden, bias=False, dtype=dtype)

    def flop_count(self, batch: FlopBatch, input_grad: bool) -> FlopCount:
        gate = self.gate_proj
        return mlp_flops(batch, gate.in_features, gate.out_features, input_grad)

    def forward(self, x: Tensor) -> Tensor:
        return gated_mlp(
            x,
            self.gate_proj,
            self.up_proj,
            self.down_proj,
            activation=self.activation,
            save_preactivation=self.save_preactivation,
        )


class SigmoidRouter(nn.Module):
    """Select experts with a correction bias, then normalize the unbiased scores."""

    def __init__(
        self, hidden: int, experts: int, top_k: int, scale: float = 1.0
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(experts, hidden))
        self.e_score_correction_bias = nn.Parameter(
            torch.empty(experts, dtype=torch.float32)
        )
        self.top_k = top_k
        self.scale = scale

    def forward(
        self, rows: Tensor, routes: LayerRouting | None = None
    ) -> tuple[Tensor, Tensor]:
        cached = routes.experts if routes is not None else None
        chosen, ids = sigmoid_topk(
            rows, self.weight, self.e_score_correction_bias, self.top_k, cached
        )
        if routes is not None and cached is None:
            # Cache only the top-k probabilities and IDs, never full scores.
            routes.experts = (chosen.detach(), ids)
        return chosen / (chosen.sum(-1, keepdim=True) + 1e-20) * self.scale, ids


class ExpertBank(BlockScaledModule):
    """Local gate/up and down parameters with an optional expert adapter."""

    forward_dtype = DType.BF16
    activation = MoEActivation.SWIGLU
    grad_key: RoundingKey | None = None
    training_grad_key: RoundingKey | None = None
    gate_up_proj: nn.Parameter
    down_proj: nn.Parameter

    def __init__(
        self,
        hidden: int,
        intermediate: int,
        experts: int,
        expert_range: tuple[int, int] | None,
    ) -> None:
        super().__init__()
        self.total_experts = experts
        self.expert_range = expert_range or (0, experts)
        start, stop = self.expert_range
        if not 0 <= start < stop <= experts:
            raise ValueError("invalid expert range")
        self.hidden_size = hidden
        self.intermediate_size = intermediate
        self.expert_lora: ExpertLoRA | None = None
        self.moe_plan: MoEPlan | None = None

    @property
    def down_weight(self) -> nn.Parameter:
        """The local down projection, including banks with native checkpoint names."""
        return self.down_proj

    @property
    def num_experts(self) -> int:
        return self.down_weight.size(0)

    def precision_metrics(self, mxfp8_training: bool) -> dict[str, object]:
        trainable = self.down_weight.requires_grad
        compute = DType.MXFP8 if mxfp8_training else DType.BF16
        return {
            "resident_dtype": DType.BF16,
            "forward_arithmetic": compute,
            "input_gradient_arithmetic": compute,
            "weight_gradient_arithmetic": compute if trainable else None,
            "experts_per_rank": self.num_experts,
            "expert_projection_weight_gradients": trainable,
        }

    def operands(
        self, pass_index: int = 0
    ) -> tuple[cute_mlp.ExpertBank, cute_mlp.ExpertBank]:
        key = self.training_grad_key
        if key is None:
            return self.gate_up_proj, self.down_proj
        from loom.kernels.moe.weights.mxfp8_training import MXFP8TrainingWeight

        return (
            MXFP8TrainingWeight(self.gate_up_proj, grad_key=key.site("gate_up_proj")),
            MXFP8TrainingWeight(self.down_proj, grad_key=key.site("down_proj")),
        )

    def attach_lora(
        self, ranks: tuple[int, ...], *, scales: tuple[float, ...] | None = None
    ) -> None:
        if self.expert_lora is not None or any(
            p.requires_grad for p in self.parameters()
        ):
            raise ValueError("expected a frozen expert bank without adapters")
        # Only shared factors are random, so local experts match EP1 exactly.
        self.expert_lora = ExpertLoRA(
            self.hidden_size,
            self.intermediate_size,
            self.num_experts,
            max(ranks),
            self.down_weight.device,
            gated=self.activation.gated,
            num_adapters=len(ranks),
            slot_ranks=ranks,
            slot_scales=scales,
        )

    def sharded_leaves(self) -> Iterator[tuple[nn.Module, str]]:
        yield self, "gate_up_proj"
        yield self, "down_proj"
        yield from self.sharded_lora_leaves()

    def sharded_lora_leaves(self) -> Iterator[tuple[nn.Module, str]]:
        if self.expert_lora is not None:
            for i in range(self.expert_lora.num_adapters):
                adapter = self.expert_lora.adapter_for_slot(i)
                if adapter.gated:
                    yield adapter, "gate_B"
                for name in ("up_B", "down_A"):
                    yield adapter, name

    def shard(self, start: int, stop: int) -> None:
        if self.expert_range not in {(0, self.total_experts), (start, stop)}:
            raise ValueError("loaded expert range differs from the EP group")
        self.expert_range = start, stop
        for owner, name in self.sharded_leaves():
            param = getattr(owner, name)
            if param.size(0) == self.total_experts:
                local = param.detach()[start:stop].clone()
                setattr(
                    owner, name, nn.Parameter(local, requires_grad=param.requires_grad)
                )

    def forward(
        self, x: Tensor, indices: Tensor, scores: Tensor, *, pass_index: int = 0
    ) -> Tensor:
        plan = self.moe_plan
        if plan is None:
            if self.num_experts != self.total_experts:
                raise RuntimeError(
                    "configure EP and its workspace before using sharded experts"
                )
            plan = build_moe_plan(
                x.device,
                activation=self.activation,
                save_preactivation=None,
            )
        return self.run(plan, x, indices, scores, *self.operands(pass_index))

    def run(
        self,
        plan: MoEPlan,
        x: Tensor,
        indices: Tensor,
        scores: Tensor,
        gate_up: cute_mlp.ExpertBank,
        down: cute_mlp.ExpertBank,
        *,
        gate_up_bias: Tensor | None = None,
        down_bias: Tensor | None = None,
    ) -> Tensor:
        factors, slots = (
            self.expert_lora.routed_factors(indices, plan.group)
            if self.expert_lora is not None
            else (None, None)
        )
        return run_moe(
            plan,
            x,
            indices,
            scores,
            gate_up,
            down,
            gate_up_bias=gate_up_bias,
            down_bias=down_bias,
            lora=factors,
            adapter_slots=slots,
        )


class SharedExpertMoE(nn.Module):
    """A sigmoid router with one shared MLP the same size as a routed expert."""

    def __init__(self, bank: ExpertBank, top_k: int, scale: float) -> None:
        super().__init__()
        self.gate = SigmoidRouter(bank.hidden_size, bank.total_experts, top_k, scale)
        self.shared_experts = GatedMLP(
            bank.hidden_size, bank.intermediate_size, bank.activation
        )
        self.experts = bank

    def forward(
        self, x: Tensor, routing: LayerRouting, *, pass_index: int = 0
    ) -> Tensor:
        rows = x.flatten(0, 1)
        scores, ids = self.gate(rows, routing)
        shared = self.shared_experts(rows)
        return (
            shared + self.experts(rows, ids, scores, pass_index=pass_index)
        ).view_as(x)

    def flop_count(self, batch: FlopBatch, input_grad: bool) -> FlopCount:
        return self.shared_experts.flop_count(batch, input_grad) + gated_moe_flops(
            batch,
            width=self.experts.hidden_size,
            intermediate=self.experts.intermediate_size,
            experts=self.experts.total_experts,
            top_k=self.gate.top_k,
            input_grad=input_grad,
        )


class RoutedModel(Model):
    """Share one execution plan and NVLink workspace across the sparse layers."""

    checkpointing: ActivationCheckpointing | None = None
    expert_adapter_format = "loom.expert_lora.v1"
    expert_parallel: ExpertParallel | None = None
    peer_tokens_per_rank = 0

    _moe_graphs: MoEGraphs | None = None
    _expert_lora_capacity = 0
    _save_preactivation: DType | None = None
    _top_k: int

    def _forward_context(
        self,
        input_ids: Tensor,
        routing: AdapterRouting | None,
        context_parallel: ContextShard | None,
    ) -> AbstractContextManager[None]:
        """Prepare one batch for all routed layers after adapter selection."""
        graphs = self._moe_graphs
        variable = (
            (self.num_adapters > 1 or self.max_lora_rank is not None)
            and self._expert_lora_capacity > 0
            and training_gpu_family(input_ids.device) is not None
        )
        if self.expert_parallel is not None:
            group = self.expert_parallel.group
            same_pack = (
                context_parallel is not None
                and context_parallel.group.size() % group.size() == 0
            )
            batch = ExpertBatch.prepare(
                group,
                input_ids,
                input_ids.numel(),
                num_adapters=self.num_adapters,
                same_pack=same_pack,
            )
        elif variable or (graphs is not None and graphs.active):
            active = tuple(slot for slot, _, _ in routing.spans) if routing else (0,)
            batch = ExpertBatch(None, input_ids.numel(), active)
        else:
            return nullcontext()

        if variable:
            batch = replace(batch, reserved_rank=self._expert_lora_capacity)
        return use_expert_batch(graphs.bind(batch) if graphs is not None else batch)

    def expert_banks(self) -> tuple[ExpertBank, ...]:
        return tuple(m for m in self.modules() if isinstance(m, ExpertBank))

    def expert_row_counts(
        self,
        input_ids: Tensor,
        *,
        packed: PackedDocuments | None = None,
        context_parallel: ContextShard | None = None,
    ) -> Tensor:
        return count_expert_rows(
            self, input_ids, packed=packed, context_parallel=context_parallel
        )

    def validate_adapter_snapshot(self, experts: set[str], dense: set[str]) -> None:
        """Require every routed bank and all configured dense/shared MLP targets."""
        required = set()
        projections = set()
        targets = getattr(self, "lora_mlp_targets", ())
        for name, module in self.named_modules():
            if isinstance(module, ExpertBank):
                required.add(f"{name}.expert_lora")
            elif isinstance(module, (nn.Linear, LoRALinear)) and any(
                fnmatchcase(name, target) or fnmatchcase(name, "*." + target)
                for target in targets
            ):
                projections.add(name)
        if experts != required or not projections.issubset(dense):
            raise ValueError(
                "MLP adapters require all dense, shared and routed experts"
            )

    def expert_sharded_parameters(self) -> tuple[nn.Parameter, ...]:
        return tuple(
            getattr(owner, name)
            for bank in self.expert_banks()
            for owner, name in bank.sharded_leaves()
        )

    def attach_adapters(self, configs: tuple[LoRAConfig, ...]) -> None:
        attach_configured_lora(self, configs, expert_bank=True)
        self.attach_expert_lora(configs)

    def attach_expert_lora(self, configs: tuple[LoRAConfig, ...]) -> None:
        ranks = tuple(c.rank if c.train_mlp else 0 for c in configs)
        if not any(ranks):
            return
        self._expert_lora_capacity = max(ranks)
        scales = tuple(c.scale for c in configs)
        banks = self.expert_banks()
        for bank in banks:
            bank.attach_lora(ranks, scales=scales)
        if any(bank.activation.gated for bank in banks):
            self.lora_targets += ("experts.gate_proj",)
        self.lora_targets += ("experts.up_proj", "experts.down_proj")

    def configure_expert_rounding(self, mode: str) -> None:
        from loom.kernels.rounding import model_rounding_key

        if mode not in ("nearest", "stochastic"):
            raise ValueError("Expected nearest or stochastic expert gradient rounding")
        banks = self.expert_banks()
        key = (
            model_rounding_key(self)
            if mode == "stochastic" and banks[0].forward_dtype.is_block_scaled
            else None
        )
        for i, bank in enumerate(banks):
            bank.grad_key = key.site(f"experts.{i}") if key else None

    def _prepare_experts(self, peer: MoEWorkspace | None = None) -> None:
        banks = self.expert_banks()
        bank = banks[0]
        group = self.expert_parallel.group if self.expert_parallel is not None else None
        plan = build_moe_plan(
            bank.down_weight.device,
            group=group,
            backend="cute" if bank.forward_dtype.is_block_scaled else "auto",
            activation=bank.activation,
            save_preactivation=self._save_preactivation,
            peer=peer,
        )
        if (
            self.checkpointing is not None
            and self.checkpointing.whole_layer
            and peer is not None
            and peer.compute == DType.MXFP4
            and peer.lora_rank
        ):
            # Within a layer replay, retain post-LoRA gate/up in BF16 instead
            # of both wide LoRA deltas and SwiGLU. Keep the original W2 output.
            assert plan._peer is not None
            plan.save_preactivation = DType.BF16
            plan._peer.replay_down = False
        for bank in banks:
            bank.moe_plan = plan

    def configure_expert_parallel(
        self, ep: ExpertParallel, *, tokens_per_rank: int | None = None
    ) -> None:
        if self.expert_parallel is not None:
            raise ValueError("expert parallelism is already configured")
        if tokens_per_rank is not None and tokens_per_rank < 1:
            raise ValueError("peer EP needs a positive token capacity per rank")
        banks = self.expert_banks()
        count, remainder = divmod(banks[0].total_experts, ep.group.size())
        if remainder:
            raise ValueError("experts must divide evenly across EP ranks")
        start = ep.group.rank() * count
        for bank in banks:
            bank.shard(start, start + count)
            bank.moe_plan = None
        self.expert_parallel = ep
        if tokens_per_rank is not None:
            self.reserve_peer_workspace(tokens_per_rank)

    def reserve_peer_workspace(self, tokens_per_rank: int) -> None:
        if self.expert_parallel is None or tokens_per_rank < 1:
            raise ValueError("a positive capacity and peer EP are required")
        if tokens_per_rank <= self.peer_tokens_per_rank:
            return
        self.close_expert_parallel()
        bank = self.expert_banks()[0]
        self._prepare_experts(
            MoEWorkspace(
                tokens_per_rank=tokens_per_rank,
                topk=self._top_k,
                hidden=bank.hidden_size,
                experts_per_rank=bank.num_experts,
                lora_rank=self._expert_lora_capacity,
                compute=DType.MXFP8 if self.mxfp8_training else bank.forward_dtype,
                mxfp8_training=self.mxfp8_training,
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

    def expert_precision(self, pretrained: bool) -> dict[str, object]:
        return self.expert_banks()[0].precision_metrics(self.mxfp8_training)


@torch.no_grad()
def count_expert_rows(
    model: RoutedModel,
    input_ids: Tensor,
    *,
    packed: PackedDocuments | None = None,
    context_parallel: ContextShard | None = None,
) -> Tensor:
    """Count routed rows, including padding, in layer execution order."""
    banks = model.expert_banks()
    if not banks:
        raise ValueError("Expert row counts require a routed model")
    num_experts = banks[0].total_experts
    counts = []

    def count(_bank: nn.Module, args: tuple[Tensor, ...]) -> None:
        _, indices, _ = args
        counts.append(torch.bincount(indices.flatten(), minlength=num_experts))

    with ExitStack() as cleanup:
        for bank in dict.fromkeys(banks):
            cleanup.enter_context(bank.register_forward_pre_hook(count))
        model.forward_hidden(
            input_ids, packed=packed, context_parallel=context_parallel
        )
    return torch.stack(counts)
