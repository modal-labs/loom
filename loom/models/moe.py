"""Shared expert ownership, LoRA sharding and execution plans for routed decoders."""

from __future__ import annotations

from collections.abc import Iterator
from fnmatch import fnmatchcase
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from loom.block_scaled_tensor import BlockScaledModule
from loom.kernels.moe.router import gather_scores, sigmoid_topk
from loom.layers.adapter_routing import (
    AdapterRouting,
    ExpertBatch,
    current_adapter_routing,
    use_expert_batch,
)
from loom.layers.expert_lora import ExpertLoRA
from loom.layers.gated_mlp import gated_mlp
from loom.layers.linear import Linear, LoRALinear
from loom.layers.moe import MoEPlan, MoEWorkspace, build_moe_plan, run_moe
from loom.layers.moe_config import MoEActivation
from loom.numerics import DType

from .base import Model

if TYPE_CHECKING:
    from collections.abc import Sequence

    from loom.kernels.attention.kda import KDAState
    from loom.kernels.moe.cute_mlp import ExpertBank as Operand
    from loom.kernels.rounding_rng import SeedGenerator
    from loom.layers.lora_config import LoRAConfig
    from loom.parallelism import ExpertParallel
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
    ) -> None:
        super().__init__()
        self.activation = activation
        self.gate_proj = Linear(hidden, intermediate, bias=False)
        self.up_proj = Linear(hidden, intermediate, bias=False)
        self.down_proj = Linear(intermediate, hidden, bias=False)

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
            rows,
            self.weight,
            self.e_score_correction_bias,
            self.top_k,
            cached,
            batch_invariant=current_adapter_routing() is not None,
        )
        if routes is not None and cached is None:
            # Cache only the top-k probabilities and IDs, never full scores.
            routes.experts = (chosen.detach(), ids)
        return chosen / (chosen.sum(-1, keepdim=True) + 1e-20) * self.scale, ids


def expert_operands(
    gate_up: Tensor, down: Tensor, grad_rng: SeedGenerator | None
) -> tuple[Operand, Operand]:
    """Wrap trainable [expert, output, input] projections after FSDP unshards them."""
    if grad_rng is None:
        return gate_up, down
    from loom.kernels.moe.mxfp8_training import MXFP8TrainingWeight

    return (
        MXFP8TrainingWeight(gate_up, grad_rng=grad_rng),
        MXFP8TrainingWeight(down, grad_rng=grad_rng),
    )


class ExpertBank(BlockScaledModule):
    """Local gate/up and down parameters with an optional expert adapter."""

    activation = MoEActivation.SWIGLU
    layer_index: int
    training_grad_rng: SeedGenerator | None = None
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
    def num_experts(self) -> int:
        return self.down_proj.size(0)

    def operands(self) -> tuple[Operand, Operand]:
        return expert_operands(
            self.gate_up_proj, self.down_proj, self.training_grad_rng
        )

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
            raise ValueError("loaded expert range differs from the EP group")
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
                activation=self.activation,
                ordered_bf16_sum=self.activation == MoEActivation.SWIGLU
                and x.dtype == torch.bfloat16,
                save_preactivation=None,
            )
        if plan.ordered_bf16_sum:
            # HF accumulates contributions in ascending expert order.
            indices, order = indices.sort(dim=1)
            scores = gather_scores(scores, order)
        routing = current_adapter_routing()
        if routing is not None and routing.experts is not None:
            return run_document_experts(
                plan,
                routing,
                x,
                indices,
                scores,
                *self.operands(),
                layer_index=self.layer_index,
                adapter=self.expert_lora,
            )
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
            *self.operands(),
            lora=factors,
            adapter_slots=slots,
        )


def run_document_experts(
    plan: MoEPlan,
    routing: AdapterRouting,
    x: Tensor,
    indices: Tensor,
    scores: Tensor,
    gate_up: Operand,
    down: Operand,
    *,
    adapter: ExpertLoRA | None,
    layer_index: int,
    gate_up_bias: Tensor | None = None,
    down_bias: Tensor | None = None,
) -> Tensor:
    """Keep placement, replication and gradient reductions local to a document."""
    schedule = routing.experts
    assert schedule is not None
    generators = schedule.generators(layer_index)
    results = []
    widths = [width for _, width in schedule.sources[schedule.local]]
    local_rows = zip(
        x.split(widths), indices.split(widths), scores.split(widths), strict=True
    )
    index = 0
    for source, documents in enumerate(schedule.sources):
        for slot, width in documents:
            local = source == schedule.local
            if local:
                rows, ids, gates = next(local_rows)
            else:
                # The peer kernels require a nonempty source. These
                # fixed zero rows contribute neither loss nor gradients.
                n = min(width, 2)
                rows = x.new_zeros((n, x.size(1)))
                ids = indices.new_zeros((n, indices.size(1)))
                gates = scores.new_zeros(ids.shape)
            factors = None
            if adapter is not None:
                weights = (
                    schedule.weights[index]
                    if schedule.weights
                    else routing.weights(index)
                )
                factors = adapter.document_factors(slot, weights)
            with use_expert_batch(ExpertBatch(plan.group, width, (slot,))):
                out = run_moe(
                    plan,
                    rows,
                    ids,
                    gates,
                    gate_up,
                    down,
                    gate_up_bias=gate_up_bias,
                    down_bias=down_bias,
                    lora=factors,
                    rounding_rng=generators[index] if generators else None,
                )
            # Retain every peer's backward collectives, even when it
            # owns experts but has no local rows in this call.
            results.append(out if local else out[:0])
            index += 1
    return torch.cat(results) if len(results) > 1 else results[0]


class RoutedModel(Model):
    """Share one execution plan and NVLink workspace across the sparse layers."""

    checkpointing: ActivationCheckpointing | None = None
    expert_adapter_format = "loom.expert_lora.v1"
    peer_tokens_per_rank = 0

    _compute = DType.BF16
    _save_preactivation: DType | None = None
    _ordered_sum = False
    _top_k: int

    if TYPE_CHECKING:

        def decoder_layers(self) -> Sequence[nn.Module]: ...

    def expert_banks(self) -> tuple[ExpertBank, ...]:
        return tuple(m for m in self.modules() if isinstance(m, ExpertBank))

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

    def attach_expert_lora(self, configs: tuple[LoRAConfig, ...]) -> None:
        # Frozen experts also round input gradients for attention-only adapters.
        for i, layer in enumerate(self.decoder_layers()):
            for module in layer.modules():
                if isinstance(module, ExpertBank):
                    module.layer_index = i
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

    def _prepare_experts(self, peer: MoEWorkspace | None = None) -> None:
        banks = self.expert_banks()
        bank = banks[0]
        group = self.expert_parallel.group if self.expert_parallel is not None else None
        plan = build_moe_plan(
            bank.down_proj.device,
            group=group,
            backend="cute" if self._compute.is_block_scaled else "auto",
            ordered_bf16_sum=self._ordered_sum,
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
                compute=DType.MXFP8
                if bank.training_grad_rng is not None
                else self._compute,
                rounding_rng=bank.training_grad_rng or self.rounding_rng,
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
        bank = self.expert_banks()[0]
        compute = DType.MXFP8 if bank.training_grad_rng is not None else DType.BF16
        return {
            "resident_dtype": DType.BF16,
            "forward_arithmetic": compute,
            "input_gradient_arithmetic": compute,
            "weight_gradient_arithmetic": compute
            if bank.gate_up_proj.requires_grad
            else None,
            "experts_per_rank": bank.num_experts,
            "expert_projection_weight_gradients": bank.gate_up_proj.requires_grad,
        }
