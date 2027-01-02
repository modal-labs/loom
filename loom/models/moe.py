"""Shared expert ownership, LoRA sharding and execution plans for routed decoders."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, ExitStack, nullcontext
from dataclasses import replace
from fnmatch import fnmatchcase
from typing import TYPE_CHECKING, Any, Self, override

import torch
from torch import Tensor, nn

from loom.block_scaled_tensor import BlockScaledModule, BlockScaledTensor
from loom.expert_balance import BalanceableRouter, balanceable_routers, expert_observer
from loom.flops import FlopBatch, FlopCount
from loom.hardware import training_gpu_family
from loom.kernels.moe.routing.router import sigmoid_topk
from loom.kernels.moe.routing.rows import ExpertOutputNorm
from loom.kernels.moe.weights.blockscaled import validate_activation_format
from loom.layers.adapter_routing import AdapterRouting, ExpertBatch, use_expert_batch
from loom.layers.context import TokenLayout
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
from loom.layers.moe_config import MoEActivation, MoEGradKeys
from loom.numerics import DType

from .base import Model
from .blockscaled import NativeOperands, decoded_operands

if TYPE_CHECKING:
    from loom.kernels.attention.recurrent.kda import KDAState
    from loom.kernels.moe import cute_mlp
    from loom.kernels.rounding import RoundingKey
    from loom.layers.lora_config import LoRAConfig
    from loom.layers.moe_graphs import MoEGraphs
    from loom.parallelism import ExpertParallel
    from loom.train import ActivationCheckpointing, TrainingConfig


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
        weight_format: DType | None = None,
    ) -> None:
        super().__init__()
        self.activation = activation
        self.gate_proj = Linear(
            hidden, intermediate, dtype=dtype, weight_format=weight_format
        )
        self.up_proj = Linear(
            hidden, intermediate, dtype=dtype, weight_format=weight_format
        )
        self.down_proj = Linear(
            intermediate, hidden, dtype=dtype, weight_format=weight_format
        )

    def flop_count(self, batch: FlopBatch, input_grad: bool) -> FlopCount:
        gate = self.gate_proj
        return mlp_flops(batch, gate.in_features, gate.out_features, input_grad)

    def forward(self, x: Tensor, *, pass_index: int = 0) -> Tensor:
        return gated_mlp(
            x,
            self.gate_proj,
            self.up_proj,
            self.down_proj,
            activation=self.activation,
            pass_index=pass_index,
            save_preactivation=self.save_preactivation,
        )


class SigmoidRouter(nn.Module, BalanceableRouter):
    """Select experts with a correction bias, then normalize the unbiased scores."""

    def __init__(
        self,
        hidden: int,
        experts: int,
        top_k: int,
        scale: float = 1.0,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if hidden <= 0 or not 1 <= top_k <= experts:
            raise ValueError("Expected positive hidden size and 1 <= top_k <= experts")
        self.weight = nn.Parameter(
            torch.empty(experts, hidden, device=device, dtype=dtype)
        )
        nn.init.normal_(self.weight, std=hidden**-0.5)
        self.e_score_correction_bias = nn.Parameter(
            torch.zeros(experts, dtype=torch.float32, device=device),
            requires_grad=False,
        )
        self.top_k = top_k
        self.scale = scale

    @property
    @override
    def balance_is_trainable(self) -> bool:
        return self.weight.requires_grad

    @property
    @override
    def balance_selection_bias(self) -> nn.Parameter:
        return self.e_score_correction_bias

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
            observe=expert_observer(self) if self.training and cached is None else None,
        )
        if routes is not None and cached is None:
            # Cache only the top-k probabilities and IDs, never full scores.
            routes.experts = (chosen.detach(), ids)
        return chosen / (chosen.sum(-1, keepdim=True) + 1e-20) * self.scale, ids


class ExpertBank(BlockScaledModule):
    """Local expert projections, optional biases and LoRA for one routed layer.

    The weight format selects checkpoint storage. The forward dtype selects
    native or decoded execution. Models own routing and shared experts.
    """

    grad_key: RoundingKey | None = None
    repeat_grad_keys: tuple[RoundingKey, ...] = ()
    gate_up_proj: nn.Parameter
    gate_proj: nn.Parameter
    up_proj: nn.Parameter
    gate_up_proj_bias: nn.Parameter | None
    down_proj_bias: nn.Parameter | None
    output_norm: nn.Parameter | None

    def __init__(
        self,
        hidden: int,
        intermediate: int,
        experts: int,
        expert_range: tuple[int, int] | None = None,
        *,
        weight_format: DType = DType.BF16,
        activation_format: DType | None = None,
        activation: MoEActivation = MoEActivation.SWIGLU,
        bias: bool = False,
        output_norm_eps: float | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
        zero: bool = False,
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
        self.activation = activation
        if weight_format != DType.BF16 and not weight_format.is_block_scaled:
            raise ValueError("expected BF16 or a block-scaled expert format")
        self.weight_format = weight_format
        self.forward_dtype = (
            DType.BF16 if weight_format == DType.FP8_BLOCK else weight_format
        )
        self._activation_format = activation_format or self.forward_dtype
        validate_activation_format(self.forward_dtype, self._activation_format)
        self.native = NativeOperands()

        count = stop - start
        width = 2 * intermediate if activation.gated else intermediate

        def weight(n: int, k: int) -> nn.Parameter:
            if weight_format.is_block_scaled:
                return BlockScaledTensor.expert_weight(
                    weight_format, count, n, k, device=device, zero=zero
                )
            alloc = torch.zeros if zero else torch.empty
            return nn.Parameter(
                alloc(count, n, k, dtype=dtype, device=device), requires_grad=False
            )

        def bias_param(n: int) -> nn.Parameter | None:
            if not bias:
                return None
            kind = torch.bfloat16 if weight_format.is_block_scaled else dtype
            return nn.Parameter(
                torch.zeros(count, n, dtype=kind, device=device), requires_grad=False
            )

        if weight_format == DType.FP8_BLOCK:
            if not activation.gated or bias:
                raise ValueError(
                    "block FP8 requires separate bias-free gate and up projections"
                )
            # Keep independent 128 x 128 scale grids until gate/up decoding.
            self.gate_proj = weight(intermediate, hidden)
            self.up_proj = weight(intermediate, hidden)
        else:
            self.gate_up_proj = weight(width, hidden)
        self.gate_up_proj_bias = bias_param(width)
        self.down_proj = weight(hidden, intermediate)
        self.down_proj_bias = bias_param(hidden)
        self.output_norm_eps = output_norm_eps
        self.output_norm = None
        if output_norm_eps is not None:
            self.output_norm = nn.Parameter(
                torch.ones(count, hidden, dtype=torch.float32, device=device),
                requires_grad=False,
            )

    @property
    def activation_format(self) -> DType:
        return (
            self._activation_format
            if self.forward_dtype == self.weight_format
            else self.forward_dtype
        )

    @property
    def backward_dtype(self) -> DType:
        return DType.MXFP8 if self.forward_dtype.is_block_scaled else DType.BF16

    def prepare_for_fsdp(self) -> None:
        self.native = NativeOperands(reload=True)

    def clear_native_operands(self) -> None:
        self.native = NativeOperands(reload=self.native.reload)

    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True) -> Self:
        self.clear_native_operands()
        return super()._apply(fn, recurse)

    def _load_from_state_dict(
        self, state_dict: dict[str, Tensor], prefix: str, *args: Any, **kwargs: Any
    ) -> None:
        self.clear_native_operands()
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    @property
    def num_experts(self) -> int:
        return self.down_proj.size(0)

    def projection_weights(self) -> tuple[nn.Parameter, ...]:
        if self.weight_format == DType.FP8_BLOCK:
            return self.gate_proj, self.up_proj, self.down_proj
        return self.gate_up_proj, self.down_proj

    def projection_grad_keys(self, visit: int) -> MoEGradKeys:
        key = self.grad_key
        if key is None:
            return MoEGradKeys()
        if visit and self.repeat_grad_keys:
            key = self.repeat_grad_keys[visit - 1]
        gate_up, down = key.site("gate_up_proj"), key.site("down_proj")
        if visit and not self.repeat_grad_keys:
            gate_up, down = gate_up.site("repeat"), down.site("repeat")
        return MoEGradKeys(gate_up=gate_up, down=down)

    @property
    def operand_formats(self) -> tuple[DType, DType]:
        # The CPU reference always decodes MXFP4 checkpoints.
        if self.weight_format == DType.MXFP4 and self.down_proj.device.type == "cpu":
            return DType.BF16, DType.BF16
        return self.forward_dtype, self.activation_format

    def operands(
        self, pass_index: int = 0
    ) -> tuple[cute_mlp.ExpertWeight, cute_mlp.ExpertWeight]:
        if self.weight_format.is_block_scaled:
            forward_dtype, _ = self.operand_formats
            if forward_dtype == DType.BF16:
                return decoded_operands(self)
            return self.native.get(self, pass_index)
        return self.gate_up_proj, self.down_proj

    def local_backend(self) -> str:
        weight = self.down_proj
        if not weight.is_cuda or weight.dtype != torch.bfloat16:
            return "torch"
        return "cute" if self.forward_dtype.is_block_scaled else "auto"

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
            ranks,
            self.down_proj.device,
            gated=self.activation.gated,
            scales=scales,
        )

    def sharded_leaves(self) -> Iterator[tuple[nn.Module, str, nn.Parameter]]:
        for name, param in self.named_parameters(recurse=False):
            yield self, name, param
        if self.expert_lora is not None:
            for i in range(self.expert_lora.num_adapters):
                adapter = self.expert_lora.adapter_for_slot(i)
                # Per-expert factors are [experts, out, in]. Shared factors are matrices.
                for name, param in adapter.named_parameters(recurse=False):
                    if param.ndim == 3:
                        yield adapter, name, param

    def shard(self, start: int, stop: int) -> None:
        if self.expert_range not in {(0, self.total_experts), (start, stop)}:
            raise ValueError("loaded expert range differs from the EP group")
        self.clear_native_operands()
        self.expert_range = start, stop
        for owner, name, param in self.sharded_leaves():
            if param.size(0) == self.total_experts:
                local = param.detach()[start:stop].clone()
                owner.register_parameter(
                    name, nn.Parameter(local, requires_grad=param.requires_grad)
                )

    def forward(
        self, x: Tensor, indices: Tensor, scores: Tensor, *, pass_index: int = 0
    ) -> Tensor:
        plan = self.moe_plan
        if plan is None:
            if self.num_experts != self.total_experts:
                raise RuntimeError(
                    "reserve the peer workspace before using sharded experts"
                )
            forward_dtype, activation_format = self.operand_formats
            plan = build_moe_plan(
                x.device,
                activation=self.activation,
                forward_dtype=forward_dtype,
                activation_format=activation_format,
                backend=self.local_backend(),
                save_preactivation=None,
            )
        factors, slots = (
            self.expert_lora.routed_factors(indices, plan.group)
            if self.expert_lora is not None
            else (None, None)
        )
        norm = None
        if self.output_norm is not None:
            assert self.output_norm_eps is not None
            norm = ExpertOutputNorm(self.output_norm, self.output_norm_eps)
        out = run_moe(
            plan,
            x.reshape(-1, self.hidden_size),
            indices,
            scores,
            *self.operands(pass_index),
            grad_keys=MoEGradKeys()
            if self.weight_format.is_block_scaled
            else self.projection_grad_keys(pass_index),
            gate_up_bias=self.gate_up_proj_bias,
            down_bias=self.down_proj_bias,
            output_norm=norm,
            lora=factors,
            adapter_slots=slots,
        )
        # Preserve the non-view output for FSDP's pre-backward hook.
        return out if x.ndim == 2 else out.reshape_as(x)


class SharedExpertMoE(nn.Module):
    """A sigmoid router with one shared MLP the same size as a routed expert."""

    def __init__(
        self,
        bank: ExpertBank,
        top_k: int,
        scale: float,
        *,
        shared_weight_format: DType | None = None,
    ) -> None:
        super().__init__()
        self.gate = SigmoidRouter(bank.hidden_size, bank.total_experts, top_k, scale)
        self.shared_experts = GatedMLP(
            bank.hidden_size,
            bank.intermediate_size,
            bank.activation,
            weight_format=shared_weight_format,
        )
        self.experts = bank

    def forward(
        self, x: Tensor, routing: LayerRouting, *, pass_index: int = 0
    ) -> Tensor:
        rows = x.flatten(0, 1)
        scores, ids = self.gate(rows, routing)
        shared = self.shared_experts(rows, pass_index=pass_index)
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


def resident_projection_bytes(*banks: ExpertBank) -> int:
    """Count local allocations once, including cached operands that alias weights."""
    from loom.optimizer.sharding import local

    parts = []
    for bank in banks:
        for weight in bank.projection_weights():
            w = local(weight)
            parts.extend(w.parts if isinstance(w, BlockScaledTensor) else (w,))
        for operand in bank.native.first or ():
            parts.extend((operand.forward_operand.qdata, operand.forward_operand.scale))
    return sum(storage.nbytes() for storage in {t.untyped_storage() for t in parts})


class RoutedModel(Model):
    """Share one execution plan and NVLink workspace across the sparse layers."""

    checkpointing: ActivationCheckpointing | None = None
    expert_adapter_format = "loom.expert_lora.v1"
    expert_parallel: ExpertParallel | None = None
    peer_tokens_per_rank = 0

    _moe_graphs: MoEGraphs | None = None
    _expert_lora_capacity = 0
    _save_preactivation: DType | None = None
    _checkpointed_fp4 = False
    _top_k: int

    def full_finetuning_exclusions(self) -> set[nn.Parameter]:
        # The selection bias never participates in gradient descent.
        return {r.balance_selection_bias for r in balanceable_routers(self)}

    def _forward_context(
        self,
        input_ids: Tensor,
        routing: AdapterRouting | None,
        layout: TokenLayout | None,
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
                layout is not None
                and layout.cp is not None
                and layout.cp.group.size() % group.size() == 0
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
        layout: TokenLayout | None = None,
    ) -> Tensor:
        return count_expert_rows(self, input_ids, layout=layout)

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
            param
            for bank in self.expert_banks()
            for _, _, param in bank.sharded_leaves()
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

    def _configure_experts(
        self,
        config: TrainingConfig,
        *,
        allow_decode: bool = False,
        lazy_cpu: bool = False,
        logical_layers: Callable[[int], range] | None = None,
    ) -> None:
        """Select compute before seeding rounding and building the shared plan."""
        from loom.kernels.rounding import model_rounding_key
        from loom.layers.kda import KDA

        mode = config.expert_grad_rounding
        if mode not in ("nearest", "stochastic"):
            raise ValueError("Expected nearest or stochastic expert gradient rounding")
        if self.peer_tokens_per_rank:
            raise ValueError("close the peer workspace before changing expert kernels")

        banks = self.expert_banks()
        first = banks[0]
        family = training_gpu_family(first.down_proj.device)
        policy = self.checkpointing = config.activation_checkpointing
        self._save_preactivation = policy.preactivation if policy else None
        for name, module in self.named_modules():
            if isinstance(module, GatedMLP):
                module.save_preactivation = self._save_preactivation
            elif isinstance(module, KDA):
                module.recompute_gate = self._save_preactivation is not None
            elif (
                isinstance(module, (Linear, LoRALinear))
                and isinstance(module.weight, BlockScaledTensor)
                and module.weight.format == DType.MXFP8
            ):
                module.grad_key = (
                    model_rounding_key(self).site(name)
                    if mode == "stochastic"
                    else None
                )

        # Some checkpoint formats also support transient BF16 projections.
        if allow_decode:
            for bank in banks:
                if bank.weight_format.is_block_scaled:
                    bank.forward_dtype = (
                        bank.weight_format if family == "blackwell" else DType.BF16
                    )
        key = (
            model_rounding_key(self)
            if mode == "stochastic" and first.forward_dtype.is_block_scaled
            else None
        )
        for i, bank in enumerate(banks):
            # Looped models can request the same streams as an unrolled decoder.
            layers = logical_layers(i) if logical_layers else (i,)
            keys = tuple(key.site(f"experts.{j}") for j in layers) if key else ()
            bank.grad_key = keys[0] if keys else None
            bank.repeat_grad_keys = keys[1:]
            bank.clear_native_operands()
            bank.moe_plan = None

        if lazy_cpu and family is None:
            self._save_preactivation = None
        elif config.parallelism.ep == 1 and first.num_experts == first.total_experts:
            self._prepare_experts()

    def _prepare_experts(self, peer: MoEWorkspace | None = None) -> None:
        banks = self.expert_banks()
        bank = banks[0]
        group = self.expert_parallel.group if self.expert_parallel is not None else None
        # Mixed native formats can share one plan and peer workspace.
        formats = {b.operand_formats for b in banks}
        forward_dtype, activation_format = (
            bank.operand_formats if len(formats) == 1 else (None, None)
        )
        plan = build_moe_plan(
            bank.down_proj.device,
            group=group,
            forward_dtype=forward_dtype,
            activation_format=activation_format,
            backend=bank.local_backend() if peer is None else "auto",
            activation=bank.activation,
            save_preactivation=self._save_preactivation,
            peer=peer,
            checkpointed_fp4=self._checkpointed_fp4,
        )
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
        """Report actual expert storage separately from projection arithmetic."""
        from loom.optimizer.sharding import local

        banks = self.expert_banks()
        first = banks[0]
        ep = self.expert_parallel
        degree = ep.group.size() if ep is not None else 1
        sharded = set(self.expert_sharded_parameters()) if ep is not None else set()
        weights = [w for bank in banks for w in bank.projection_weights()]

        def formats(values: Iterator[DType]) -> DType | tuple[DType, ...]:
            unique = tuple(dict.fromkeys(values))
            return unique[0] if len(unique) == 1 else unique

        def storage(weight: Tensor) -> DType:
            shard = local(weight)
            return (
                shard.format
                if isinstance(shard, BlockScaledTensor)
                else DType.from_torch(shard.dtype)
            )

        trainable = first.down_proj.requires_grad
        if first.weight_format.is_block_scaled or first.forward_dtype.is_block_scaled:
            forward = formats(b.forward_dtype for b in banks)
            activation = formats(b.activation_format for b in banks)
            backward = formats(b.backward_dtype for b in banks)
        else:
            forward = activation = backward = DType.from_torch(first.down_proj.dtype)
        return {
            "resident_dtype": formats(storage(w) for w in weights),
            "resident_projection_bytes": resident_projection_bytes(*banks),
            "logical_projection_elements": degree * sum(w.numel() for w in weights),
            "forward_arithmetic": forward,
            "forward_activation_dtype": activation,
            "input_gradient_arithmetic": backward,
            "weight_gradient_arithmetic": forward if trainable else None,
            "experts_per_rank": first.num_experts,
            "expert_projection_weight_gradients": trainable,
            "expert_adapter_parameters": sum(
                p.numel() * (degree if p in sharded else 1)
                for b in banks
                if b.expert_lora is not None
                for p in b.expert_lora.parameters()
            ),
        }


@torch.no_grad()
def count_expert_rows(
    model: RoutedModel,
    input_ids: Tensor,
    *,
    layout: TokenLayout | None = None,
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
        model.forward_hidden(input_ids, layout=layout)
    return torch.stack(counts)
