"""MXFP4 expert banks with native forward and MXFP8 backward operands."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch import nn

from loom.block_scaled_tensor import BlockScaledTensor
from loom.kernels.attention import AttentionBackend
from loom.layers.moe_config import MoEActivation
from loom.numerics import DType
from loom.train import ActivationCheckpointing

from .moe import ExpertBank, RoutedModel

if TYPE_CHECKING:
    from loom.kernels.moe.blockscaled import NativeMXFP4Weight
    from loom.kernels.rounding_rng import SeedGenerator
    from loom.train import TrainingConfig


class MXFP4ExpertBank(ExpertBank):
    backward_dtype = DType.MXFP8
    grad_rng: SeedGenerator | None = None
    _reload_operands = False

    def __init__(
        self,
        hidden: int,
        intermediate: int,
        experts: int,
        expert_range: tuple[int, int] | None,
        *,
        activation: MoEActivation,
    ) -> None:
        super().__init__(hidden, intermediate, experts, expert_range)
        self.activation = activation
        self.allocate()

    def allocate(self, device: torch.device | None = None) -> None:
        start, stop = self.expert_range
        h, i = self.hidden_size, self.intermediate_size
        for name, n, k in (("gate_up_proj", 2 * i, h), ("down_proj", h, i)):
            shape = (stop - start, n, k // 32)
            packed = BlockScaledTensor(
                torch.empty((*shape, 16), dtype=torch.uint8, device=device),
                torch.empty(shape, dtype=torch.uint8, device=device),
                format=DType.MXFP4,
            )
            setattr(self, name, nn.Parameter(packed, requires_grad=False))

    def checkpoint_parts(
        self, prefix: str, data: str, scales: str
    ) -> dict[str, torch.Tensor]:
        """Expose per-expert destinations, interleaving gate and up rows."""
        parts = {}
        for key, weight, rows in (
            ("w1", self.gate_up_proj, slice(0, None, 2)),
            ("w3", self.gate_up_proj, slice(1, None, 2)),
            ("w2", self.down_proj, slice(None)),
        ):
            assert isinstance(weight, BlockScaledTensor)
            for offset, expert in enumerate(range(*self.expert_range)):
                name = f"{prefix}.{expert}.{key}."
                parts[name + data] = weight.blocks[offset, rows].flatten(1)
                parts[name + scales] = weight.scales[offset, rows]
        return parts

    def prepare_for_fsdp(self) -> None:
        self.release_operands()

    def release_operands(self) -> None:
        """Rebuild the kernel's scale layout per call, including backward."""
        self._reload_operands = True
        self.__dict__.pop("_prepared", None)

    def _operand(self, name: str) -> NativeMXFP4Weight:
        from loom.kernels.moe.blockscaled import NativeMXFP4Weight

        def load() -> NativeMXFP4Weight:
            weight: BlockScaledTensor = getattr(self, name)
            return NativeMXFP4Weight.from_checkpoint(
                *weight.parts, grad_rng=self.grad_rng
            )

        value = load()
        return replace(value, reload=load) if self._reload_operands else value

    def operands(self) -> tuple[NativeMXFP4Weight, NativeMXFP4Weight]:
        def prepare() -> tuple[NativeMXFP4Weight, NativeMXFP4Weight]:
            return self._operand("gate_up_proj"), self._operand("down_proj")

        if self._reload_operands:
            return prepare()
        # Scales are permuted once, the E2M1 data aliases checkpoint bytes.
        stamp = (
            id(self.grad_rng),
            *(
                (id(t), t._version)
                for p in self.parameters(recurse=False)
                if isinstance(p, BlockScaledTensor)
                for t in p.parts
            ),
        )
        if getattr(self, "_stamp", None) != stamp or not hasattr(self, "_prepared"):
            self._prepared = prepare()
            self._stamp = stamp
        return self._prepared


class MXFP4Model(RoutedModel):
    """MLA decoders with frozen MXFP4 experts and MXFP8 input gradients."""

    attention_backend = AttentionBackend.SPARSE_MLA
    cp_attention_strategy = "all-gather"
    cp_attention_backend: AttentionBackend | None = None
    _compute = DType.MXFP4

    def configure_context_parallel(
        self, *, backend: AttentionBackend = AttentionBackend.AUTO
    ) -> None:
        if backend not in (AttentionBackend.AUTO, self.attention_backend):
            raise ValueError(f"This decoder uses {self.attention_backend} attention")
        self.cp_attention_backend = self.attention_backend

    def configure_training(self, config: TrainingConfig) -> None:
        if config.attention not in (self.attention_backend, AttentionBackend.AUTO):
            raise ValueError(f"This decoder uses {self.attention_backend} attention")
        if config.experts not in ("auto", "cute") or config.expert_compute not in (
            DType.BF16,  # TrainingConfig default for checkpoint-selected arithmetic.
            DType.MXFP4,
        ):
            raise ValueError("This decoder uses native MXFP4 experts")
        if config.expert_grad_rounding not in ("nearest", "stochastic"):
            raise ValueError("Expected nearest or stochastic expert gradient rounding")
        policy = config.activation_checkpointing
        self.checkpointing = policy == ActivationCheckpointing.LAYER
        self._save_preactivation = policy.preactivation if policy else None
        self._expert_backend = "cute"
        if config.expert_grad_rounding == "stochastic":
            from loom.kernels.rounding_rng import SeedGenerator

            rank = dist.get_rank() if dist.is_initialized() else 0
            self.rounding_rng = SeedGenerator(
                torch.initial_seed() ^ rank, next(self.parameters()).device
            )
        else:
            self.rounding_rng = None
        for bank in self.expert_banks():
            assert isinstance(bank, MXFP4ExpertBank)
            bank.grad_rng = self.rounding_rng
            # Layer checkpointing also releases the duplicate, interleaved
            # scales between layers. The E2M1 data always aliases the weights.
            if self.checkpointing:
                bank.release_operands()
        if config.parallelism.ep == 1:
            self._prepare_experts()

    def expert_precision(self, backend: str, pretrained: bool) -> dict[str, object]:
        return {
            **super().expert_precision(backend, pretrained),
            "resident_dtype": DType.MXFP4,
            "forward_arithmetic": DType.MXFP4,
            "input_gradient_arithmetic": DType.MXFP8,
        }
