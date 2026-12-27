"""Rank-major gradient reduction for FSDP2 and ZeRO-1."""

from __future__ import annotations

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed.fsdp import FSDPModule
from torch.distributed.fsdp._fully_shard._fsdp_collectives import (
    DefaultAllocMixin,
    ReduceScatter,
)

from .kernels.bf16_grad import pack_bf16, reduce_bf16
from .kernels.rounding import RoundingKey, RoundingStream


class AllToAllReduceScatter(DefaultAllocMixin, ReduceScatter):
    """Exchange matrix gradients in BF16, keeping other spans in FP32."""

    def __init__(self, widths: list[int], keys: list[RoundingKey | None]) -> None:
        self.widths = widths
        self.keys = keys
        self.wire_widths = [
            n * (torch.bfloat16 if key is not None else torch.float32).itemsize
            for n, key in zip(widths, keys, strict=True)
        ]

    @classmethod
    def from_fsdp(
        cls, shards: list[tuple[int, bool]], key: RoundingKey, site: str
    ) -> AllToAllReduceScatter:
        # FSDP packs a fixed set of gradients, so adjacent spans can share a key.
        # ZeRO-1 supplies per-parameter keys because its active set can change.
        widths: list[int] = []
        keys: list[RoundingKey | None] = []
        for n, compress in shards:
            if widths and (keys[-1] is not None) == compress:
                widths[-1] += n
            else:
                keys.append(key.site(f"{site}:{len(keys)}") if compress else None)
                widths.append(n)
        return cls(widths, keys)

    def _pack(self, tensor: Tensor, rows: int) -> Tensor:
        if tensor.dtype != torch.float32 or tensor.numel() != rows * sum(self.widths):
            raise RuntimeError(
                "Expected an FP32 buffer matching the static wire layout. All managed "
                "trainable parameters must participate in gradient reduction."
            )
        send = tensor.new_empty((rows, sum(self.wire_widths)), dtype=torch.uint8)
        for part, target, key in zip(
            tensor.view(rows, -1).split(self.widths, dim=1),
            send.split(self.wire_widths, dim=1),
            self.keys,
            strict=True,
        ):
            if key is None:
                target.copy_(part.view(torch.uint8))
            else:
                pack_bf16(
                    part,
                    key.draws(RoundingStream.GRAD_REDUCE_SCATTER),
                    out=target.view(torch.bfloat16),
                )
        return send

    def __call__(
        self,
        output_tensor: Tensor,
        input_tensor: Tensor,
        group: dist.ProcessGroup,
        op: dist.ReduceOp | dist.ReduceOp.RedOpType,
        async_op: bool = False,
    ) -> None:
        if op != dist.ReduceOp.SUM:
            raise ValueError(
                "All-to-all reduce-scatter requires SUM with FSDP post-scaling"
            )
        send = self._pack(input_tensor, group.size())
        received = torch.empty_like(send)
        dist.all_to_all_single(received, send, group=group)
        for part, target, key in zip(
            received.split(self.wire_widths, dim=1),
            output_tensor.split(self.widths),
            self.keys,
            strict=True,
        ):
            if key is not None:
                reduce_bf16(part.view(torch.bfloat16), target)
            else:
                # Preceding compressed bytes can leave FP32 rows misaligned.
                if part.storage_offset() % 4 or part.stride(0) % 4:
                    part = part.clone(memory_format=torch.contiguous_format)
                target.copy_(part.view(torch.float32).sum(0))


def install_fsdp_collectives(
    module: FSDPModule,
    compressed: set[Tensor],
    *,
    key: RoundingKey,
    module_name: str = "",
) -> None:
    """Install all-to-all reduction for the selected post-shard DTensors."""
    # Only the internal parameter group exposes the exact packing order
    # and padding on uneven shards.
    for i, group in enumerate(module._get_fsdp_state()._fsdp_param_groups):
        shards = []
        for param in group.fsdp_params:
            p = param.sharded_param
            n = param.padded_sharded_param_size.numel()
            if p.requires_grad and n:
                shards.append((n, p in compressed))
        if any(compress for _, compress in shards):
            if key.device != group.device:
                raise ValueError(
                    "All-to-all reduce-scatter needs a RoundingKey on the model device"
                )
            module.set_force_sum_reduction_for_comms(True)
            module.set_custom_reduce_scatter(
                AllToAllReduceScatter.from_fsdp(shards, key, f"fsdp:{module_name}:{i}")
            )
