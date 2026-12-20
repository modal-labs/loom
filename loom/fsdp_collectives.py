"""Rank-major weight and gradient communication for FSDP2 and ZeRO-1."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed.fsdp import FSDPModule
from torch.distributed.fsdp._fully_shard._fsdp_collectives import (
    DefaultAllGather,
    DefaultAllocMixin,
    ReduceScatter,
)

from .block_scaled_tensor import BlockScaledTensor, _local
from .kernels.mxfp8_wire import pack_mxfp8, unpack_mxfp8, wire_bytes
from .numerics import DType, ParameterNumerics

if TYPE_CHECKING:
    from .kernels.rounding import RoundingKey


def _typed(data: Tensor, dtype: torch.dtype) -> Tensor:
    # FSDP concatenates mixed-dtype inputs as bytes without alignment padding.
    # contiguous() alone can return the same single-row misaligned view.
    if data.storage_offset() % dtype.itemsize or data.stride(0) % dtype.itemsize:
        data = data.clone(memory_format=torch.contiguous_format)
    return data.view(dtype)


class _Wire:
    """Partition each row into MXFP8 spans and byte-preserving spans."""

    def __init__(
        self,
        shards: list[tuple[int, torch.dtype, bool]],
        *,
        key: RoundingKey | None = None,
        site: str = "",
        keys: list[RoundingKey | None] | None = None,
    ) -> None:
        self.widths: list[int] = []
        self.wire_widths: list[int] = []
        self.dtypes: list[torch.dtype | None] = []
        for n, dtype, quantize in shards:
            if quantize and dtype not in (torch.float32, torch.bfloat16):
                raise ValueError("MXFP8 FSDP transport requires FP32 or BF16 inputs")
            width = n * dtype.itemsize
            kind = dtype if quantize else None
            # Adjacent MXFP8 shards can share a launch only if no block of
            # 32 values would straddle a parameter boundary.
            if (
                self.dtypes
                and keys is None
                and self.dtypes[-1] == kind
                and (not quantize or self.widths[-1] % (32 * dtype.itemsize) == 0)
            ):
                self.widths[-1] += width
                self.wire_widths[-1] += wire_bytes(n) if quantize else width
            else:
                self.widths.append(width)
                self.wire_widths.append(wire_bytes(n) if quantize else width)
                self.dtypes.append(kind)

        # ZeRO-1 supplies per-parameter keys because the active set can change.
        self.keys = (
            keys
            if keys is not None
            else [
                key.site(f"{site}:{i}")
                if key is not None and dtype is not None
                else None
                for i, dtype in enumerate(self.dtypes)
            ]
        )

    def pack(self, tensor: Tensor, rows: int) -> Tensor:
        raw = tensor.view(torch.uint8).view(rows, -1)
        if raw.size(1) != sum(self.widths):
            raise RuntimeError(
                "FSDP buffer differs from the static wire layout. All managed "
                "trainable parameters must participate in gradient reduction."
            )
        pieces = [
            pack_mxfp8(_typed(part, dtype), key=key) if dtype is not None else part
            for part, dtype, key in zip(
                raw.split(self.widths, dim=1), self.dtypes, self.keys, strict=True
            )
        ]
        return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=1)

    def unpack(self, packed: Tensor, output: Tensor, *, reduce: bool) -> None:
        raw = output.view(torch.uint8)
        if not reduce:
            raw = raw.view(packed.size(0), -1)
        for part, target, dtype in zip(
            packed.split(self.wire_widths, dim=1),
            raw.split(self.widths, dim=-1),
            self.dtypes,
            strict=True,
        ):
            if dtype is not None:
                n = target.size(-1) // dtype.itemsize
                part = unpack_mxfp8(part, n, dtype=dtype, reduce=reduce)
            elif reduce:
                part = (
                    _typed(part, output.dtype)
                    .sum(0, dtype=torch.float32)
                    .to(output.dtype)
                )
            target.copy_(part.view(torch.uint8))


class MXFP8AllGather(DefaultAllGather):
    def __init__(self, shards: list[tuple[int, torch.dtype, bool]]) -> None:
        self.wire = _Wire(shards)

    def __call__(
        self,
        output_tensor: Tensor,
        input_tensor: Tensor,
        group: dist.ProcessGroup,
        async_op: bool = False,
    ) -> None:
        send = self.wire.pack(input_tensor, 1)
        received = send.new_empty((group.size(), send.size(1)))
        # FSDP records its completion event on this stream after unpacking.
        dist.all_gather_single(received.flatten(), send.flatten(), group=group)
        self.wire.unpack(received, output_tensor, reduce=False)


class MXFP8ReduceScatter(DefaultAllocMixin, ReduceScatter):
    def __init__(
        self,
        shards: list[tuple[int, torch.dtype, bool]],
        *,
        key: RoundingKey | None = None,
        site: str = "",
        keys: list[RoundingKey | None] | None = None,
    ) -> None:
        self.wire = _Wire(shards, key=key, site=site, keys=keys)

    def __call__(
        self,
        output_tensor: Tensor,
        input_tensor: Tensor,
        group: dist.ProcessGroup,
        op: dist.ReduceOp | dist.ReduceOp.RedOpType,
        async_op: bool = False,
    ) -> None:
        if op != dist.ReduceOp.SUM:
            raise ValueError("MXFP8 reduce-scatter requires SUM with FSDP post-scaling")
        send = self.wire.pack(input_tensor, group.size())
        received = torch.empty_like(send)
        dist.all_to_all_single(received, send, group=group)
        self.wire.unpack(received, output_tensor, reduce=True)


def install_fsdp_collectives(
    module: FSDPModule,
    policies: Mapping[Tensor, ParameterNumerics],
    *,
    key: RoundingKey | None = None,
    module_name: str = "",
) -> None:
    """Install only the requested transports, keyed by post-shard DTensors."""
    if not policies:
        return
    # Only the internal parameter group exposes the exact packing order
    # and padding on uneven shards.
    for i, group in enumerate(module._get_fsdp_state()._fsdp_param_groups):
        gather, scatter = [], []
        for param in group.fsdp_params:
            p = param.sharded_param
            if isinstance(_local(p), BlockScaledTensor):
                # Ask the tensor's FSDP hook for the actual wire components.
                # A row shard keeps its outer scales locally.
                gather.extend(
                    (t.numel(), t.dtype, False) for t in param.all_gather_inputs
                )
                continue
            n = param.padded_sharded_param_size.numel()
            if not n:
                continue
            policy = policies.get(p)
            ag = policy is not None and policy.forward_all_gather == DType.MXFP8
            rs = policy is not None and policy.gradient_reduce_scatter == DType.MXFP8
            # FSDP resolves mixed precision per parameter before lazy init.
            # Reduction follows the gradient dtype independently of the cast.
            mp = param.mp_policy
            dtype = p.dtype
            if dtype.is_floating_point and mp.param_dtype is not None:
                dtype = mp.param_dtype
            gather.append((n, dtype, ag))
            if p.requires_grad:
                scatter.append((n, mp.reduce_dtype or p.grad_dtype or dtype, rs))
        if any(ag for _, _, ag in gather):
            module.set_custom_all_gather(MXFP8AllGather(gather))
        if any(rs for _, _, rs in scatter):
            if key is None or key.device != group.device:
                raise ValueError(
                    "MXFP8 reduce-scatter needs a RoundingKey on the model device"
                )
            module.set_force_sum_reduction_for_comms(True)
            module.set_custom_reduce_scatter(
                MXFP8ReduceScatter(scatter, key=key, site=f"fsdp:{module_name}:{i}")
            )
