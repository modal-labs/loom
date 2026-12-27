"""Select trainable decoder projections without changing checkpoint ownership."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor, Shard

from ..block_scaled_tensor import MXFP8Parameter
from ..hardware import training_gpu_family
from ..host_memory import local_memory
from ..kernels.rounding import model_rounding_key
from ..layers.linear import Linear
from ..optimizer.sharding import local
from .base import Model

if TYPE_CHECKING:
    from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup

    from ..optimizer.adam import MasterAdamW


def configure_mxfp8_training(model: nn.Module, *, enabled: bool) -> None:
    """Bind stable projection names before EP and FSDP setup."""
    layers = getattr(model, "decoder_layers", None)
    if not isinstance(model, Model) or layers is None:
        raise ValueError("MXFP8 training requires a Loom decoder")
    banks = getattr(model, "expert_banks", lambda: ())()
    key = None
    if enabled:
        excluded = model.full_finetuning_exclusions()
        if any(not p.requires_grad and p not in excluded for p in model.parameters()):
            raise ValueError(
                "MXFP8 training requires a fully trainable decoder without LoRA"
            )
        head = model.lm_head
        if not isinstance(head, nn.Linear) or head.weight.dtype != torch.bfloat16:
            raise ValueError("MXFP8 training requires BF16 model weights")
        device = head.weight.device
        if training_gpu_family(device) != "blackwell":
            raise ValueError("MXFP8 training requires Blackwell")
        key = model_rounding_key(model)
        # Narrow projections spend more time casting than they save on GEMMs.
        minimum = min(head.in_features, 2048)

    for i, bank in enumerate(banks):
        bank.mxfp8_training = enabled
        bank.grad_key = key.site(f"experts.{i}") if key else None

    converted = False
    for i, layer in enumerate(layers()):
        for path, proj in layer.named_modules():
            if type(proj) is not Linear:
                continue
            proj.mxfp8_training = (
                enabled
                and not proj.fp32_output
                and proj.weight.requires_grad
                and min(proj.weight.shape) >= minimum
                and all(d % 32 == 0 for d in proj.weight.shape)
            )
            proj.grad_key = (
                key.site(f"linear.{i}.{path}") if proj.mxfp8_training and key else None
            )
            converted |= proj.mxfp8_training
    if enabled and not converted and not banks:
        raise ValueError("No projections support MXFP8 training in this decoder")
    model.mxfp8_training = enabled


def training_weights(model: nn.Module) -> Iterator[Tensor]:
    """Iterate over the projections selected before sharding."""
    from .moe import ExpertBank

    for module in model.modules():
        if isinstance(module, Linear) and module.mxfp8_training:
            yield module.weight
        elif isinstance(module, ExpertBank) and module.mxfp8_training:
            yield module.gate_up_proj
            yield module.down_proj


def _rank_major_gather(group: FSDPParamGroup) -> None:
    """Let the extension interleave row shards separately for codes and scales.

    FSDP otherwise reshapes both components to the logical weight size. Keep
    the actual placement for reducing the dense gradient.
    """
    original = group._all_gather_output_fn
    rows = [
        p
        for p in group.fsdp_params
        if p.fsdp_placement.dim == 1
        and isinstance(local(p.sharded_param), MXFP8Parameter)
    ]
    if not rows:
        return

    def gather(*args: Any, **kwargs: Any) -> None:
        try:
            for p in rows:
                p.fsdp_placement = Shard(0)
            original(*args, **kwargs)
        finally:
            for p in rows:
                p.fsdp_placement = Shard(1)

    group._all_gather_output_fn = gather


def _can_pack(p: Tensor, optimizer: MasterAdamW) -> bool:
    # Only independent full tiles may be quantized on different ranks.
    if isinstance(p, DTensor):
        placement = p.placements[-1]
        assert isinstance(placement, Shard)
        if p.size(placement.dim) % p.device_mesh.size(-1):
            return False
    shape = list(local(p).shape)
    if optimizer.shards and (shard := optimizer.shards.get(p)):
        if shape[shard.dim] % shard.group.size():
            return False
        shape[shard.dim] = shard.length
    return min(shape) > 0 and all(
        size % block == 0
        for size, block in zip(shape[-2:], MXFP8Parameter.tile_shape, strict=True)
    )


@torch.no_grad()
def pack_training_weights(model: nn.Module, optimizer: MasterAdamW) -> None:
    """Replace trainable compute leaves once the exact FP32 owners are known."""
    groups = [
        group
        for module in model.modules()
        if isinstance(module, FSDPModule)
        for group in module._get_fsdp_state()._fsdp_param_groups
    ]
    handles = {fp.sharded_param: fp for group in groups for fp in group.fsdp_params}

    def pack(p: Tensor) -> None:
        if (
            not p.requires_grad
            or p.dtype != torch.bfloat16
            or not _can_pack(p, optimizer)
        ):
            return
        if p in optimizer.initial_masters:
            return
        # Process one leaf at a time so that setup does not retain the original
        # model alongside the packed model and optimizer master.
        source = optimizer.state_parameter(p).detach()
        if p in optimizer.offloaded:
            with local_memory(p.device):
                master = torch.empty_like(
                    source,
                    device="cpu",
                    pin_memory=True,
                    dtype=torch.float32,
                    memory_format=torch.contiguous_format,
                ).copy_(source)
        else:
            master = source.to(
                torch.float32, copy=True, memory_format=torch.contiguous_format
            )
        optimizer.initial_masters[p] = master
        packed = MXFP8Parameter.pack(local(p).detach())
        if isinstance(p, DTensor):
            p._local_tensor = packed
            handles[p]._sharded_param_data = packed.view(-1)
        else:
            torch.utils.swap_tensors(p, nn.Parameter(packed))

    for weight in training_weights(model):
        pack(weight)

    for group in groups:
        _rank_major_gather(group)
