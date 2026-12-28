"""Select trainable decoder projections without changing checkpoint ownership."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor, Shard

from ..block_scaled_tensor import BlockScaledTensor
from ..hardware import training_gpu_family
from ..kernels.rounding import model_rounding_key
from ..layers.linear import Linear
from ..numerics import DType
from ..optimizer.sharding import local
from .base import Model

if TYPE_CHECKING:
    from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup

    from ..optimizer.adam import AdamW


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

    if any(bank.moe_plan is not None and bank.moe_plan.uses_peer for bank in banks):
        raise ValueError("close the peer workspace before changing expert kernels")
    for i, bank in enumerate(banks):
        bank.moe_plan = None
        bank.forward_dtype = DType.MXFP8 if enabled else DType.BF16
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


def training_blocks(model: nn.Module) -> dict[Tensor, tuple[int, int]]:
    """Resolve the selected projections after FSDP has replaced parameters."""
    from .moe import ExpertBank

    weights = []
    for module in model.modules():
        if isinstance(module, Linear) and module.mxfp8_training:
            weights.append(module.weight)
        elif (
            isinstance(module, ExpertBank)
            and module.weight_format == DType.BF16
            and module.forward_dtype == DType.MXFP8
        ):
            weights.extend(module.projection_weights())
    return dict.fromkeys(weights, (32, 32))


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
        and isinstance(local(p.sharded_param), BlockScaledTensor)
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


def _can_pack(p: Tensor, block_shape: tuple[int, int], optimizer: AdamW) -> bool:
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
        size % block == 0 for size, block in zip(shape[-2:], block_shape, strict=True)
    )


@torch.no_grad()
def pack_training_weights(
    model: nn.Module,
    blocks: dict[Tensor, tuple[int, int]],
    optimizer: torch.optim.Optimizer,
) -> None:
    """Replace trainable compute leaves once the exact FP32 owners are known."""
    from ..optimizer.adam import AdamW

    if not isinstance(optimizer, AdamW):
        raise TypeError("Packed MXFP8 training requires Loom AdamW or MuonAdamW")
    groups = [
        group
        for module in model.modules()
        if isinstance(module, FSDPModule)
        for group in module._get_fsdp_state()._fsdp_param_groups
    ]
    handles = {fp.sharded_param: fp for group in groups for fp in group.fsdp_params}

    for p, shape in blocks.items():
        if (
            not p.requires_grad
            or p.dtype != torch.bfloat16
            or not _can_pack(p, shape, optimizer)
        ):
            continue
        # Pack one leaf at a time so the full BF16 and packed models never coexist.
        optimizer.preserve_master(p)
        packed = BlockScaledTensor.quantize(
            local(p).detach(), DType.MXFP8, block_shape=shape
        )
        if isinstance(p, DTensor):
            p._local_tensor = packed
            handles[p]._sharded_param_data = packed.view(-1)
        else:
            torch.utils.swap_tensors(p, nn.Parameter(packed))

    for group in groups:
        _rank_major_gather(group)
