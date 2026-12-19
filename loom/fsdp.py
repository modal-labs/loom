"""Composable sharding for dense parameters and distributed expert banks."""

from __future__ import annotations

from itertools import pairwise
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import (
    FSDPModule,
    MixedPrecisionPolicy,
    fully_shard,
    register_fsdp_forward_method,
)
from torch.distributed.tensor import Shard

from .block_scaled_tensor import BlockScaledTensor, prepare_block_scaled_fsdp
from .numerics import DType
from .parallelism import expert_shards

if TYPE_CHECKING:
    from .parallelism import Parallelism


def _expert_banks(model: nn.Module) -> tuple[nn.Module, ...]:
    return tuple(getattr(model, "expert_banks", tuple)())


def local_parameters(model: nn.Module, layout: Parallelism) -> set[nn.Parameter]:
    """Keep host tables and parameters managed by Loom's reducer outside FSDP."""
    # FSDP packs only non-None gradients. Every rank must pack the same tensors
    # even if different adapters or individual experts were active on each rank.
    multi = (
        getattr(model, "num_adapters", 1) > 1
        or getattr(model, "max_lora_rank", None) is not None
    )
    local = {
        p for p in model.parameters() if p.ndim == 0 or (multi and p.requires_grad)
    }
    # FSDP2 requires one original dtype per trainable reduction group. Keep
    # small FP32 decay and norm vectors replicated beside BF16 projections.
    if any(
        p.ndim >= 2 and p.requires_grad and p.dtype == torch.bfloat16
        for p in model.parameters()
    ):
        local.update(
            p
            for p in model.parameters()
            if p.requires_grad and p.ndim == 1 and p.dtype == torch.float32
        )
    local.update(
        model.get_parameter(name) for name in getattr(model, "host_parameter_names", ())
    )
    banks = _expert_banks(model)
    if layout.ep > 1:
        if not hasattr(model, "expert_sharded_parameters"):
            raise ValueError(
                "EP requires the model to declare expert_sharded_parameters()"
            )
        owners = expert_shards(model)
        bank_parameters = {p for bank in banks for p in bank.parameters()}
        if layout.efsdp == 1:
            # Even without a bank hook, these are distinct weights on EP peers.
            # Dense FSDP would splice together rows from unrelated experts.
            local.update(owners)
        elif not owners.issubset(bank_parameters):
            raise ValueError(
                "E-FSDP requires expert_banks() covering every expert shard"
            )
        # Shared LoRA factors are used on the source before dispatch.
        local.update(bank_parameters - owners)
    else:
        for bank in banks:
            if isinstance(bank, nn.ModuleList):
                local.update(p for p in bank.parameters() if p.requires_grad)
    return local


def _move_staged_block_scaled(
    module: nn.Module, target: torch.device, ignored: set[nn.Parameter]
) -> None:
    # PyTorch FSDP2's _move_states_to_device wraps moved params with default requires_grad=True.
    for submod in module.modules():
        for name, param in list(submod._parameters.items()):
            if (
                isinstance(param, BlockScaledTensor)
                and param not in ignored
                and param.device != target
            ):
                submod._parameters[name] = nn.Parameter(
                    param.to(target), requires_grad=False
                )


def _shard_unit(
    module: nn.Module,
    mesh: DeviceMesh,
    ignored: set[nn.Parameter],
    *,
    expert_bank: bool = False,
) -> None:
    shards = mesh.size(-1)
    target = (
        torch.device("cuda", torch.cuda.current_device())
        if mesh.device_type == "cuda"
        else torch.device(mesh.device_type)
    )
    _move_staged_block_scaled(module, target, ignored)

    def placement(p: nn.Parameter) -> Shard:
        # Packed banks can split across experts or rows, never across K.
        # Unlike dense parameters their physical components cannot be padded.
        if p.size(0) % shards:
            if isinstance(p, BlockScaledTensor):
                if p.ndim != 3 or p.size(1) % shards:
                    raise ValueError(
                        "block-scaled FSDP needs evenly split experts or rows"
                    )
                return Shard(1)
            if expert_bank and p.ndim > 1 and p.size(1) % shards == 0:
                return Shard(1)
        return Shard(0)

    fully_shard(
        module,
        mesh=mesh,
        ignored_params=ignored,
        shard_placement_fn=placement,
        # Keep accumulation and replica reductions in FP32. The MXFP8 hook
        # quantizes only for transport and returns an FP32 shard.
        mp_policy=MixedPrecisionPolicy(reduce_dtype=torch.float32),
        reshard_after_forward=True,
    )
    prepare_block_scaled_fsdp(module)


def _shard_experts(
    banks: tuple[nn.Module, ...],
    layout: Parallelism,
    ranks: torch.Tensor,
    device: str,
    ignored: set[nn.Parameter],
) -> None:
    # Hold the EP coordinate fixed. Ranks at that position in consecutive
    # dispatch groups store complementary pieces of the same expert weights.
    grid = DeviceMesh(
        device,
        ranks.view(layout.expert_replicas, layout.efsdp, layout.ep),
        mesh_dim_names=("replicate", "efsdp", "ep"),
    )
    mesh = grid["efsdp"] if layout.expert_replicas == 1 else grid["replicate", "efsdp"]

    for bank in banks:
        _shard_unit(bank, mesh, ignored, expert_bank=True)
        assert isinstance(bank, FSDPModule)
        # Dispatch already summed contributions from every source in an EP
        # group. Average over the whole training world just like dense weights.
        bank.set_gradient_divide_factor(float(layout.num_gpus))
        if device == "cpu":
            bank.set_force_sum_reduction_for_comms(True)


def shard_model(model: nn.Module, layout: Parallelism) -> None:
    """Shard expert banks, decoder blocks and the remaining root parameters."""
    if not dist.is_initialized():
        raise ValueError("FSDP requires an initialized torch.distributed process group")
    layout.validate_runtime(dist.get_world_size())
    if isinstance(model, FSDPModule):
        raise ValueError("apply FSDP once to an unwrapped model")
    ep = getattr(model, "expert_parallel", None)
    if (ep.group.size() if ep else 1) != layout.ep:
        raise ValueError("configure the requested expert parallelism before FSDP")
    if getattr(model, "_fsdp_wire_layout", layout) != layout:
        raise ValueError("FSDP wire formats were configured for a different layout")

    ignored = local_parameters(model, layout)
    banks = _expert_banks(model)
    blocks = tuple(getattr(model, "decoder_layers", tuple)())
    device = next(model.parameters()).device.type
    ranks = torch.arange(layout.num_gpus, device="cpu")
    # CP determines the token layout only. Its peers can shard weights too.
    mesh = DeviceMesh(
        device,
        ranks if layout.dense_replicas == 1 else ranks.view(-1, layout.fsdp),
        mesh_dim_names=("fsdp",)
        if layout.dense_replicas == 1
        else ("replicate", "fsdp"),
    )
    for bank in banks:
        prepare = getattr(bank, "prepare_for_fsdp", None)
        if prepare is not None and any(
            isinstance(p, BlockScaledTensor) and p not in ignored
            for p in bank.parameters()
        ):
            prepare()
    sharded_banks = set()
    if layout.ep > 1 and layout.efsdp > 1:
        _shard_experts(banks, layout, ranks, device, ignored)
        sharded_banks = set(banks)
    forward_order = []
    for block in blocks:
        _shard_unit(block, mesh, ignored)
        forward_order.append(block)
        if sharded_banks:
            forward_order.extend(m for m in block.modules() if m in sharded_banks)
    # Prefetch one unit ahead. With E-FSDP, attention overlaps the current
    # expert gather and the experts overlap the next block's dense gather.
    # FSDP already prefetches in reverse execution order during backward.
    for current, following in pairwise(forward_order):
        current.set_modules_to_forward_prefetch([following])
    _shard_unit(model, mesh, ignored)
    if hasattr(model, "expert_row_counts"):
        register_fsdp_forward_method(model, "expert_row_counts")
    setattr(model, "loom_parallelism", layout)
    if getattr(model, "_fsdp_wire", None):
        from .fsdp_collectives import install_fsdp_collectives
        from .kernels.rounding_rng import SeedGenerator
        from .parameter_policy import wire_policies

        policies = wire_policies(model, layout)
        rng = None
        if any(p.gradient_reduce_scatter == DType.MXFP8 for p in policies.values()):
            # Reductions run concurrently with expert activation casts. Keep
            # their random draws independent of cross-stream scheduling.
            seed = torch.initial_seed() ^ dist.get_rank() ^ 0x46534450
            rng = SeedGenerator(seed, next(model.parameters()).device)
            setattr(model, "fsdp_rounding_rng", rng)
        for module in model.modules():
            if isinstance(module, FSDPModule):
                install_fsdp_collectives(module, policies, rng=rng)
