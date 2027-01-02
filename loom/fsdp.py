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
from .expert_balance import BalanceableRouter
from .models.base import Model
from .optimizer.accumulation import (
    configure_gradient_accumulation,
    full_fine_tuning,
)
from .optimizer.sharding import block_shard_dims
from .parallelism import expert_shards

if TYPE_CHECKING:
    from .parallelism import Parallelism


def _expert_banks(model: nn.Module) -> tuple[nn.Module, ...]:
    return tuple(getattr(model, "expert_banks", tuple)())


def local_parameters(model: nn.Module, layout: Parallelism) -> set[nn.Parameter]:
    """Return the parameters that should stay outside FSDP."""
    # FSDP packs only non-None gradients. Every rank must pack the same tensors
    # even if different adapters or individual experts were active on each rank.
    multi = (
        getattr(model, "num_adapters", 1) > 1
        or getattr(model, "max_lora_rank", None) is not None
    )
    local = {
        p for p in model.parameters() if p.ndim == 0 or (multi and p.requires_grad)
    }
    # Expert balancing reads and updates the whole bias between forwards,
    # when FSDP has already resharded the projection weights.
    local.update(
        m.selection_bias
        for m in model.modules()
        if isinstance(m, BalanceableRouter) and m.router_weight.requires_grad
    )
    # The root group would keep the full head alongside its shard throughout
    # the decoder. Replicate frozen weights to avoid both all-gathers.
    if isinstance(model, Model):
        head = model.lm_head.get_parameter("weight")
        if not head.requires_grad:
            local.add(head)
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


def _training_placements(model: nn.Module, layout: Parallelism) -> dict[int, Shard]:
    """Plan packed weights before FSDP starts replacing the original parameters."""
    from .models.mxfp8 import training_blocks

    experts = expert_shards(model) if layout.ep > 1 else set()
    placements = {}
    for p, block in training_blocks(model).items():
        expert = p in experts
        dim, _ = block_shard_dims(
            p.shape,
            block,
            fsdp=layout.efsdp if expert else layout.fsdp,
            replicas=layout.expert_replicas if expert else layout.dense_replicas,
        )
        # Do not keep the original, unsharded weights alive.
        placements[id(p)] = Shard(dim)
    return placements


def _shard_unit(
    module: nn.Module,
    mesh: DeviceMesh,
    ignored: set[nn.Parameter],
    placements: dict[int, Shard],
    *,
    expert_bank: bool = False,
) -> None:
    shards = mesh.size(-1)

    def placement(p: nn.Parameter) -> Shard:
        if id(p) in placements:
            return placements[id(p)]
        # Frozen packed banks can split across experts or rows, never across K.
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
    placements: dict[int, Shard],
    defer_replica_sync: bool,
) -> None:
    # Hold the EP coordinate fixed. Ranks at that position in consecutive
    # dispatch groups store complementary pieces of the same expert weights.
    grid = DeviceMesh(
        device,
        ranks.view(layout.expert_replicas, layout.efsdp, layout.ep),
        mesh_dim_names=("replicate", "efsdp", "ep"),
    )
    mesh = (
        grid["efsdp"]
        if layout.expert_replicas == 1 or defer_replica_sync
        else grid["replicate", "efsdp"]
    )

    for bank in banks:
        _shard_unit(bank, mesh, ignored, placements, expert_bank=True)
        assert isinstance(bank, FSDPModule)
        # Dispatch already summed contributions from every source in an EP
        # group. The optimizer handles the remaining replica average.
        bank.set_gradient_divide_factor(float(mesh.size() * layout.ep))
        if device == "cpu":
            bank.set_force_sum_reduction_for_comms(True)


def shard_model(
    model: nn.Module, layout: Parallelism, *, defer_replica_sync: bool = False
) -> None:
    """Shard the input embedding, expert banks, decoder blocks and root parameters."""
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
    placements = _training_placements(model, layout)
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
    # For ZeRO-1, FSDP reduces only within a compute shard group. Retain
    # the parent mesh for the optimizer's replica collectives at step time.
    if defer_replica_sync and mesh.ndim == 2:
        mesh = mesh["fsdp"]
    if full_fine_tuning(model):
        configure_gradient_accumulation(model)
    if isinstance(model, Model):
        embedding = model.input_embedding()
        if (
            embedding is not None
            and embedding.weight not in ignored
            and embedding.weight is not model.lm_head.weight
        ):
            # Input embeddings can be large. In the root FSDP parameter group,
            # the full table stays in memory throughout the decoder. Shard it
            # separately so we can free it right after lookup.
            _shard_unit(embedding, mesh, ignored, placements)
            assert isinstance(embedding, FSDPModule)
            # Embedding backward only needs the token IDs and output gradients.
            embedding.set_unshard_in_backward(False)
    for bank in banks:
        prepare = getattr(bank, "prepare_for_fsdp", None)
        if prepare is not None and any(
            isinstance(p, BlockScaledTensor) and p not in ignored
            for p in bank.parameters()
        ):
            prepare()
    sharded_banks = set()
    if layout.ep > 1 and layout.efsdp > 1:
        _shard_experts(
            banks, layout, ranks, device, ignored, placements, defer_replica_sync
        )
        sharded_banks = set(banks)
    forward_order = []
    for block in blocks:
        _shard_unit(block, mesh, ignored, placements)
        forward_order.append(block)
        if sharded_banks:
            forward_order.extend(m for m in block.modules() if m in sharded_banks)
    # Prefetch one unit ahead. With E-FSDP, attention overlaps the current
    # expert gather and the experts overlap the next block's dense gather.
    # FSDP already prefetches in reverse execution order during backward.
    for current, following in pairwise(forward_order):
        current.set_modules_to_forward_prefetch([following])
    _shard_unit(model, mesh, ignored, placements)
    if hasattr(model, "expert_row_counts"):
        register_fsdp_forward_method(model, "expert_row_counts")
    setattr(model, "loom_parallelism", layout)
    if getattr(model, "_compressed_gradients", None):
        from .fsdp_collectives import install_fsdp_collectives
        from .kernels.rounding import model_rounding_key
        from .parameter_policy import compressed_gradients

        compressed = compressed_gradients(model)
        key = model_rounding_key(model)
        for name, module in model.named_modules():
            if isinstance(module, FSDPModule):
                install_fsdp_collectives(module, compressed, key=key, module_name=name)
