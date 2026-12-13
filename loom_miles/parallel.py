"""Translate Miles trainer options and expose Loom's rank groups to Miles."""

from __future__ import annotations

from typing import Any

import torch.distributed as dist

from loom.parallelism import ExpertParallel, Parallelism


def parallelism(backend: Any) -> Parallelism:
    return Parallelism(
        num_gpus=backend.world_size,
        cp=backend.context_parallel_size,
        ep=backend.expert_model_parallel_size,
        fsdp=backend.world_size // backend.dp_replicate_size,
    )


def initialize_parallelism(layout: Parallelism) -> ExpertParallel | None:
    """CP peers share a rollout shard. EP and FSDP overlay the same ranks."""
    from miles.backends.training_utils.parallel import ParallelState, set_parallel_state
    from miles.utils.distributed_utils import get_gloo_group
    from miles.utils.ft_utils.process_group_utils import GroupInfo

    def info(
        group: dist.ProcessGroup | None, cpu: dist.ProcessGroup | None = None
    ) -> GroupInfo:
        if group is None:
            raise RuntimeError("Miles requires an initialized process group")
        return GroupInfo(group.rank(), group.size(), group, gloo_group=cpu)

    layout.validate_runtime(dist.get_world_size())
    world = info(dist.group.WORLD, get_gloo_group())
    solo = world
    if layout.num_gpus > 1:
        local = dist.new_group([dist.get_rank()], use_local_synchronization=True)
        assert isinstance(local, dist.ProcessGroup)
        solo = info(local)
    dp, cp = world, solo
    if layout.cp > 1:
        cp = info(layout.create_context_group())
        # Each CP coordinate has its own view of all independent data ranks.
        columns = [list(range(i, layout.num_gpus, layout.cp)) for i in range(layout.cp)]
        data, _ = dist.new_subgroups_by_enumeration(columns)
        host, _ = dist.new_subgroups_by_enumeration(columns, backend="gloo")
        assert isinstance(data, dist.ProcessGroup)
        assert isinstance(host, dist.ProcessGroup)
        dp = info(data, host)

    experts = layout.create_expert_groups()
    ep, edp = solo, world
    if experts is not None:
        ep = info(experts.group)
        edp = info(experts.replica_group) if experts.replica_group is not None else solo
    set_parallel_state(
        ParallelState(
            intra_dp=dp,
            intra_dp_cp=world,
            cp=cp,
            ep=ep,
            edp=edp,
            tp=solo,
            pp=solo,
            etp=solo,
            indep_dp=solo,
        )
    )
    return experts
