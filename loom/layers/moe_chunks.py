"""Overlap source-token chunks on independent EP communicators and CUDA streams."""

from dataclasses import dataclass

import torch
import torch.distributed as dist

from loom.layers.moe import routed_moe


@dataclass
class ChunkStreams:
    group: object
    stream: torch.cuda.Stream
    projection: torch.cuda.Stream
    peer_plan: object | None = None


def prepare(group, chunks, device, *, peer_capacity=None):
    if chunks < 2:
        raise ValueError("at least two chunks are needed for overlap")
    ranks = dist.get_process_group_ranks(group)
    streams = [
        ChunkStreams(
            dist.new_group(ranks, use_local_synchronization=True),
            torch.cuda.Stream(device),
            torch.cuda.Stream(device),
        )
        for _ in range(chunks)
    ]
    if peer_capacity is not None:
        from loom.kernels.nvlink_moe import prepare_peer_plan

        for c in streams:
            c.peer_plan = prepare_peer_plan(
                c.group, device, **peer_capacity, graphable=True
            )
    return streams


def run(x, ids, scores, *banks, plan, events=None, **kwargs):
    if x.size(0) < len(plan):
        raise ValueError("each source chunk needs at least one token")
    current = torch.cuda.current_stream(x.device)
    if events is not None:
        events["start"] = torch.cuda.Event(enable_timing=True)
        events["start"].record()
    for c in plan:
        c.stream.wait_stream(current)
    outputs = []
    for c, xx, ii, ss in zip(
        plan,
        x.tensor_split(len(plan)),
        ids.tensor_split(len(plan)),
        scores.tensor_split(len(plan)),
        strict=True,
    ):
        with torch.cuda.stream(c.stream):
            outputs.append(
                routed_moe(
                    xx,
                    ii,
                    ss,
                    *banks,
                    **kwargs,
                    group=c.group,
                    peer_plan=c.peer_plan,
                    projection_stream=c.projection,
                )
            )
    for c, y in zip(plan, outputs, strict=True):
        current.wait_stream(c.stream)
        y.record_stream(current)
    return torch.cat(outputs)
