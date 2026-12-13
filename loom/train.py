"""Shared training setup, warmup, step metrics and CLI options."""

from __future__ import annotations

import argparse
import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from copy import deepcopy

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.tensor import DTensor
from torch.nn.parallel import DistributedDataParallel

from .engine import Microbatch, balances_causal_shards, context_shard_widths
from .flops import estimate_model_flops
from .hardware import require_training_gpu
from .kernels.cp_layout import aligned_document_lengths
from .numerics import DType
from .parallelism import Parallelism

DEFAULT_LORA_RANK = 32
DEFAULT_MICROBATCH_TOKENS = 1 << 18
BF16_MOE_TOKENS_PER_RANK = 49152


@contextmanager
def training_device(*, blackwell_only: bool = False) -> Iterator[torch.device]:
    """Bind this worker to its device and initialize the torchrun process group."""
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    family = require_training_gpu(device)
    if blackwell_only and family != "blackwell":
        raise ValueError("CuTe experts and peer EP require a Blackwell GPU")
    torch.cuda.set_device(device)
    if int(os.environ.get("WORLD_SIZE", 1)) > 1:
        # Peer workspaces register symmetric memory before the first collective.
        # Eager NCCL initialization binds the communicator to this worker's GPU.
        dist.init_process_group("nccl", device_id=device)
    yield device
    # On worker failure torchrun terminates peers, including those inside collectives.
    if dist.is_initialized():
        dist.destroy_process_group()


def training_optimizer(
    model: nn.Module,
    device: torch.device,
    lr: float,
    *,
    broadcast_buffers: bool = True,
    parallelism: Parallelism | None = None,
) -> tuple[nn.Module, torch.optim.AdamW]:
    from .fsdp import local_parameters

    runner = model
    configured = getattr(model, "loom_parallelism", None)
    layout = (
        parallelism or configured or getattr(model, "_fsdp_wire_layout", Parallelism())
    )
    if layout != getattr(model, "_fsdp_wire_layout", layout):
        raise ValueError("optimizer parallelism differs from the FSDP wire layout")
    if configured is not None and layout != configured:
        raise ValueError("optimizer parallelism differs from the model's FSDP mesh")
    if layout.fsdp > 1:
        if configured is None:
            layout.configure_fsdp(model)
    elif (
        dist.is_initialized()
        and dist.get_world_size() > 1
        and getattr(model, "expert_parallel", None) is None
    ):
        from .block_scaled_tensor import prepare_block_scaled_ddp

        prepare_block_scaled_ddp(model)
        runner = DistributedDataParallel(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            broadcast_buffers=broadcast_buffers,
            gradient_as_bucket_view=True,
            find_unused_parameters=getattr(model, "ddp_find_unused_parameters", False),
        )
    # Fused AdamW cannot mix DTensors and ordinary tensors in one call.
    # Keep the same split when saving or loading at a different FSDP degree.
    local = local_parameters(model, layout)
    owners = (
        set(model.expert_sharded_parameters())
        if getattr(model, "expert_parallel", None) is not None
        else set()
    )
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [
        {"params": group}
        for group in (
            [p for p in params if p not in owners and p not in local],
            [p for p in params if p in owners],
            [p for p in params if p not in owners and p in local],
        )
        if group
    ]
    optimizer = torch.optim.AdamW(
        groups, lr=lr, fused=device.type == "cuda", foreach=False
    )
    return runner, optimizer


@contextmanager
def temporary_update(
    runner: nn.Module, optimizer: torch.optim.AdamW
) -> Iterator[torch.optim.AdamW]:
    """Isolate a warmup or trace replay from the adapter, AdamW and RNG state."""
    model = runner.module if isinstance(runner, DistributedDataParallel) else runner
    cursors = [
        (rng, rng.state_dict())
        for name in ("rounding_rng", "fsdp_rounding_rng")
        if (rng := getattr(model, name, None)) is not None
    ]
    params = [
        p.detach().to_local() if isinstance(p, DTensor) else p.detach()
        for group in optimizer.param_groups
        for p in group["params"]
    ]
    saved = [p.detach().clone() for p in params]
    # Use temporary moments. Only the adapters need a copy, even for a sharded base.
    scratch = torch.optim.AdamW([dict(group) for group in optimizer.param_groups])
    if optimizer.state:
        scratch.load_state_dict(deepcopy(optimizer.state_dict()))
    device = params[0].device
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        try:
            yield scratch
        finally:
            scratch.zero_grad(set_to_none=True)
            scratch.state.clear()
            with torch.no_grad():
                torch._foreach_copy_(params, saved)
            for rng, cursor in cursors:
                rng.load_state_dict(cursor)


def step_utilization(
    model: nn.Module,
    batches: Sequence[Microbatch],
    layout: Parallelism,
    elapsed_ms: float,
    peak_tflops: float | None,
) -> dict[str, int | float | None]:
    """Global SFT model work at true and padded document lengths over the slowest rank's step."""
    rank = dist.get_rank() if dist.is_initialized() else 0
    device = batches[0].input_ids.device
    useful, physical = [], []
    work = [0, 0, 0, 0]
    if rank % layout.cp == 0:
        # CP peers share documents. EP places their experts on the same mesh.
        zigzag = balances_causal_shards(model) and layout.cp > 1
        for batch in batches:
            if batch.packed is None:
                rows, width = batch.input_ids.shape
                useful.extend([width] * rows)
                physical.extend(
                    [sum(context_shard_widths(width, layout.cp, zigzag))] * rows
                )
            else:
                useful.extend(n for n in batch.packed.real_lengths if n)
                widths = batch.packed.physical_lengths
                if zigzag:
                    widths = aligned_document_lengths(widths, 2 * layout.cp)
                elif sum(widths) < layout.cp:
                    widths = (*widths[:-1], widths[-1] + layout.cp - sum(widths))
                physical.extend(widths)
        for offset, lengths in ((0, useful), (2, physical)):
            if lengths:
                count = estimate_model_flops(model, lengths)
                if count is None:
                    raise ValueError(
                        "SFT model must provide estimate_flops for step MFU"
                    )
                work[offset : offset + 2] = [sum(lengths), count.total]
    peak_bytes = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    if dist.is_initialized():
        counts = torch.tensor(work, device=device, dtype=torch.int64)
        maxima = torch.tensor(
            [elapsed_ms, peak_bytes], device=device, dtype=torch.float64
        )
        dist.all_reduce(counts)
        dist.all_reduce(maxima, op=dist.ReduceOp.MAX)
        work = counts.tolist()
        elapsed_ms, peak_bytes = maxima.tolist()
    tokens, unpadded, padded_tokens, padded = work
    capacity = (
        peak_tflops * elapsed_ms * 1e9 if peak_tflops and elapsed_ms > 0 else None
    )
    return {
        "total_ms": elapsed_ms,
        "peak_allocated_bytes": int(peak_bytes) if device.type == "cuda" else None,
        "physical_tokens": padded_tokens,
        "unpadded_tokens": tokens,
        "model_flops_unpadded": unpadded,
        "model_flops_padded": padded,
        "dense_bf16_peak_tflops": peak_tflops,
        "mfu_unpadded_percent": 100 * unpadded / capacity if capacity else None,
        "mfu_padded_percent": 100 * padded / capacity if capacity else None,
    }


def add_parallelism_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--cp", type=int, default=1, help="ranks splitting each logical microbatch"
    )
    parser.add_argument(
        "--ep", type=int, default=1, help="ranks distributing the model's experts"
    )
    parser.add_argument(
        "--fsdp",
        type=int,
        default=1,
        help="dense weight shards per replica, with expert sharding across FSDP / EP ranks when FSDP exceeds EP",
    )
    parser.add_argument(
        "--fsdp-all-gather",
        choices=("native", "mxfp8"),
        default="native",
        help="transport for sharded FP32/BF16 matrices, including frozen weights (default: native)",
    )
    parser.add_argument(
        "--fsdp-reduce-scatter",
        choices=("fp32", "mxfp8_a2a"),
        help="FP32 reduce-scatter (default) or MXFP8 all-to-all with FP32 accumulation",
    )


def parallelism_from_args(args: argparse.Namespace, world_size: int) -> Parallelism:
    layout = Parallelism(num_gpus=world_size, cp=args.cp, ep=args.ep, fsdp=args.fsdp)
    if layout.fsdp > 1:
        args.fsdp_reduce_scatter = args.fsdp_reduce_scatter or "fp32"
    elif args.fsdp_all_gather != "native" or args.fsdp_reduce_scatter is not None:
        raise ValueError("FSDP communication requires --fsdp > 1")
    return layout


def add_microbatch_tokens_argument(parser: argparse.ArgumentParser) -> None:
    """Use the same physical microbatch budget and historical destination on both CLIs."""
    parser.add_argument(
        "--microbatch-tokens",
        dest="pack_tokens",
        metavar="TOKENS",
        type=int,
        help=(
            "maximum tokens including padding per packed microbatch in a CP group, "
            "before context sharding. Defaults fit a whole aligned document "
            "and the global batch."
        ),
    )
    parser.add_argument(
        "--pack-tokens", dest="pack_tokens", type=int, help=argparse.SUPPRESS
    )


def aligned_document_width(context: int, cp: int) -> int:
    return aligned_document_lengths((context,), 2 * cp if cp > 1 else 1)[0]


def add_checkpoint_arguments(parser: argparse.ArgumentParser) -> None:
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument(
        "--checkpoint-layers",
        action="store_true",
        help="recompute every GPT-OSS decoder layer in backward",
    )
    policy.add_argument(
        "--moe-save-preactivation",
        choices=("bf16", "mxfp8"),
        help="keep attention and routing state and recompute SwiGLU in every peer MoE",
    )


def default_microbatch_tokens(
    context: int,
    batch_tokens: int | None,
    cp: int,
    *,
    preactivation: str | None = None,
) -> int:
    """Fit a whole CP-aligned document, even when it exceeds the packing target."""
    cap = DEFAULT_MICROBATCH_TOKENS
    if preactivation:
        # Measured local token budgets on GPT-OSS-20B with rank-32 expert LoRA.
        cap = min(
            cap,
            cp * (65536 if preactivation == DType.MXFP8 else BF16_MOE_TOKENS_PER_RANK),
        )
    cap = max(aligned_document_width(context, cp), cap)
    return min(batch_tokens, cap) if batch_tokens is not None else cap
