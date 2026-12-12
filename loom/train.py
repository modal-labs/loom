"""Run a packed ShareGPT supervised fine-tuning update with LoRA."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.tensor import DTensor
from torch.nn.parallel import DistributedDataParallel

from .checkpoint import save_adapter
from .engine import Microbatch, balances_causal_shards, context_shard_widths, train_step
from .flops import estimate_model_flops
from .hardware import resolve_peak
from .kernels.cp_layout import aligned_document_lengths
from .models import GPT_OSS_PRESETS, MODEL_NAMES, build_model
from .numerics import DType
from .parallelism import Parallelism, default_ep_backend
from .tracing import add_trace_arguments, capture_trace, validate_trace_arguments

DEFAULT_LORA_RANK = 32
DEFAULT_MICROBATCH_TOKENS = 1 << 18
BF16_MOE_TOKENS_PER_RANK = 49152


@contextmanager
def training_device(kind: str) -> Iterator[torch.device]:
    """Bind this worker to its device and initialize the torchrun process group."""
    if kind == "auto":
        kind = "cuda" if torch.cuda.is_available() else "cpu"
    device = (
        torch.device(kind, int(os.environ.get("LOCAL_RANK", 0)))
        if kind == "cuda"
        else torch.device("cpu")
    )
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if int(os.environ.get("WORLD_SIZE", 1)) > 1:
        # Peer workspaces register symmetric memory before the first collective.
        # Eager NCCL initialization binds the communicator to this worker's GPU.
        dist.init_process_group(
            "nccl" if kind == "cuda" else "gloo",
            device_id=device if kind == "cuda" else None,
        )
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


def train(args: argparse.Namespace, layout: Parallelism, device: torch.device) -> None:
    from .sft_data import sharegpt_batches

    rank = dist.get_rank() if dist.is_initialized() else 0
    activities = args.trace_activities or (
        "cpu,cuda" if device.type == "cuda" else "cpu"
    )
    if args.trace_dir and "cuda" in activities and device.type != "cuda":
        raise ValueError("CUDA profiling requires a CUDA device")
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported(
        including_emulation=False
    )
    pretrained = args.model == "gpt-oss-20b"
    if pretrained and not bf16:
        raise ValueError(
            "pretrained GPT-OSS-20B needs a CUDA device with native BF16 for MXFP4 experts"
        )
    torch.manual_seed(args.seed)
    model = build_model(
        args.model,
        device=device,
        dtype=torch.bfloat16 if bf16 else torch.float32,
        lora_rank=args.lora_rank,
        lora_scope="tinker",
        parallelism=layout,
        weights="pretrained" if pretrained else "random",
        expert_weights="mxfp4" if pretrained else None,
    )
    if args.context_length > model.max_seq_len:
        raise ValueError(f"{args.model} supports contexts up to {model.max_seq_len}")
    if pretrained:
        from .models.gpt_oss import configure_gpt_oss_training

        configure_gpt_oss_training(
            model,
            attention="eager",
            experts="fused"
            if args.expert_compute == DType.BF16 and args.ep_backend == "torch"
            else "cute",
            expert_compute=DType(args.expert_compute),
            expert_grad_rounding=args.expert_grad_rounding,
            checkpoint_layers=args.checkpoint_layers,
            fuse_dense=True,
        )
    # The same varlen operator handles packed documents on one rank and across CP ranks.
    model.configure_context_parallel()
    context_group = layout.create_context_group()
    ep_backend = layout.configure_experts(
        model, backend=args.ep_backend, tokens_per_rank=args.pack_tokens // layout.cp
    )
    if args.moe_save_preactivation:
        model.configure_moe_recompute(DType(args.moe_save_preactivation))
    if args.numerics is not None:
        from .parameter_policy import configure_parameter_numerics

        configure_parameter_numerics(model, args.numerics, parallelism=layout)
    runner, optimizer = training_optimizer(
        model, device, args.lr, broadcast_buffers=not pretrained, parallelism=layout
    )
    batches = sharegpt_batches(
        data=args.data,
        model_name=args.model,
        context_length=args.context_length,
        batch_tokens=args.batch_tokens,
        pack_tokens=args.pack_tokens,
        parallelism=layout,
        rank=rank,
        seed=args.seed,
        device=device,
    )
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    peak = resolve_peak(device_name, "bfloat16")["tflops_per_gpu"]
    peaks = [peak]
    if dist.is_initialized():
        peaks = [None] * dist.get_world_size()
        dist.all_gather_object(peaks, peak)
    aggregate_peak = sum(peaks) if all(p is not None for p in peaks) else None
    head_chunk_size = args.head_chunk_size
    if head_chunk_size is None:
        head_chunk_size = model.cp_head_chunk_size if pretrained or layout.cp > 1 else 0
    if pretrained:
        model.lm_head.loom_head_backend = "combined"
    for step in range(1, args.steps + 1):
        microbatches = next(batches, None)
        if microbatches is None:
            raise ValueError(
                f"ShareGPT exhausted before optimizer update {step} could be filled"
            )
        if step == 1 and device.type == "cuda":
            with temporary_update(runner, optimizer) as scratch:
                train_step(
                    runner,
                    scratch,
                    microbatches,
                    context_group=context_group,
                    head_chunk_size=head_chunk_size,
                )
            torch.cuda.synchronize(device)
            if dist.is_initialized():
                dist.barrier()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        result = train_step(
            runner,
            optimizer,
            microbatches,
            context_group=context_group,
            head_chunk_size=head_chunk_size,
        )
        metrics = asdict(result) | step_utilization(
            model, microbatches, layout, result.total_ms, aggregate_peak
        )
        if rank == 0:
            print(
                json.dumps(
                    dict(
                        step=step,
                        model=args.model,
                        lora_rank=args.lora_rank,
                        parallelism=layout.report(),
                        microbatch_tokens=args.pack_tokens,
                        microbatches_per_rank=len(microbatches),
                        head_chunk_size=head_chunk_size,
                        head_backend=getattr(
                            model.lm_head, "loom_head_backend", "eager"
                        ),
                        checkpoint_layers=args.checkpoint_layers,
                        ep_backend=ep_backend,
                        moe_save_preactivation=args.moe_save_preactivation,
                        expert_compute=args.expert_compute if pretrained else None,
                        expert_grad_rounding=args.expert_grad_rounding
                        if pretrained and args.expert_compute != DType.BF16
                        else None,
                        **metrics,
                    ),
                    allow_nan=False,
                ),
                flush=True,
            )
    if args.output_dir and (layout.ep > 1 or layout.fsdp > 1):
        import torch.distributed.checkpoint as dcp

        from .training_state import TrainingState

        dcp.save(
            {"train": TrainingState(model, optimizer, args.steps)},
            checkpoint_id=args.output_dir,
        )
    elif args.output_dir and rank == 0:
        base = (
            None
            if pretrained
            else f"loom/{args.model}-{device.type}-seed{args.seed}-{'bf16' if bf16 else 'fp32'}"
        )
        save_adapter(model, args.output_dir, base_model_name_or_path=base)

    if args.trace_dir:
        path = args.trace_dir / f"rank-{rank:04d}.json.gz"
        with temporary_update(runner, optimizer) as scratch:
            capture_trace(
                runner,
                scratch,
                microbatches,
                context_group=context_group,
                head_chunk_size=head_chunk_size,
                activities=activities,
                mode=args.trace_mode,
                labels=args.trace_labels,
                with_stack=args.trace_stacks,
                sequence_lengths=[
                    batch.packed.real_lengths
                    if batch.packed
                    else (batch.input_ids.size(1),) * batch.input_ids.size(0)
                    for batch in microbatches
                ],
                path=path,
            )
        print(f"Saved Perfetto trace to {path}", file=sys.stderr, flush=True)
    if ep_backend:
        model.close_expert_parallel()


def _read_numerics(path: str) -> dict:
    try:
        rules = json.loads(Path(path).read_text())
    except (OSError, ValueError) as error:
        raise argparse.ArgumentTypeError(str(error)) from error
    if not isinstance(rules, dict):
        raise argparse.ArgumentTypeError("expected a JSON object of parameter rules")
    return rules


def add_parallelism_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--numerics",
        type=_read_numerics,
        metavar="FILE",
        help="JSON object mapping parameter names or glob patterns to precision settings",
    )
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


def _document_width(context: int, cp: int) -> int:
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
    cap = max(_document_width(context, cp), cap)
    return min(batch_tokens, cap) if batch_tokens is not None else cap


def _training_defaults(args: argparse.Namespace, cp: int) -> None:
    """Pick one activation policy for all layers. Never split an input document."""
    pretrained = args.model == "gpt-oss-20b"
    peer = (
        args.ep_backend == "peer"
        and args.expert_compute in (DType.MXFP4, DType.NVFP4)
        and not args.checkpoint_layers
    )
    if args.pack_tokens is None:
        args.pack_tokens = default_microbatch_tokens(
            args.context_length,
            args.batch_tokens,
            cp,
            preactivation=(args.moe_save_preactivation or DType.BF16) if peer else None,
        )
    if pretrained and not args.moe_save_preactivation:
        if peer and args.pack_tokens <= BF16_MOE_TOKENS_PER_RANK * cp:
            args.moe_save_preactivation = DType.BF16
        else:
            args.checkpoint_layers = True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_NAMES, default="gpt-oss-20b")
    parser.add_argument(
        "--lora-rank",
        type=int,
        default=DEFAULT_LORA_RANK,
        help="adapter rank (default: %(default)s)",
    )
    parser.add_argument(
        "--num-gpus",
        type=int,
        help="local GPU workers; 0 selects CPU, default is one available GPU or CPU",
    )
    add_parallelism_arguments(parser)
    parser.add_argument(
        "--expert-compute",
        choices=("bf16", "mxfp8", "mxfp4", "nvfp4"),
        default="bf16",
        help="GPT-OSS expert GEMM operand format; native block-scaled compute requires Blackwell",
    )
    add_checkpoint_arguments(parser)
    parser.add_argument(
        "--expert-grad-rounding",
        choices=("nearest", "stochastic"),
        default="stochastic",
        help="round BF16 activation gradients when casting them to MXFP8 in block-scaled experts",
    )
    parser.add_argument(
        "--ep-backend",
        choices=("torch", "peer"),
        help="defaults to peer on local, peer-addressable Blackwell GPUs",
    )
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument(
        "--head-chunk-size",
        type=int,
        help="tokens per alternating head forward/backward (default 4096 for GPT-OSS-20B or CP)",
    )
    parser.add_argument(
        "--batch-tokens",
        type=int,
        default=1 << 20,
        help="maximum tokens per global optimizer update, including CP alignment",
    )
    parser.add_argument(
        "--context-length",
        type=int,
        help="maximum document length (1024 for tiny models, 32768 for GPT-OSS-20B)",
    )
    add_microbatch_tokens_argument(parser)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--data",
        type=Path,
        help="local ShareGPT JSON array (defaults to the cached, pinned ShareGPT file)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="write a LoRA snapshot, or a distributed training checkpoint with EP or FSDP",
    )
    add_trace_arguments(parser, default_dir=Path("traces"))
    args = parser.parse_args()
    validate_trace_arguments(parser, args)
    launched = "LOCAL_RANK" in os.environ
    if args.num_gpus is not None and args.num_gpus < 0:
        parser.error("--num-gpus must be nonnegative")
    kind = "auto" if args.num_gpus is None else "cuda" if args.num_gpus else "cpu"
    world = int(os.environ["WORLD_SIZE"]) if launched else max(1, args.num_gpus or 1)
    if (
        launched
        and args.num_gpus
        and args.num_gpus != int(os.environ["LOCAL_WORLD_SIZE"])
    ):
        parser.error("--num-gpus must match the local torchrun worker count")
    try:
        layout = Parallelism(num_gpus=world, cp=args.cp, ep=args.ep, fsdp=args.fsdp)
    except ValueError as error:
        parser.error(str(error))
    if min(args.lora_rank, args.steps) < 1:
        parser.error("LoRA rank and steps must be positive")
    if args.ep > 1 and args.model not in GPT_OSS_PRESETS:
        parser.error("EP training requires a GPT-OSS architecture")
    if args.ep_backend is None:
        args.ep_backend = (
            default_ep_backend(args.ep) if args.model == "gpt-oss-20b" else "torch"
        )
    if args.moe_save_preactivation and (
        args.ep_backend != "peer"
        or args.expert_compute not in (DType.MXFP4, DType.NVFP4)
    ):
        parser.error(
            "--moe-save-preactivation requires FP4 expert compute with peer EP"
        )
    if args.ep_backend == "peer" and (args.ep == 1 or args.model != "gpt-oss-20b"):
        parser.error("--ep-backend peer requires EP > 1 with GPT-OSS-20B")
    if args.expert_compute != DType.BF16 and args.model != "gpt-oss-20b":
        parser.error(
            "native block-scaled compute requires the pretrained GPT-OSS-20B checkpoint"
        )
    if args.num_gpus and args.num_gpus > torch.cuda.device_count():
        parser.error(
            f"requested {args.num_gpus} GPUs but only {torch.cuda.device_count()} visible"
        )
    pretrained = args.model == "gpt-oss-20b"
    if args.head_chunk_size is not None and args.head_chunk_size < 1:
        parser.error("--head-chunk-size must be positive")
    if args.checkpoint_layers and not pretrained:
        parser.error("--checkpoint-layers requires GPT-OSS-20B")
    if args.context_length is None:
        args.context_length = min(
            args.batch_tokens,
            args.pack_tokens or args.batch_tokens,
            32768 if pretrained else 1024,
        )
        if layout.cp > 1:
            args.context_length -= args.context_length % (2 * layout.cp)
    if args.context_length < 512:
        parser.error("--context-length must be at least 512 tokens")
    document_width = _document_width(args.context_length, layout.cp)
    _training_defaults(args, layout.cp)
    if not document_width <= args.pack_tokens <= args.batch_tokens:
        parser.error(
            "require 512 <= --context-length <= --microbatch-tokens <= --batch-tokens "
            f"with room for CP alignment ({document_width} tokens for the longest document)"
        )
    if world > 1 and not launched:
        os.execv(
            sys.executable,
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc-per-node={world}",
                "--module",
                "loom.train",
                *sys.argv[1:],
            ],
        )
    with training_device(kind) as device:
        train(args, layout, device)


if __name__ == "__main__":
    main()
