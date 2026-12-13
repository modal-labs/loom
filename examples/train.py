"""Run packed ShareGPT supervised fine-tuning with LoRA."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

# Import Loom before torch to set the CUDA allocator defaults.
from loom import DType, Parallelism

# isort: split

import torch
import torch.distributed as dist

from loom.checkpoint import save_adapter
from loom.cli import (
    DEFAULT_LORA_RANK,
    add_checkpoint_arguments,
    add_microbatch_tokens_argument,
    add_parallelism_arguments,
    aligned_document_width,
    default_microbatch_tokens,
    parallelism_from_args,
)
from loom.hardware import require_training_gpu, resolve_peak
from loom.layers.lora_config import LoRAConfig
from loom.models import GPT_OSS_PRESETS, MODEL_NAMES, Model, build_model
from loom.models.gpt_oss.packed import packed_expert_formats
from loom.models.qwen3 import Qwen3
from loom.parallelism import default_ep_backend
from loom.tracing import add_trace_arguments, capture_trace, validate_trace_arguments
from loom.train import (
    AttentionBackend,
    PreparedTraining,
    TrainingConfig,
    prepare_training,
    step_utilization,
    temporary_update,
    training_device,
)

from .sft_data import sharegpt_batches


def train(args: argparse.Namespace, layout: Parallelism, device: torch.device) -> None:
    torch.manual_seed(args.seed)
    gpt_oss = args.model in GPT_OSS_PRESETS
    model = build_model(
        args.model,
        device=device,
        dtype=torch.bfloat16,
        lora_adapters=[
            LoRAConfig(
                rank=args.lora_rank,
                train_attn=args.train_attn,
                train_mlp=args.train_mlp,
                train_unembed=args.train_unembed,
            )
        ],
        parallelism=layout,
        weights="pretrained",
        expert_weights="mxfp4" if gpt_oss else None,
    )
    if not isinstance(model, Model):
        raise ValueError("This SFT example requires a loom.models.Model")
    if args.context_length > model.max_seq_len:
        raise ValueError(f"{args.model} supports contexts up to {model.max_seq_len}")
    config = TrainingConfig(
        parallelism=layout,
        microbatch_tokens=args.pack_tokens,
        attention=AttentionBackend.FA4,
        experts="fused"
        if gpt_oss and args.expert_compute == DType.BF16 and args.ep_backend == "torch"
        else "auto",
        expert_compute=DType(args.expert_compute),
        expert_grad_rounding=args.expert_grad_rounding,
        activation_checkpointing=args.activation_checkpointing,
        fuse_dense=True,
        ep_backend=args.ep_backend,
        fsdp_all_gather=args.fsdp_all_gather,
        fsdp_reduce_scatter=args.fsdp_reduce_scatter,
        head_backend="combined" if args.train_unembed else "fused",
        head_chunk_size=args.head_chunk_size or model.cp_head_chunk_size,
    )
    with prepare_training(
        model, config, lr=args.lr, broadcast_buffers=False
    ) as training:
        _run_steps(args, layout, device, model, training)


def _run_steps(
    args: argparse.Namespace,
    layout: Parallelism,
    device: torch.device,
    model: Model,
    training: PreparedTraining,
) -> None:
    rank = dist.get_rank() if dist.is_initialized() else 0
    precision_metrics = {}
    if args.model in GPT_OSS_PRESETS:
        storage, compute = packed_expert_formats(
            DType(args.expert_compute), require_training_gpu(device)
        )
        precision_metrics = dict(
            ep_backend=training.ep_backend,
            expert_weights=storage,
            expert_compute=compute,
            requested_expert_compute=args.expert_compute,
            expert_grad_rounding=args.expert_grad_rounding
            if compute != DType.BF16
            else None,
        )
    elif isinstance(model, Qwen3):
        precision_metrics["projection_weights"] = (
            DType.FP8_BLOCK if model.fp8 else DType.BF16
        )
    runner, optimizer = training.model, training.optimizer
    head_chunk_size = training.head_chunk_size
    batches = sharegpt_batches(
        model=args.model,
        vocab_size=model.vocab_size,
        data=args.data,
        context_length=args.context_length,
        batch_tokens=args.batch_tokens,
        pack_tokens=args.pack_tokens,
        parallelism=layout,
        rank=rank,
        seed=args.seed,
        device=device,
    )
    device_name = torch.cuda.get_device_name(device)
    peak = resolve_peak(device_name, "bfloat16")["tflops_per_gpu"]
    peaks: list[float | None] = [peak]
    if dist.is_initialized():
        peaks = [None] * dist.get_world_size()
        dist.all_gather_object(peaks, peak)
    known_peaks = [p for p in peaks if p is not None]
    aggregate_peak = sum(known_peaks) if len(known_peaks) == len(peaks) else None
    assert head_chunk_size is not None
    for step in range(1, args.steps + 1):
        microbatches = next(batches, None)
        if microbatches is None:
            raise ValueError(
                f"ShareGPT exhausted before optimizer update {step} could be filled"
            )
        if step == 1:
            training.warmup(microbatches)
            torch.cuda.synchronize(device)
            if dist.is_initialized():
                dist.barrier()
        torch.cuda.reset_peak_memory_stats(device)
        result = training.step(microbatches)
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
                        lora=asdict(adapter)
                        if (adapter := model.lora_adapters[0])
                        else None,
                        parallelism=layout.report(),
                        fsdp_all_gather=args.fsdp_all_gather,
                        fsdp_reduce_scatter=args.fsdp_reduce_scatter,
                        microbatch_tokens=args.pack_tokens,
                        microbatches_per_rank=len(microbatches),
                        head_chunk_size=head_chunk_size,
                        head_backend=model.lm_head.loom_head_backend,
                        activation_checkpointing=args.activation_checkpointing,
                        **precision_metrics,
                        **metrics,
                    ),
                    allow_nan=False,
                ),
                flush=True,
            )
    if args.output_dir and (layout.ep > 1 or layout.fsdp > 1):
        import torch.distributed.checkpoint as dcp

        from loom.training_state import TrainingState

        dcp.save(
            {"train": TrainingState(model, optimizer, args.steps)},
            checkpoint_id=args.output_dir,
        )
    elif args.output_dir and rank == 0:
        save_adapter(model, args.output_dir)

    if args.trace_dir:
        path = args.trace_dir / f"rank-{rank:04d}.json.gz"
        with temporary_update(runner, optimizer) as scratch:
            capture_trace(
                runner,
                scratch,
                microbatches,
                context_group=training.context_group,
                head_chunk_size=head_chunk_size,
                activities=args.trace_activities or "cpu,cuda",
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


def _training_defaults(args: argparse.Namespace, cp: int) -> None:
    """Fit a whole document without overriding explicit microbatch budgets."""
    if args.pack_tokens is None:
        args.pack_tokens = default_microbatch_tokens(
            args.context_length,
            args.batch_tokens,
            cp,
            activation_checkpointing=args.activation_checkpointing,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_NAMES, default="gpt-oss-20b")
    parser.add_argument(
        "--lora-rank",
        type=int,
        default=DEFAULT_LORA_RANK,
        help="adapter rank (default: %(default)s)",
    )
    for flag, target in (
        ("attn", "attention projections"),
        ("mlp", "MLP projections"),
        ("unembed", "the output head"),
    ):
        parser.add_argument(
            f"--train-{flag}",
            action=argparse.BooleanOptionalAction,
            default=True,
            help=f"apply LoRA to {target}",
        )
    parser.add_argument(
        "--num-gpus",
        type=int,
        help="local GPU workers (default: one, or the local torchrun worker count)",
    )
    add_parallelism_arguments(parser)
    parser.add_argument(
        "--expert-compute",
        choices=("bf16", "mxfp8", "mxfp4", "nvfp4"),
        help="GPT-OSS expert format (default bf16). Blackwell uses native block-scaled GEMMs. Hopper stores the selected format and computes in BF16.",
    )
    add_checkpoint_arguments(parser)
    parser.add_argument(
        "--expert-grad-rounding",
        choices=("nearest", "stochastic"),
        help="round BF16 activation gradients when casting them to MXFP8 in block-scaled experts (default stochastic)",
    )
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument(
        "--head-chunk-size",
        type=int,
        help="tokens per alternating head forward/backward (default 4096)",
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
        help="maximum document length (default up to 32768)",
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
    if args.num_gpus is not None and args.num_gpus < 1:
        parser.error("--num-gpus must be positive")
    world = int(os.environ["WORLD_SIZE"]) if launched else (args.num_gpus or 1)
    if (
        launched
        and args.num_gpus
        and args.num_gpus != int(os.environ["LOCAL_WORLD_SIZE"])
    ):
        parser.error("--num-gpus must match the local torchrun worker count")
    try:
        layout = parallelism_from_args(args, world)
    except ValueError as error:
        parser.error(str(error))
    if min(args.lora_rank, args.steps) < 1:
        parser.error("LoRA rank and steps must be positive")
    if not (args.train_attn or args.train_mlp or args.train_unembed):
        parser.error("Enable at least one LoRA target")
    if args.model not in GPT_OSS_PRESETS and (
        args.ep > 1
        or args.ep_backend
        or args.expert_compute
        or args.expert_grad_rounding
    ):
        parser.error(f"{args.model} has no experts")
    args.expert_compute = args.expert_compute or "bf16"
    args.expert_grad_rounding = args.expert_grad_rounding or "stochastic"
    if args.ep_backend is None:
        args.ep_backend = default_ep_backend(args.ep)
    if args.ep_backend == "peer" and args.ep == 1:
        parser.error("--ep-backend peer requires EP > 1")
    if args.num_gpus and args.num_gpus > torch.cuda.device_count():
        parser.error(
            f"requested {args.num_gpus} GPUs but only {torch.cuda.device_count()} visible"
        )
    if args.head_chunk_size is not None and args.head_chunk_size < 1:
        parser.error("--head-chunk-size must be positive")
    if args.context_length is None:
        args.context_length = min(
            args.batch_tokens,
            args.pack_tokens or args.batch_tokens,
            32768,
        )
        if layout.cp > 1:
            args.context_length -= args.context_length % (2 * layout.cp)
    if args.context_length < 512:
        parser.error("--context-length must be at least 512 tokens")
    document_width = aligned_document_width(args.context_length, layout.cp)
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
                "examples.train",
                *sys.argv[1:],
            ],
        )
    with training_device() as device:
        train(args, layout, device)


if __name__ == "__main__":
    main()
