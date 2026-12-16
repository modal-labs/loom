"""Run packed ShareGPT supervised fine-tuning with LoRA or full weights."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

# Import Loom before torch to set the CUDA allocator defaults.
from loom import DType, Parallelism

# isort: split

import torch
import torch.distributed as dist

from loom.cli import (
    DEFAULT_LORA_RANK,
    add_checkpoint_arguments,
    add_microbatch_tokens_argument,
    add_parallelism_arguments,
    add_training_arguments,
    aligned_document_width,
    parallelism_from_args,
)
from loom.engine import Microbatch
from loom.hardware import resolve_peak
from loom.layers.lora_config import LoRAConfig
from loom.models import MODEL_NAMES, PRESETS, Model, build_model
from loom.parallelism import default_ep_backend
from loom.tracing import add_trace_arguments, capture_trace, validate_trace_arguments
from loom.train import (
    Trainer,
    TrainingConfig,
    sft_step,
    step_utilization,
    temporary_update,
    training_device,
    warmup,
)

from .sft_data import sharegpt_batches


def train(args: argparse.Namespace, layout: Parallelism, device: torch.device) -> None:
    torch.manual_seed(args.seed)
    preset = PRESETS[args.model]
    adapter = None
    if args.lora_rank:
        adapter = LoRAConfig(
            rank=args.lora_rank,
            train_attn=args.train_attn,
            train_mlp=args.train_mlp,
            train_unembed=args.train_unembed,
        )
    model = build_model(
        args.model,
        device=device,
        dtype=torch.bfloat16,
        lora_adapters=[adapter] if adapter else None,
        parallelism=layout,
        weights="pretrained",
        expert_weights=preset.lora_expert_weights if adapter else None,
    )
    if not isinstance(model, Model):
        raise ValueError("This SFT example requires a loom.models.Model")
    if args.context_length > model.max_seq_len:
        raise ValueError(f"{args.model} supports contexts up to {model.max_seq_len}")
    config = TrainingConfig(
        parallelism=layout,
        microbatch_tokens=args.pack_tokens,
        training_precision=args.training_precision,
        expert_compute=DType(args.expert_compute),
        expert_grad_rounding=args.expert_grad_rounding,
        activation_checkpointing=args.activation_checkpointing,
        offload_activations=args.offload_activations,
        offload_optimizer_state=args.offload_optimizer_state,
        ep_backend=args.ep_backend,
        moe_cuda_graph_max_tokens=args.moe_cuda_graph_max_tokens,
        fsdp_all_gather=args.fsdp_all_gather,
        fsdp_reduce_scatter=args.fsdp_reduce_scatter,
        head_chunk_size=args.head_chunk_size or model.cp_head_chunk_size,
    )
    with Trainer(model, config, lr=args.lr, broadcast_buffers=False) as trainer:
        _run_steps(args, config, device, model, trainer)


def _run_steps(
    args: argparse.Namespace,
    config: TrainingConfig,
    device: torch.device,
    model: Model,
    trainer: Trainer,
) -> None:
    rank = dist.get_rank() if dist.is_initialized() else 0
    layout = config.parallelism
    precision_metrics = model.precision_metrics(config, pretrained=True)
    if precision_metrics.pop("expert_precision", None) is not None:
        precision_metrics["ep_backend"] = trainer.ep_backend
    if args.lora_rank and PRESETS[args.model].lora_expert_weights is not None:
        precision_metrics["requested_expert_compute"] = config.expert_compute
    adapter = model.lora_adapters[0] if model.lora_adapters else None
    head_chunk_size = trainer.head_chunk_size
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
            warmup(trainer, microbatches)
            # Replay before full AdamW state exists to avoid cloning all its
            # FP32 masters and moments alongside the trace.
            if args.trace_dir and not adapter:
                _trace(args, trainer, microbatches, rank)
            torch.cuda.synchronize(device)
            if dist.is_initialized():
                dist.barrier()
        torch.cuda.reset_peak_memory_stats(device)
        result = sft_step(trainer, microbatches)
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
                        training_precision=config.training_precision
                        if not args.lora_rank
                        else None,
                        lora=asdict(adapter) if adapter else None,
                        parallelism=layout.report(),
                        fsdp_all_gather=args.fsdp_all_gather,
                        fsdp_reduce_scatter=args.fsdp_reduce_scatter,
                        microbatch_tokens=args.pack_tokens,
                        microbatches_per_rank=len(microbatches),
                        head_chunk_size=head_chunk_size,
                        moe_cuda_graph_max_tokens=trainer.moe_cuda_graph_max_tokens,
                        requested_moe_cuda_graph_max_tokens=config.moe_cuda_graph_max_tokens,
                        activation_checkpointing=config.activation_checkpointing,
                        offload_activations=config.offload_activations,
                        offload_optimizer_state=config.offload_optimizer_state,
                        **precision_metrics,
                        **metrics,
                    ),
                    allow_nan=False,
                ),
                flush=True,
            )
    if args.output_dir and (not adapter or layout.ep > 1 or layout.fsdp > 1):
        import torch.distributed.checkpoint as dcp

        from loom.training_state import TrainingState

        dcp.save(
            {"train": TrainingState(model, trainer.optimizer, args.steps)},
            checkpoint_id=args.output_dir,
        )
    elif args.output_dir:
        trainer.save_adapter(slot=0, directory=args.output_dir)

    if args.trace_dir and adapter:
        _trace(args, trainer, microbatches, rank)


def _trace(
    args: argparse.Namespace,
    trainer: Trainer,
    microbatches: Sequence[Microbatch],
    rank: int,
) -> None:
    path = args.trace_dir / f"rank-{rank:04d}.json.gz"
    with temporary_update(trainer.model, trainer.optimizer) as scratch:
        capture_trace(
            trainer.model,
            scratch,
            microbatches,
            context_group=trainer.context_group,
            head_chunk_size=trainer.head_chunk_size,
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_NAMES, default="gpt-oss-20b")
    parser.add_argument(
        "--lora-rank",
        type=int,
        default=DEFAULT_LORA_RANK,
        help="adapter rank, or 0 for full fine-tuning (default: %(default)s)",
    )
    for flag, target in (
        ("attn", "attention projections"),
        ("mlp", "MLP projections"),
        ("unembed", "the output head"),
    ):
        parser.add_argument(
            f"--train-{flag}",
            action=argparse.BooleanOptionalAction,
            default=None,
            help=f"apply LoRA to {target}",
        )
    parser.add_argument(
        "--num-gpus",
        type=int,
        help="local GPU workers (default: one, or the local torchrun worker count)",
    )
    add_parallelism_arguments(parser)
    add_training_arguments(parser)
    parser.add_argument(
        "--expert-compute",
        choices=("bf16", "mxfp8", "mxfp4", "nvfp4"),
        help="Override the LoRA expert format when supported (default bf16). Blackwell uses native block-scaled GEMMs. Hopper stores the selected format and computes in BF16.",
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
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--data",
        type=Path,
        help="local ShareGPT JSON array (defaults to the cached, pinned ShareGPT file)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="write a LoRA snapshot, or a training checkpoint for full fine-tuning, EP or FSDP",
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
    if args.lora_rank < 0 or args.steps < 1:
        parser.error("LoRA rank must be nonnegative and steps must be positive")
    preset = PRESETS[args.model]
    if args.training_precision == DType.MXFP8 and args.lora_rank:
        parser.error("MXFP8 training requires --lora-rank 0")
    if args.lr is None:
        args.lr = 1e-3 if args.lora_rank else 1e-5
    if args.lora_rank:
        args.train_attn = args.train_attn is not False
        args.train_unembed = args.train_unembed is not False
        if args.train_mlp is None:
            args.train_mlp = preset.supports_mlp_lora
        if not (args.train_attn or args.train_mlp or args.train_unembed):
            parser.error("Enable at least one LoRA target")
        if args.train_mlp and not preset.supports_mlp_lora:
            parser.error(f"{args.model} does not support MLP LoRA")
    else:
        if not preset.supports_full_finetuning:
            parser.error(f"{args.model} requires LoRA")
        if any(
            t is not None for t in (args.train_attn, args.train_mlp, args.train_unembed)
        ):
            parser.error("LoRA target flags require a positive --lora-rank")
        if args.expert_compute not in (None, "bf16") or args.expert_grad_rounding:
            parser.error(
                "Use --training-precision for full fine-tuning instead of LoRA expert options"
            )
    if not preset.has_experts and (
        args.ep > 1
        or args.ep_backend
        or args.expert_compute
        or args.expert_grad_rounding
    ):
        parser.error(f"{args.model} has no experts")
    if args.lora_rank and args.expert_compute and preset.lora_expert_weights is None:
        parser.error(f"{args.model} uses the expert formats in the checkpoint")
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
            args.pack_tokens,
            32768,
        )
        if layout.cp > 1:
            args.context_length -= args.context_length % (2 * layout.cp)
    if args.context_length < 512:
        parser.error("--context-length must be at least 512 tokens")
    document_width = aligned_document_width(args.context_length, layout.cp)
    if document_width > args.pack_tokens:
        parser.error(
            f"aligned context needs {document_width} tokens, "
            f"set --microbatch-tokens {document_width} or higher"
        )
    if document_width > args.batch_tokens:
        parser.error(
            f"--batch-tokens must fit the aligned context ({document_width} tokens)"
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
