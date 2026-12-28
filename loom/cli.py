"""Shared command-line options and token budgets for training and benchmarks."""

from __future__ import annotations

import argparse

from .kernels.attention.cp.layout import aligned_document_lengths
from .numerics import DType
from .optimizer._config import (
    AdamWConfig,
    MuonAdamWConfig,
    OptimizerConfig,
    validate_offload_fraction,
)
from .parallelism import Parallelism
from .train import (
    DEFAULT_HEAD_CHUNK_SIZE,
    DEFAULT_MICROBATCH_TOKENS,
    DEFAULT_MOE_CUDA_GRAPH_MAX_TOKENS,
    ActivationCheckpointing,
    TrainingConfig,
)

DEFAULT_LORA_RANK = 32


def add_parallelism_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--cp", type=int, default=1, help="ranks splitting each logical microbatch"
    )
    parser.add_argument(
        "--ep",
        type=int,
        default=1,
        help="expert ranks with mutual GPU peer access on one host or NVLink fabric",
    )
    parser.add_argument(
        "--fsdp",
        type=int,
        default=1,
        help="dense weight shards per replica, with expert sharding across FSDP / EP ranks when FSDP exceeds EP",
    )
    parser.add_argument(
        "--fsdp-reduce-scatter",
        choices=("fp32", "bf16_a2a"),
        help="FSDP and ZeRO-1 gradient transport, with FP32 accumulation (default: fp32)",
    )


def parallelism_from_args(args: argparse.Namespace, world_size: int) -> Parallelism:
    from .hardware import require_peer_access

    layout = Parallelism(num_gpus=world_size, cp=args.cp, ep=args.ep, fsdp=args.fsdp)
    require_peer_access(layout.ep)
    if layout.fsdp > 1 or (world_size > 1 and args.lora_rank == 0):
        args.fsdp_reduce_scatter = args.fsdp_reduce_scatter or "fp32"
    elif args.fsdp_reduce_scatter is not None:
        raise ValueError(
            "--fsdp-reduce-scatter requires --fsdp > 1 or distributed full fine-tuning"
        )
    return layout


def add_microbatch_tokens_argument(
    parser: argparse.ArgumentParser, *, default: int | None = DEFAULT_MICROBATCH_TOKENS
) -> None:
    """Use the same physical microbatch budget and historical destination on both CLIs."""
    parser.add_argument(
        "--microbatch-tokens",
        dest="pack_tokens",
        metavar="TOKENS",
        type=int,
        default=default,
        help=(
            "maximum tokens per packed microbatch across the CP group, including "
            f"padding (default: {DEFAULT_MICROBATCH_TOKENS})"
        ),
    )
    parser.add_argument(
        "--pack-tokens", dest="pack_tokens", type=int, help=argparse.SUPPRESS
    )


def aligned_document_width(context: int, cp: int) -> int:
    return aligned_document_lengths((context,), 2 * cp if cp > 1 else 1)[0]


def _nonnegative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return number


def _offload_fraction(value: str) -> float:
    try:
        return validate_offload_fraction(float(value))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "must be a fraction between 0 and 1"
        ) from error


def add_training_arguments(
    parser: argparse.ArgumentParser, *, default_lora_lr: float = 1e-3
) -> None:
    parser.add_argument(
        "--lr",
        type=float,
        help=f"learning rate (default {default_lora_lr:g} for LoRA, 1e-5 for full fine-tuning)",
    )
    parser.add_argument(
        "--head-chunk-size",
        type=_nonnegative_int,
        help=(
            f"target rows per head chunk per GPU (default {DEFAULT_HEAD_CHUNK_SIZE} "
            "for Loom models, 0 for full logits)"
        ),
    )
    parser.add_argument(
        "--training-precision",
        type=DType,
        choices=(DType.BF16, DType.MXFP8),
        default=DType.BF16,
        help="full fine-tuning GEMMs (mxfp8 requires --lora-rank 0 and Blackwell)",
    )
    parser.add_argument(
        "--optimizer",
        choices=("adamw", "muon"),
        default="adamw",
        help="muon combines RMS-matched Muon and AdamW for full fine-tuning",
    )
    parser.add_argument(
        "--optimizer-moment-dtype",
        type=DType,
        choices=(DType.FP32, DType.BF16),
        default=DType.FP32,
        help="AdamW moment storage (bf16 uses stochastic rounding and requires --lora-rank 0)",
    )
    parser.add_argument(
        "--offload-optimizer-state",
        metavar="FRACTION",
        type=_offload_fraction,
        nargs="?",
        const=1.0,
        default=TrainingConfig.offload_optimizer_state,
        help=(
            "fraction of AdamW moments and full fine-tuning FP32 masters to keep "
            "in pinned host memory between updates (0 to 1, default 0, omit the "
            "fraction for 1)"
        ),
    )
    add_moe_graph_argument(parser)


def add_moe_graph_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--moe-cuda-graph-max-tokens",
        metavar="TOKENS",
        type=_nonnegative_int,
        default=DEFAULT_MOE_CUDA_GRAPH_MAX_TOKENS,
        help=(
            "maximum tokens per GPU for MoE CUDA graphs (default %(default)s, "
            "0 disables). Larger microbatches and unsupported models run eagerly."
        ),
    )


def optimizer_from_args(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> OptimizerConfig:
    if args.optimizer == "muon":
        if args.optimizer_moment_dtype != DType.FP32:
            parser.error("--optimizer muon only supports FP32 moments")
        optimizer = MuonAdamWConfig()
        option = "--optimizer muon"
    else:
        optimizer = AdamWConfig(moment_dtype=args.optimizer_moment_dtype)
        option = f"--optimizer-moment-dtype {args.optimizer_moment_dtype}"
    if args.lora_rank and not optimizer.supports_lora():
        parser.error(f"{option} requires --lora-rank 0")
    return optimizer


def add_checkpoint_arguments(
    parser: argparse.ArgumentParser,
    *,
    default: ActivationCheckpointing | None = ActivationCheckpointing.PREACT_MXFP8,
) -> None:
    parser.add_argument(
        "--activation-checkpointing",
        type=ActivationCheckpointing,
        choices=list(ActivationCheckpointing),
        default=default,
        help=(
            "replay layers from GPU inputs (layer) or pinned CPU inputs "
            "(layer_offload), or replay SwiGLU from BF16 or MXFP8 gate/up "
            "preactivations (default: preact_mxfp8)"
        ),
    )
