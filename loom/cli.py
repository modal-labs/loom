"""Shared command-line options and token budgets for training and benchmarks."""

from __future__ import annotations

import argparse

from .kernels.attention.cp_layout import aligned_document_lengths
from .numerics import DType
from .parallelism import Parallelism
from .train import (
    DEFAULT_MICROBATCH_TOKENS,
    DEFAULT_MOE_CUDA_GRAPH_MAX_TOKENS,
    ActivationCheckpointing,
    ActivationOffload,
    TrainingConfig,
)

DEFAULT_LORA_RANK = 32


def add_parallelism_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--cp", type=int, default=1, help="ranks splitting each logical microbatch"
    )
    parser.add_argument(
        "--ep", type=int, default=1, help="ranks distributing the model's experts"
    )
    parser.add_argument(
        "--ep-backend",
        choices=("torch", "peer"),
        help="defaults to peer on Hopper or Blackwell GPUs sharing an NVLink fabric",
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


def _boolean(value: str) -> bool:
    value = value.lower()
    if value not in ("true", "false"):
        raise argparse.ArgumentTypeError("expected true or false")
    return value == "true"


def add_training_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--lr",
        type=float,
        help="learning rate (default 1e-3 for LoRA, 1e-5 for full fine-tuning)",
    )
    parser.add_argument(
        "--training-precision",
        type=DType,
        choices=(DType.BF16, DType.MXFP8),
        default=DType.BF16,
        help="full fine-tuning GEMMs (mxfp8 requires --lora-rank 0 and Blackwell)",
    )
    add_moe_graph_argument(parser)
    optimizer = parser.add_mutually_exclusive_group()
    optimizer.add_argument(
        "--offload-optimizer-state",
        type=_boolean,
        nargs="?",
        const=True,
        default=True,
        metavar="{true,false}",
        help="store AdamW moments in pinned host memory (default: true)",
    )
    optimizer.add_argument(
        "--no-offload-optimizer-state",
        dest="offload_optimizer_state",
        action="store_false",
        help="keep AdamW moments on the GPU",
    )


def _offload_targets(value: str) -> tuple[ActivationOffload, ...]:
    if value == "none":
        return ()
    try:
        return ActivationOffload.normalize(value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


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
            "replay whole layers (layer) or SwiGLU from saved gate/up values "
            "(preact_bf16 or preact_mxfp8, the default)"
        ),
    )
    parser.add_argument(
        "--offload-activations",
        type=_offload_targets,
        metavar="{layer,none}",
        default=TrainingConfig.offload_activations,
        help="move saved layer inputs to pinned host memory (layer, the default) or keep them on the GPU (none)",
    )
