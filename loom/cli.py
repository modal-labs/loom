"""Shared command-line options and token budgets for training and benchmarks."""

from __future__ import annotations

import argparse

from .kernels.attention.cp_layout import aligned_document_lengths
from .parallelism import Parallelism
from .train import ActivationCheckpointing

DEFAULT_LORA_RANK = 32
DEFAULT_MICROBATCH_TOKENS = 1 << 18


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
        help="defaults to peer on local Hopper or Blackwell GPUs with mutual P2P access",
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
            "recompute each decoder layer or recompute SwiGLU from saved BF16 "
            "or MXFP8 gate/up preactivations (default: preact_mxfp8 for GPT-OSS and Qwen3)"
        ),
    )


def default_microbatch_tokens(
    context: int,
    batch_tokens: int | None,
    cp: int,
    *,
    activation_checkpointing: ActivationCheckpointing | None = None,
) -> int:
    """Fit a whole CP-aligned document, even when it exceeds the packing target."""
    cap = DEFAULT_MICROBATCH_TOKENS
    # Measured local token budgets on GPT-OSS-20B with rank-32 expert LoRA.
    if activation_checkpointing == ActivationCheckpointing.PREACT_MXFP8:
        cap = min(cap, cp * 65536)
    elif activation_checkpointing == ActivationCheckpointing.PREACT_BF16:
        cap = min(cap, cp * 49152)
    cap = max(aligned_document_width(context, cp), cap)
    return min(batch_tokens, cap) if batch_tokens is not None else cap
