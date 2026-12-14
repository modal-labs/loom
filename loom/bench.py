"""Benchmark eager AdamW updates over a fixed set of microbatches."""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import asdict, replace
from itertools import groupby
from pathlib import Path
from statistics import mean
from typing import Any

import torch
import torch.distributed as dist

from .cli import (
    DEFAULT_LORA_RANK,
    add_checkpoint_arguments,
    add_microbatch_tokens_argument,
    add_parallelism_arguments,
    aligned_document_width,
    parallelism_from_args,
)
from .engine import (
    Microbatch,
    context_token_counts,
    prepare_microbatch,
)
from .hardware import resolve_peak, training_gpu_family
from .kernels.attention import AttentionBackend
from .kernels.attention.cp_layout import aligned_document_lengths
from .models import MODEL_NAMES, PRESETS, Model, build_model
from .models.inkling2.checkpoint import Inkling2Preset
from .models.kimi_k3.checkpoint import KimiPreset
from .models.qwen3.checkpoint import Qwen3Preset
from .models.qwen3_5.checkpoint import HybridPreset
from .numerics import DType
from .parallelism import ContextLayout, default_ep_backend, expert_shards
from .token_file import (
    RaggedRows,
    file_microbatches,
    load_token_file,
    pack_file_rows,
    plan_file_batches,
    plan_ragged_batches,
    selected_ragged_rows,
)
from .tracing import add_trace_arguments, validate_trace_arguments
from .train import (
    DEFAULT_MICROBATCH_TOKENS,
    ActivationCheckpointing,
    TrainingConfig,
    batch_flop_count,
    prepare_training,
    training_device,
)

DEFAULT_MICROBATCHES = 4


def _supports_packing(args: argparse.Namespace) -> bool:
    preset = PRESETS.get(args.model)
    return args.cp > 1 or (
        preset is not None and args.attention == preset.packed_attention
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        help=f"{', '.join(MODEL_NAMES)}, or package.module:factory",
    )
    parser.add_argument(
        "--weights",
        choices=["random", "pretrained"],
        default="random",
        help="load released weights, or initialize locally",
    )
    parser.add_argument(
        "--expert-compute",
        choices=("bf16", "mxfp8", "mxfp4", "nvfp4"),
        help="GPT-OSS expert format (default bf16). Blackwell uses native block-scaled GEMMs. Hopper stores the selected format and computes in BF16.",
    )
    parser.add_argument(
        "--expert-grad-rounding",
        choices=("nearest", "stochastic"),
        help="round BF16 activation gradients when casting them to MXFP8 in block-scaled experts",
    )
    parser.add_argument(
        "--expert-weights",
        choices=["mxfp4", "bf16"],
        help="format to load from the released GPT-OSS expert projections",
    )
    add_parallelism_arguments(parser)
    parser.add_argument(
        "--dtype", choices=["auto", "fp32", "fp16", "bf16"], default="auto"
    )
    parser.add_argument(
        "--peak-tflops",
        type=float,
        help="override dense BF16 Tensor Core peak TFLOP/s per GPU for the MFU reference",
    )
    add_trace_arguments(parser)
    step_size = parser.add_mutually_exclusive_group()
    step_size.add_argument(
        "--microbatches",
        type=int,
        help="per rank per optimizer step (default 4 without a generated fixture)",
    )
    step_size.add_argument(
        "--global-batch-tokens",
        type=int,
        help="maximum real input tokens across ranks from --token-file, in whole rows",
    )
    parser.add_argument(
        "--microbatch-size",
        type=int,
        default=1,
        help="independent sequences per microbatch (maximum in token-budget mode)",
    )
    # Only packed ragged inputs use a token cap. Resolve it after loading the file.
    add_microbatch_tokens_argument(parser, default=None)
    parser.add_argument(
        "--seq-len",
        help="one length (maximum in token-budget mode) or one per synthetic microbatch; default 128 or inferred from file",
    )
    parser.add_argument(
        "--token-file",
        type=Path,
        help="replay independent sequences from an int32 .npy matrix or a ragged .npz of tokens and offsets",
    )
    parser.add_argument(
        "--attention",
        type=AttentionBackend,
        choices=list(AttentionBackend),
        help="attention backend (defaults to the preset’s packed attention backend)",
    )
    parser.add_argument(
        "--experts",
        choices=["eager", "grouped", "cute", "fused", "fused-tiles"],
        help="GPT-OSS expert matrix multiplication backend",
    )
    add_checkpoint_arguments(parser, default=None)
    parser.add_argument(
        "--pad-to-longest",
        action="store_true",
        help="right-pad each microbatch to the longest",
    )
    parser.add_argument(
        "--warmup", type=int, default=3, help="unmeasured optimizer steps"
    )
    parser.add_argument(
        "--steps", type=int, default=10, help="measured optimizer steps"
    )
    parser.add_argument(
        "--num-adapters",
        type=int,
        default=1,
        help="Assign documents to equal-rank adapters round-robin",
    )
    parser.add_argument(
        "--lora-adapters",
        type=json.loads,
        metavar="JSON",
        help="List of per-slot LoRA configs with rank and train_attn/train_mlp/train_unembed switches",
    )
    parser.add_argument(
        "--lora-rank",
        type=int,
        help=f"rank for all adapter targets, 0 for full training (default {DEFAULT_LORA_RANK} on presets, 0 on custom factories)",
    )
    parser.add_argument(
        "--head-chunk-size",
        type=int,
        help="target rows per head chunk (default 4096 for CP or Inkling 2, otherwise full logits)",
    )
    parser.add_argument(
        "--head-backend",
        choices=["eager", "fused", "quack", "combined"],
        help="chunked vocabulary loss (combined for BF16 LoRA with FP32 logits, quack for trainable heads, fused for frozen weights)",
    )
    parser.add_argument(
        "--fuse-dense",
        action="store_true",
        help="enable fused dense operations on supported LoRA presets",
    )
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--routing",
        action="store_true",
        help="count expert rows per layer and rank in a separate pass",
    )
    parser.add_argument(
        "--output", type=Path, help="also write the rank-zero JSON report here"
    )
    args = parser.parse_args()
    try:
        world_size = int(os.environ.get("WORLD_SIZE", 1))
        args.parallelism = parallelism_from_args(args, world_size)
    except ValueError as error:
        parser.error(str(error))
    preset = PRESETS.get(args.model)
    configurable_experts = preset is not None and preset.lora_expert_weights is not None
    if args.attention in (AttentionBackend.RELATIVE, AttentionBackend.SPARSE_MLA):
        if preset is None or preset.packed_attention != args.attention:
            parser.error(f"{args.model} does not support {args.attention} attention")
    uses_mla = isinstance(preset, KimiPreset) or (
        preset is not None and preset.packed_attention == AttentionBackend.SPARSE_MLA
    )
    if preset is not None and (
        uses_mla or isinstance(preset, (Inkling2Preset, HybridPreset))
    ):
        if args.weights != "pretrained" or args.lora_rank == 0:
            parser.error(f"{args.model} requires --weights pretrained and LoRA")
        if args.dtype not in ("auto", "bf16"):
            parser.error(f"{args.model} requires BF16 activations")
        if isinstance(preset, Inkling2Preset) and args.parallelism.efsdp > 1:
            parser.error("Inkling 2 requires FSDP no greater than EP")
        if (uses_mla or isinstance(preset, Inkling2Preset)) and (
            args.expert_weights or args.expert_compute or args.experts
        ):
            parser.error(f"{args.model} uses its checkpoint's expert formats")
        if args.attention not in (None, AttentionBackend.AUTO, preset.packed_attention):
            parser.error(f"{args.model} requires {preset.packed_attention} attention")
        args.attention = preset.packed_attention
    elif isinstance(preset, Qwen3Preset):
        if preset.fp8:
            if args.weights != "pretrained" or args.lora_rank == 0:
                parser.error("FP8 Qwen3 requires --weights pretrained and LoRA")
            if args.dtype not in {"auto", "bf16"}:
                parser.error("FP8 Qwen3 requires BF16 activations (--dtype bf16)")
        if args.attention == AttentionBackend.FLEX:
            parser.error("Dense Qwen3 supports eager and FA4 attention")
    if (
        preset is not None
        and not preset.has_experts
        and (
            args.ep > 1
            or args.ep_backend
            or args.experts
            or args.routing
            or args.expert_compute
            or args.expert_grad_rounding
        )
    ):
        parser.error(f"{args.model} has no routed experts")
    if args.model in PRESETS and args.activation_checkpointing is None:
        args.activation_checkpointing = ActivationCheckpointing.PREACT_MXFP8
    args.expert_compute = args.expert_compute or "bf16"
    args.expert_grad_rounding = args.expert_grad_rounding or "stochastic"
    if args.ep_backend is None:
        args.ep_backend = (
            default_ep_backend(args.ep)
            if preset is not None
            and preset.has_experts
            and args.experts in (None, "cute")
            and args.dtype in {"bf16", "auto"}
            else "torch"
        )
    if args.ep_backend != "torch":
        if args.ep == 1:
            parser.error("peer communication requires --ep > 1")
        if preset is not None and args.experts not in (None, "cute"):
            parser.error("omit --experts to select the peer kernels")
    validate_trace_arguments(parser, args)
    if args.peak_tflops is not None and not (0 < args.peak_tflops < math.inf):
        parser.error("--peak-tflops must be positive and finite")
    if preset is not None and (args.cp > 1 or args.dtype in ("auto", "bf16")):
        args.attention = args.attention or preset.packed_attention
    if args.pack_tokens is not None and (
        args.pack_tokens < 2
        or not _supports_packing(args)
        or not args.token_file
        or args.microbatch_size != 1
        or args.microbatches is not None
    ):
        parser.error(
            "--microbatch-tokens requires a cap >= 2, packed attention, a ragged --token-file; omit --microbatches and use --microbatch-size 1"
        )
    if args.expert_compute != "bf16":
        if (
            not configurable_experts
            or args.weights != "pretrained"
            or args.expert_weights not in (None, "mxfp4")
            or args.experts not in (None, "cute")
            or args.lora_rank == 0
        ):
            parser.error(
                "block-scaled experts require pretrained GPT-OSS LoRA with packed MXFP4 weights and the default expert backend"
            )
        args.expert_weights = "mxfp4"
    if (
        configurable_experts
        and args.experts is None
        and (args.ep_backend != "torch" or args.expert_compute != "bf16")
    ):
        device = int(os.environ.get("LOCAL_RANK", 0))
        args.experts = "auto" if training_gpu_family(device) == "hopper" else "cute"
    if args.expert_weights is not None and (
        not configurable_experts or args.weights != "pretrained"
    ):
        parser.error(
            "--expert-weights selects the resident format of pretrained GPT-OSS"
        )
    if (
        configurable_experts
        and args.weights == "pretrained"
        and args.expert_weights is None
    ):
        args.expert_weights = (
            "bf16" if args.lora_rank == 0 or args.experts == "cute" else "mxfp4"
        )
    if args.experts not in (None, "eager") and not configurable_experts:
        parser.error("nondefault expert backends require a GPT-OSS preset")
    if args.experts is None:
        if args.expert_weights == "mxfp4":
            args.experts = "fused"
        elif preset is not None and preset.has_experts and not configurable_experts:
            args.experts = "auto"
        elif configurable_experts and args.dtype in ("auto", "bf16"):
            args.experts = "cute" if args.lora_rank == 0 else "grouped"
        else:
            args.experts = "eager"
    args.attention = args.attention or (
        AttentionBackend.AUTO if args.cp > 1 else AttentionBackend.EAGER
    )
    if args.attention == "auto" and args.cp == 1:
        parser.error("--attention auto requires --cp > 1")
    if args.cp > 1:
        backend = preset.packed_attention if preset else AttentionBackend.FA4
        if args.attention not in (AttentionBackend.AUTO, backend):
            parser.error(f"context-parallel attention requires {backend}")
        if preset is not None:
            args.attention = backend
    if (
        (args.attention != "eager" and args.cp == 1)
        or args.activation_checkpointing is not None
    ) and args.model not in PRESETS:
        parser.error("nondefault attention and decoder checkpointing require a preset")
    if args.token_file is None:
        if args.global_batch_tokens is not None:
            parser.error(
                "--global-batch-tokens requires --token-file. Set --microbatches and --seq-len for synthetic data."
            )
        if args.microbatches is None:
            args.microbatches = DEFAULT_MICROBATCHES
    sizes = (
        args.steps,
        args.microbatches,
        args.global_batch_tokens,
        args.microbatch_size,
    )
    if any(size is not None and size < 1 for size in sizes):
        parser.error("step count, batch size and microbatch size must be positive")
    if args.lora_adapters is not None:
        from .layers.lora_config import LoRAConfig

        if args.lora_rank is not None or args.num_adapters != 1:
            parser.error("--lora-adapters supplies rank, targets and adapter count")
        if not isinstance(args.lora_adapters, list) or not args.lora_adapters:
            parser.error("--lora-adapters requires a nonempty list of JSON objects")
        try:
            defaults = {"train_mlp": preset.supports_mlp_lora} if preset else {}
            slots = [LoRAConfig(**{**defaults, **spec}) for spec in args.lora_adapters]
        except (TypeError, ValueError) as error:
            parser.error(f"--lora-adapters: {error}")
        args.lora_adapters = [asdict(slot) for slot in slots]
        args.num_adapters = len(slots)
        args.lora_rank = max(slot.rank for slot in slots)
    if args.lora_rank is None:
        args.lora_rank = DEFAULT_LORA_RANK if args.model in MODEL_NAMES else 0
    if args.num_adapters < 1 or (args.num_adapters > 1 and not args.lora_rank):
        parser.error("--num-adapters must be positive and mixed slots require LoRA")
    if args.fuse_dense and (
        preset is None or not preset.supports_fused_dense or args.lora_rank < 1
    ):
        parser.error("--fuse-dense requires a supported LoRA preset")
    chunked_head = uses_mla or isinstance(preset, (Inkling2Preset, HybridPreset))
    if args.head_chunk_size is None:
        args.head_chunk_size = (
            Model.cp_head_chunk_size
            if (args.cp > 1 and args.model in MODEL_NAMES) or chunked_head
            else 0
        )
    adapts_head = (
        any(slot["train_unembed"] for slot in args.lora_adapters)
        if args.lora_adapters is not None
        else args.model in MODEL_NAMES and args.lora_rank > 0
    )
    if args.head_backend is None:
        if chunked_head and args.head_chunk_size:
            args.head_backend = "combined" if adapts_head else "fused"
        else:
            args.head_backend = "eager"
    if args.head_backend in {"quack", "combined"} and (
        args.head_chunk_size <= 0 or args.model not in MODEL_NAMES
    ):
        parser.error(
            f"--head-backend {args.head_backend} requires a preset and positive --head-chunk-size"
        )
    if args.head_backend == "combined" and not adapts_head:
        parser.error("--head-backend combined requires LoRA on the output head")
    if args.head_backend == "fused" and adapts_head:
        parser.error(
            "--head-backend fused requires a frozen head. Set train_unembed to false for every adapter in --lora-adapters"
        )
    if args.head_backend == "fused" and (
        args.model not in PRESETS or not args.lora_rank or args.head_chunk_size <= 0
    ):
        parser.error(
            "--head-backend fused requires a LoRA preset and positive --head-chunk-size"
        )
    if args.experts in {"fused", "fused-tiles"} and args.expert_weights != "mxfp4":
        parser.error(f"--experts {args.experts} requires --expert-weights mxfp4")
    if (
        args.expert_compute == "bf16"
        and args.expert_weights == "mxfp4"
        and (
            args.experts == "grouped"
            or (args.experts == "cute" and args.ep_backend == "torch")
        )
    ):
        parser.error(
            f"--experts {args.experts} requires resident BF16 expert weights; select --expert-weights bf16"
        )
    if args.expert_weights == "mxfp4" and not args.lora_rank:
        parser.error(
            "packed MXFP4 experts require LoRA; use --expert-weights bf16 for full training"
        )
    if args.experts == "grouped" and args.lora_rank == 0:
        parser.error("--experts grouped requires LoRA with frozen expert weights")
    if min(args.warmup, args.head_chunk_size, args.lora_rank) < 0 or not (
        0 < args.lr < math.inf
    ):
        parser.error(
            "warmup, chunk size and LoRA rank must be nonnegative and lr finite and positive"
        )
    lengths = [] if args.token_file else [128]
    if args.seq_len is not None:
        try:
            lengths = [int(s) for s in args.seq_len.split(",")]
        except ValueError:
            parser.error("--seq-len expects comma-separated integers")
    if lengths and min(lengths) < 2:
        parser.error("sequence lengths must be at least 2")
    if args.token_file:
        if len(lengths) > 1:
            parser.error("--token-file expects a single --seq-len")
    elif len(lengths) == 1:
        lengths *= args.microbatches
    elif len(lengths) != args.microbatches:
        parser.error("provide one sequence length, or one per microbatch")
    args.seq_len = lengths
    if args.model not in MODEL_NAMES and ":" not in args.model:
        parser.error(
            f"unknown model {args.model!r}. Select a preset or package.module:factory"
        )
    return args


def materialize_batches(
    layout: Sequence[Sequence[int]],
    vocab_size: int,
    seed: int,
    device: torch.device | str,
    pad_to_longest: bool,
    pad_token_id: int = 0,
) -> list[Microbatch]:
    # Generate the original tokens first so the padded and unpadded runs replay
    # identical examples. CPU RNG also makes them reproducible across devices.
    rng = torch.Generator().manual_seed(seed)
    batches = []
    longest = max(map(max, layout)) if pad_to_longest else None
    for lengths in layout:
        width = longest or max(lengths)
        mask = torch.arange(width) < torch.tensor(lengths)[:, None]
        tokens = torch.randint(vocab_size, (sum(lengths),), generator=rng, device="cpu")
        if tokens.numel() == mask.numel():
            ids = tokens.view_as(mask)
        else:
            ids = torch.full(mask.shape, pad_token_id, dtype=torch.long)
            ids[mask] = tokens
        batches.append(Microbatch(ids.to(device), mask.to(device)))
    return batches


def summarize(
    rank_reports: Sequence[dict[str, Any]], input_tokens: int, world_size: int
) -> tuple[list[dict[str, float]], dict[str, float]]:
    # Each phase uses the slowest rank for that phase on each measured step.
    # For combined F+B take the max of each rank's sum.
    steps = []
    for ranks in zip(*(r["steps"] for r in rank_reports), strict=True):
        row = {
            k: max(s[k] for s in ranks)
            for k in ("forward_ms", "backward_ms", "optimizer_ms", "total_ms")
        }
        row["forward_backward_ms"] = max(
            s["forward_ms"] + s["backward_ms"] for s in ranks
        )
        row.update(
            loss=ranks[0]["loss"],
            target_tokens=ranks[0]["target_tokens"],
            grad_norm=ranks[0]["grad_norm"],
        )
        steps.append(row)
    averages = {k: mean(s[k] for s in steps) for k in steps[0] if k.endswith("_ms")}
    seconds = averages["total_ms"] / 1000
    averages.update(
        input_tokens_per_sec_per_gpu=input_tokens / world_size / seconds,
        target_tokens_per_sec_per_gpu=mean(s["target_tokens"] for s in steps)
        / world_size
        / seconds,
        forward_backward_input_tokens_per_sec_per_gpu=input_tokens
        / world_size
        / (averages["forward_backward_ms"] / 1000),
    )
    return steps, averages


def summarize_mfu(
    rank_reports: Sequence[dict[str, Any]], averages: dict[str, float]
) -> dict[str, Any]:
    """Divide global useful model work by elapsed time and aggregate dense peak."""
    counts = [r["useful_flops_per_step"] for r in rank_reports]
    peaks = [r["compute_peak"]["tflops_per_gpu"] for r in rank_reports]
    peak = sum(peaks) if all(p is not None for p in peaks) else None
    result = {
        "formula": "useful_matmul_v1",
        "numerator": "Useful model matmul FLOPs, counting two per multiply-add at every operand precision.",
        "denominator": "dense_bf16_tensor_core_peak",
        "dense_bf16_peak_tflops_by_rank": peaks,
        "aggregate_peak_tflops": peak,
        "forward_backward_percent": None,
        "step_percent": None,
    }
    work = {key: sum(count[key] for count in counts) for key in counts[0]}
    work["total"] = sum(work.values())
    result["global_flops_per_step"] = work
    for phase, elapsed_ms in (
        ("forward_backward", averages["forward_backward_ms"]),
        ("step", averages["total_ms"]),
    ):
        tflops = work["total"] / (elapsed_ms * 1e9)
        result[f"{phase}_tflops_per_rank"] = tflops / len(rank_reports)
        if peak is not None:
            result[f"{phase}_percent"] = 100 * tflops / peak
    if peak is None:
        result["unavailable_reason"] = (
            "See each rank's compute_peak for the device and precision."
        )
    return result


def benchmark(
    args: argparse.Namespace, device: torch.device, rank: int, world_size: int
) -> None:
    with ExitStack() as stack:
        _benchmark(args, device, rank, world_size, stack)


def _unpacked_capacity(layout: Sequence[Sequence[int]], alignment: int) -> int:
    """Each row needs its own CP padding before rows share a peer workspace."""
    return max(sum(aligned_document_lengths(rows, alignment)) for rows in layout)


def _benchmark(
    args: argparse.Namespace,
    device: torch.device,
    rank: int,
    world_size: int,
    stack: ExitStack,
) -> None:
    args.parallelism.validate_runtime(world_size)
    cp = args.parallelism.cp
    dp = args.parallelism.dp
    dp_rank, cp_rank = divmod(rank, cp)
    rows = None
    widths = None
    packed_widths = None
    context = args.seq_len[0] if args.seq_len else None
    data = {"kind": "synthetic"}
    if args.token_file is not None:
        rows, data = load_token_file(args.token_file, context)
        tokenizer = data.get("tokenizer")
        if tokenizer and args.model in PRESETS:
            # Each family shares its vocabulary across model sizes.
            source = next(
                (
                    preset
                    for preset in PRESETS.values()
                    if preset.checkpoint == tokenizer
                ),
                None,
            )
            if source is not None and type(source) is not type(PRESETS[args.model]):
                raise ValueError(
                    f"Token file uses {tokenizer}, incompatible with {args.model}"
                )
        microbatches = args.microbatches or DEFAULT_MICROBATCHES
        if isinstance(rows, RaggedRows):
            if args.pack_tokens or "real_input_tokens" in data:
                microbatches = args.microbatches  # None selects the whole fixture.
            observed_max = int((rows.offsets[1:] - rows.offsets[:-1]).max())
            context = context or data.get("max_seq_len", observed_max)
            if not isinstance(context, int) or context < observed_max:
                raise ValueError("context cap must cover every sequence in the file")
            if (
                args.pack_tokens is None
                and (microbatches is None or args.global_batch_tokens is not None)
                and args.microbatch_size == 1
                and not args.pad_to_longest
                and _supports_packing(args)
            ):
                args.pack_tokens = DEFAULT_MICROBATCH_TOKENS
            if args.pack_tokens is not None and args.global_batch_tokens is None:
                width = aligned_document_width(observed_max, cp)
                if width > args.pack_tokens:
                    raise ValueError(
                        f"longest aligned document needs {width} tokens, "
                        f"set --microbatch-tokens {width} or higher"
                    )
        else:
            if args.pack_tokens:
                raise ValueError("--microbatch-tokens requires a ragged .npz file")
            layout, row_range = plan_file_batches(
                rows.shape,
                args.global_batch_tokens,
                microbatches,
                args.microbatch_size,
                dp,
                dp_rank,
            )
    else:
        layout = [(length,) * args.microbatch_size for length in args.seq_len]
    activities = args.trace_activities or "cpu,cuda"
    base_format = DType.BF16 if args.dtype == "auto" else DType(args.dtype)
    dtype = base_format.as_torch()
    if (
        args.attention == "fa4"
        and cp > 1
        and dtype not in (torch.bfloat16, torch.float16)
    ):
        raise ValueError("--attention fa4 with CP requires BF16 or FP16 model math")
    if args.attention == "fa4" and cp == 1 and dtype != torch.bfloat16:
        raise ValueError("--attention fa4 requires BF16 model math")
    if dtype != torch.bfloat16:
        if args.fuse_dense:
            raise ValueError("--fuse-dense requires BF16")
        if args.head_backend in {"fused", "quack", "combined"}:
            raise ValueError(f"--head-backend {args.head_backend} requires BF16")
        if args.experts in {"auto", "grouped", "cute"}:
            raise ValueError(f"--experts {args.experts} requires BF16")
        if args.expert_weights == "mxfp4":
            raise ValueError("packed MXFP4 expert execution requires BF16 model math")
    torch.manual_seed(args.seed)
    model = build_model(
        args.model,
        device=device,
        dtype=dtype,
        **(
            {"lora_adapters": args.lora_adapters}
            if args.lora_adapters is not None
            else {"lora_rank": args.lora_rank, "num_adapters": args.num_adapters}
        ),
        weights=args.weights,
        expert_weights=args.expert_weights,
        parallelism=args.parallelism,
    )
    cp_alignment = 2 * cp if cp > 1 else 1
    capacity = args.pack_tokens or _unpacked_capacity(
        [(context,) * args.microbatch_size] if isinstance(rows, RaggedRows) else layout,
        cp_alignment,
    )
    config = TrainingConfig(
        parallelism=args.parallelism,
        microbatch_tokens=capacity,
        attention=args.attention,
        experts=args.experts,
        expert_compute=DType(args.expert_compute),
        expert_grad_rounding=args.expert_grad_rounding,
        activation_checkpointing=args.activation_checkpointing,
        fuse_dense=args.fuse_dense,
        ep_backend=args.ep_backend,
        fsdp_all_gather=args.fsdp_all_gather,
        fsdp_reduce_scatter=args.fsdp_reduce_scatter,
        head_backend=args.head_backend,
        head_chunk_size=args.head_chunk_size,
    )
    training = stack.enter_context(
        prepare_training(
            model, config, lr=args.lr, broadcast_buffers=args.expert_weights != "mxfp4"
        )
    )
    runner, optimizer = training.model, training.optimizer
    ep_backend, context_group = training.ep_backend, training.context_group
    numerics = (
        {name: policy.to_dict() for name, policy in training.policies.items()}
        if training.policies is not None
        else None
    )
    numerics_unavailable = training.numerics_unavailable
    sharded = expert_shards(model) if ep_backend else set()
    parameter_count = 0
    trainable_by_dtype = Counter()
    for p in model.parameters():
        count = p.numel() * (args.ep if p in sharded else 1)
        parameter_count += count
        if p.requires_grad:
            trainable_by_dtype[str(p.dtype)] += count
    max_seq_len = getattr(model, "max_seq_len", None)
    requested_context = max(args.seq_len) if args.seq_len else context
    if max_seq_len is not None and requested_context > max_seq_len:
        raise ValueError(f"{args.model} supports sequence lengths up to {max_seq_len}")
    if args.routing and not callable(getattr(model, "expert_row_counts", None)):
        raise ValueError(
            "--routing requires a model that implements expert_row_counts(input_ids)"
        )
    document_order = None
    source_slots = None
    if rows is not None and args.num_adapters > 1:
        if isinstance(rows, RaggedRows):
            doc_count = selected_ragged_rows(
                rows,
                global_tokens=args.global_batch_tokens,
                microbatches=microbatches,
                microbatch_size=args.microbatch_size,
                world_size=1 if args.pack_tokens else dp,
            )
        else:
            doc_count = (row_range[1] - row_range[0]) * dp
        # Attach the benchmark's round-robin IDs in original source order.
        # All ranks plan from the same sorted descriptors before data sharding.
        per_rank, extra = divmod(doc_count, dp)
        source_slots = [
            (worker + i) % args.num_adapters
            for worker in range(dp)
            for i in range(per_rank + int(worker < extra))
        ]
        document_order = sorted(range(doc_count), key=source_slots.__getitem__)
    if isinstance(rows, RaggedRows):
        assert context is not None
        layout, widths, row_range = plan_ragged_batches(
            rows,
            global_tokens=args.global_batch_tokens,
            microbatches=microbatches,
            microbatch_size=args.microbatch_size,
            world_size=1 if args.pack_tokens else dp,
            rank=0 if args.pack_tokens else dp_rank,
            context=context,
            pad_to_longest=args.pad_to_longest,
            row_alignment=1 if args.pack_tokens else cp_alignment,
            document_order=document_order,
        )
        if args.pack_tokens:
            layout, packed_widths, row_range = pack_file_rows(
                [doc[0] for doc in layout],
                widths,
                args.pack_tokens,
                dp,
                dp_rank,
                alignment=cp_alignment,
            )
            widths = None
    real_lengths = [length for microbatch in layout for length in microbatch]
    pad_token_id = getattr(model, "pad_token_id", 0)
    vocab_size: int = getattr(model, "vocab_size")
    if rows is not None:
        batches = file_microbatches(
            rows,
            layout,
            row_range[0],
            vocab_size,
            device,
            widths,
            pad_token_id,
            packed_widths=packed_widths,
            position_limit=context
            if packed_widths is not None or cp_alignment > 1
            else None,
            document_order=document_order,
        )
    else:
        batches = materialize_batches(
            layout,
            vocab_size,
            args.seed + dp_rank + 1,
            device,
            args.pad_to_longest,
            pad_token_id=pad_token_id,
        )
    document_slots = None
    if args.num_adapters > 1:
        if document_order is not None:
            assert source_slots is not None
            local_sources = document_order[row_range[0] : row_range[1]]
            document_slots = [source_slots[i] for i in local_sources]
        else:
            document_slots = [
                (dp_rank + i) % args.num_adapters for i in range(len(real_lengths))
            ]
        offset = 0
        for index, batch in enumerate(batches):
            docs = (
                len(batch.packed.physical_lengths)
                if batch.packed
                else batch.input_ids.size(0)
            )
            slots = torch.tensor(document_slots[offset : offset + docs], device=device)
            batches[index] = replace(batch, adapter_slots=slots)
            offset += docs
        if document_order is None:
            from .batch_order import order_adapter_microbatches

            batches, packs = order_adapter_microbatches(
                batches,
                group=dist.group.WORLD if world_size > 1 else None,
                cp_alignment=cp_alignment,
            )
            layout = [tuple(real_lengths[i] for i in pack) or (0,) for pack in packs]
            document_slots = [document_slots[i] for pack in packs for i in pack]
            real_lengths = [n for pack in layout for n in pack if n]
    for _ in range(args.warmup):
        training.step(batches)
    if world_size > 1:
        dist.barrier()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    results = [asdict(training.step(batches)) for _ in range(args.steps)]
    counts = [
        context_token_counts(batch, lengths, cp, cp_rank)
        for batch, lengths in zip(batches, layout, strict=True)
    ]
    physical_tokens, real_tokens, documents = map(sum, zip(*counts, strict=True))
    physical_widths = [
        sum(aligned_document_lengths(b.packed.physical_lengths, cp_alignment))
        if b.packed is not None and cp_alignment > 1
        else aligned_document_lengths((b.input_ids.size(1),), cp_alignment)[0]
        for b in batches
    ]
    local: dict[str, Any] = {
        "rank": rank,
        "dp_rank": dp_rank,
        "fsdp_rank": rank % args.parallelism.fsdp,
        "ep_rank": rank % args.ep,
        "efsdp_rank": rank // args.ep % args.parallelism.efsdp,
        "cp_rank": cp_rank,
        "device": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else device.type,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device)
        if device.type == "cuda"
        else None,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)
        if device.type == "cuda"
        else None,
        "steps": results,
        "real_input_tokens_per_step": real_tokens,
        "physical_input_tokens_per_step": physical_tokens,
        "min_real_sequence_length": min(real_lengths),
        "max_real_sequence_length": max(real_lengths),
        "max_physical_sequence_length": max(map(max, packed_widths))
        if packed_widths is not None
        else max(physical_widths),
        "sequences_per_step": documents,
        "padding_tokens_per_step": physical_tokens - real_tokens,
    }
    if args.global_batch_tokens is not None or isinstance(rows, RaggedRows):
        local["microbatch_layout"] = [
            {
                "count": sum(1 for _ in group),
                "sequences_by_length": dict(Counter(lengths)),
                "physical_width": width,
            }
            for (lengths, width), group in groupby(
                zip(layout, physical_widths, strict=True)
            )
        ]
    if document_order is not None:
        local["source_row_indices"] = local_sources
    elif rows is not None:
        local["source_row_range"] = row_range
    if packed_widths is not None:
        local["max_documents_per_pack"] = max(map(len, layout))
        local["max_physical_tokens_per_pack"] = max(map(sum, packed_widths))
    count = batch_flop_count(model, real_lengths, adapter_slots=document_slots)
    # Only CP peers share sequences. Credit their useful FLOPs once.
    local["useful_flops_per_step"] = {
        key: n // cp + int(cp_rank < n % cp) for key, n in asdict(count).items()
    }
    local["compute_peak"] = resolve_peak(local["device"], str(dtype), args.peak_tflops)
    if args.routing:
        from .layers.adapter_routing import AdapterRouting, use_adapter_routing

        # FSDP wraps this method during optimizer setup. Resolve it after sharding.
        count_expert_rows = getattr(model, "expert_row_counts")
        counts = []
        for logical_batch in batches:
            batch = prepare_microbatch(
                logical_batch,
                context_group,
                pad_token_id=pad_token_id,
            )
            routing = (
                None
                if batch["adapter_slots"] is None
                else AdapterRouting.from_tokens(
                    batch["adapter_slots"], batch["input_ids"], args.num_adapters
                )
            )
            options = {"packed": batch["packed"]} if batch["packed"] is not None else {}
            if context_group is not None:
                options["context_parallel"] = batch["context_parallel"]
            with torch.no_grad(), use_adapter_routing(routing):
                counts.append(count_expert_rows(batch["input_ids"], **options))
        local["expert_rows_by_layer"] = torch.stack(counts).sum(0).tolist()
    if args.trace_dir:
        from .tracing import capture_trace

        filename = f"rank-{rank:04d}.json.gz"
        capture_trace(
            runner,
            optimizer,
            batches,
            head_chunk_size=args.head_chunk_size,
            activities=activities,
            with_stack=args.trace_stacks,
            mode=args.trace_mode,
            labels=args.trace_labels,
            sequence_lengths=layout,
            context_group=context_group,
            path=args.trace_dir / filename,
        )
        local["trace"] = {
            "file": filename,
            "mode": args.trace_mode,
            "activities": activities.split(","),
            "with_stack": args.trace_stacks,
        }
    ranks = [local] * world_size
    if world_size > 1:
        dist.all_gather_object(ranks, local)
    if rank != 0:
        return
    real_tokens = sum(r["real_input_tokens_per_step"] for r in ranks)
    steps, averages = summarize(ranks, real_tokens, world_size)
    preset = PRESETS.get(args.model)
    configurable_experts = preset is not None and preset.lora_expert_weights is not None
    precision = (
        model.precision_metrics(config, pretrained=args.weights == "pretrained")
        if isinstance(model, Model)
        else {}
    )
    report = {
        "model": args.model,
        "data": data,
        "weights": args.weights,
        "seed": args.seed,
        "base_dtype": str(dtype),
        "numerics": numerics,
        "fsdp_all_gather": args.fsdp_all_gather,
        "fsdp_reduce_scatter": args.fsdp_reduce_scatter,
        "parameters": parameter_count,
        "trainable_by_dtype": trainable_by_dtype,
        "lora_rank": args.lora_rank,
        "num_adapters": args.num_adapters,
        "lora_adapters": [
            asdict(config) if config else None for config in model.lora_adapters
        ]
        if isinstance(model, Model) and model.lora_adapters
        else args.lora_adapters,
        "lora_targets": list(getattr(model, "lora_targets")) if args.lora_rank else [],
        "head_chunk_size": args.head_chunk_size,
        "head_backend": args.head_backend,
        "attention": args.attention if args.model in PRESETS else None,
        "cp_layout": ContextLayout.ZIGZAG if cp > 1 else None,
        "cp_attention_backend": getattr(model, "cp_attention_backend", None)
        if cp > 1
        else None,
        "cp_attention_strategy": getattr(model, "cp_attention_strategy", None)
        if cp > 1
        else None,
        "experts": args.experts if configurable_experts else None,
        "expert_weights": args.expert_weights,
        "expert_compute": args.expert_compute if configurable_experts else None,
        "requested_expert_compute": args.expert_compute
        if configurable_experts
        else None,
        "expert_grad_rounding": None,
        "expert_precision": None,
        **precision,
        "ep_backend": ep_backend,
        "activation_checkpointing": args.activation_checkpointing,
        "fuse_dense": args.fuse_dense,
        "optimizer": "AdamW",
        "fused_optimizer": device.type == "cuda",
        "lr": args.lr,
        "parallelism": args.parallelism.report() | {"pp": 1, "tp": 1},
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda if device.type == "cuda" else None,
        "transformers": getattr(model, "transformers_version", None),
        "warmup_steps": args.warmup,
        "measured_steps": args.steps,
        "microbatches_per_rank": len(layout),
        "sequences_per_step": sum(r["sequences_per_step"] for r in ranks),
        "pad_to_longest": args.pad_to_longest,
        "pad_token_id": pad_token_id,
        "real_input_tokens_per_step": real_tokens,
        "physical_input_tokens_per_step": sum(
            r["physical_input_tokens_per_step"] for r in ranks
        ),
        "padding_tokens_per_step": sum(r["padding_tokens_per_step"] for r in ranks),
        "ranks": [{k: v for k, v in r.items() if k != "steps"} for r in ranks],
        "mean": averages,
        "mfu": summarize_mfu(ranks, averages),
        "steps": steps,
    }
    if numerics_unavailable is not None:
        report["numerics_unavailable_reason"] = numerics_unavailable
    if args.global_batch_tokens is None and not isinstance(rows, RaggedRows):
        report.update(
            sequences_per_microbatch=args.microbatch_size,
            sequence_lengths=[group[0] for group in layout],
        )
    else:
        report.update(
            max_sequence_length=context,
            max_sequences_per_microbatch=args.microbatch_size,
        )
        if args.global_batch_tokens is not None:
            report["global_batch_tokens"] = args.global_batch_tokens
        if args.pack_tokens:
            report["microbatch_tokens"] = args.pack_tokens
            report["pack_tokens"] = args.pack_tokens
            report["max_sequences_per_microbatch"] = max(
                r["max_documents_per_pack"] for r in ranks
            )
    if args.weights == "pretrained" and preset is not None:
        report.update(checkpoint=preset.checkpoint, revision=preset.revision)
    if args.head_backend == "fused":
        report["head_gradient_schedule"] = (
            "Each chunk computes its per-target hidden-state adjoint during forward. Backward scales it by the upstream loss gradient."
        )
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded)
    print(encoded, end="")


def main() -> None:
    args = parse_args()
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    with training_device(blackwell_only=args.experts == "cute") as device:
        benchmark(args, device, dist.get_rank() if world_size > 1 else 0, world_size)


if __name__ == "__main__":
    main()
