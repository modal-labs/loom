"""Benchmark eager AdamW updates over a fixed set of microbatches."""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, replace
from itertools import groupby
from pathlib import Path
from statistics import mean
from typing import Any

import torch
import torch.distributed as dist
from torch import nn

from .engine import (
    Microbatch,
    StepResult,
    balances_causal_shards,
    context_shard_widths,
    context_token_counts,
    prepare_microbatch,
    train_step,
)
from .flops import estimate_model_flops
from .hardware import resolve_peak
from .kernels.cp_layout import aligned_document_lengths
from .models import (
    GPT_OSS_PRESETS,
    MODEL_NAMES,
    BenchmarkLM,
    build_model,
    resolve_lora_scope,
)
from .numerics import DType, UnrepresentedDType
from .parallelism import Parallelism, default_ep_backend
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
    DEFAULT_LORA_RANK,
    add_checkpoint_arguments,
    add_microbatch_tokens_argument,
    default_microbatch_tokens,
    training_device,
    training_optimizer,
)

DEFAULT_MICROBATCHES = 4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default="tiny-dense",
        help=f"{', '.join(MODEL_NAMES)}, or package.module:factory",
    )
    parser.add_argument(
        "--weights",
        choices=["random", "pretrained"],
        default="random",
        help="load released weights for gpt-oss-20b, or initialize locally",
    )
    parser.add_argument(
        "--expert-compute",
        choices=("bf16", "mxfp8", "mxfp4", "nvfp4"),
        default="bf16",
        help="GPT-OSS expert GEMM operand format; native block-scaled compute requires Blackwell",
    )
    parser.add_argument(
        "--expert-grad-rounding",
        choices=("nearest", "stochastic"),
        default="stochastic",
        help="round BF16 activation gradients when casting them to MXFP8 in block-scaled experts",
    )
    parser.add_argument(
        "--expert-weights",
        choices=["mxfp4", "bf16"],
        help="resident format of the released GPT-OSS expert projections",
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--dp",
        type=int,
        help="replicated data-parallel degree (default: torchrun WORLD_SIZE divided by CP)",
    )
    parser.add_argument(
        "--fsdp",
        type=int,
        default=1,
        help="dense weight-sharding degree (current backend: 1)",
    )
    parser.add_argument(
        "--ep",
        type=int,
        default=1,
        help="expert-parallel degree on the dense ranks",
    )
    parser.add_argument(
        "--ep-backend",
        choices=("torch", "peer", "nvfp4-peer"),
        help="defaults to peer for local CuTe experts on peer-addressable Blackwell GPUs",
    )
    parser.add_argument(
        "--cp", type=int, default=1, help="context-parallel ranks per replica"
    )
    parser.add_argument(
        "--dtype", choices=["auto", "fp32", "fp16", "bf16"], default="auto"
    )
    parser.add_argument(
        "--numerics",
        type=Path,
        metavar="FILE",
        help="JSON object mapping parameter names or glob patterns to precision settings",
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
        help="per rank per optimizer step (default 4 without a manifest capacity)",
    )
    step_size.add_argument(
        "--global-batch-tokens",
        type=int,
        help="exact unpadded input tokens across all ranks per optimizer step",
    )
    step_size.add_argument(
        "--padded-batch-tokens",
        type=int,
        help="exact input tokens including padding per update, replaying every row of a ragged .npz (default from its manifest)",
    )
    parser.add_argument(
        "--microbatch-size",
        type=int,
        default=1,
        help="independent sequences per microbatch (maximum in token-budget mode)",
    )
    add_microbatch_tokens_argument(parser)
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
        choices=["eager", "flex", "fa4", "auto"],
        help="attention backend; defaults to auto for CP (prefer FA4), eager otherwise",
    )
    parser.add_argument(
        "--experts",
        choices=["eager", "grouped", "cute", "fused", "fused-tiles"],
        help="GPT-OSS expert matrix multiplication backend",
    )
    add_checkpoint_arguments(parser)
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
        help=f"adapter rank, 0 for full training (default {DEFAULT_LORA_RANK} on presets, 0 on custom factories)",
    )
    parser.add_argument(
        "--lora-scope",
        choices=["all", "qv", "tinker"],
        help="tinker adapts attention, MLP and output head (CP default); GPT-OSS also supports all (attention and experts) or qv",
    )
    parser.add_argument(
        "--head-chunk-size",
        type=int,
        help="target rows per head chunk (default 4096 on CP presets, 0 for full logits otherwise)",
    )
    parser.add_argument(
        "--head-backend",
        choices=["eager", "fused", "quack", "combined"],
        default="eager",
        help="chunked vocabulary loss (combined for BF16 LoRA with FP32 logits, quack for trainable heads, fused for frozen weights)",
    )
    parser.add_argument(
        "--fuse-dense",
        action="store_true",
        help="enable the optional fused GPT-OSS dense operations",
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
    if args.numerics is not None:
        try:
            args.numerics = json.loads(args.numerics.read_text())
            if not isinstance(args.numerics, dict):
                raise ValueError("expected a JSON object of parameter rules")
        except (OSError, ValueError) as error:
            parser.error(f"--numerics: {error}")
    try:
        world_size = int(os.environ.get("WORLD_SIZE", 1))
        args.parallelism = Parallelism(
            dp=max(1, world_size // max(1, args.cp * args.fsdp))
            if args.dp is None
            else args.dp,
            fsdp=args.fsdp,
            ep=args.ep,
            cp=args.cp,
        )
        args.parallelism.validate_runtime(world_size)
    except ValueError as error:
        parser.error(str(error))
    if args.ep > 1 and args.model in MODEL_NAMES and args.model not in GPT_OSS_PRESETS:
        parser.error(
            f"{args.model} does not support expert parallelism; use gpt-oss-20b"
        )
    if args.ep_backend is None:
        args.ep_backend = (
            default_ep_backend(args.ep)
            if args.model in GPT_OSS_PRESETS
            and args.experts in (None, "cute")
            and args.dtype in {"bf16", "auto"}
            and args.device != "cpu"
            else "torch"
        )
    if args.moe_save_preactivation and (
        args.ep_backend == "torch"
        or args.model not in GPT_OSS_PRESETS
        or args.expert_compute not in ("mxfp4", "nvfp4")
    ):
        parser.error("--moe-save-preactivation requires GPT-OSS with FP4 peer EP")
    if args.ep_backend != "torch":
        if args.ep == 1:
            parser.error("peer communication requires --ep > 1")
        if args.model in GPT_OSS_PRESETS:
            if args.experts not in (None, "cute"):
                parser.error("GPT-OSS peer communication requires --experts cute")
            args.experts = "cute"
    validate_trace_arguments(parser, args)
    if args.peak_tflops is not None and not (0 < args.peak_tflops < math.inf):
        parser.error("--peak-tflops must be positive and finite")
    if args.padded_batch_tokens is not None and not args.token_file:
        parser.error("--padded-batch-tokens requires a ragged --token-file")
    if args.pack_tokens is not None and (
        args.pack_tokens < 2
        or (args.cp == 1 and args.attention != "fa4")
        or not args.token_file
        or args.microbatch_size != 1
        or args.microbatches is not None
    ):
        parser.error(
            "--microbatch-tokens requires a cap >= 2, --attention fa4 or CP, a ragged --token-file and a token budget; omit --microbatches and use --microbatch-size 1"
        )
    if args.expert_compute != "bf16":
        if (
            args.model != "gpt-oss-20b"
            or args.weights != "pretrained"
            or args.expert_weights not in (None, "mxfp4")
            or args.experts not in (None, "cute")
            or args.lora_rank == 0
        ):
            parser.error(
                "native block-scaled expert compute requires pretrained GPT-OSS LoRA with packed MXFP4 weights and the CuTe backend"
            )
        args.experts, args.expert_weights = "cute", "mxfp4"
    if args.expert_weights is not None and (
        args.model != "gpt-oss-20b" or args.weights != "pretrained"
    ):
        parser.error(
            "--expert-weights selects the resident format of pretrained gpt-oss-20b"
        )
    if (
        args.model == "gpt-oss-20b"
        and args.weights == "pretrained"
        and args.expert_weights is None
    ):
        args.expert_weights = (
            "bf16" if args.lora_rank == 0 or args.experts == "cute" else "mxfp4"
        )
    if args.experts is None:
        args.experts = "fused" if args.expert_weights == "mxfp4" else "eager"
    args.attention = args.attention or ("auto" if args.cp > 1 else "eager")
    if args.attention == "auto" and args.cp == 1:
        parser.error("--attention auto requires --cp > 1")
    if args.cp > 1 and args.attention == "flex":
        parser.error("context-parallel attention supports FA4 or the PyTorch reference")
    if (
        (args.attention != "eager" and args.cp == 1)
        or args.checkpoint_layers
        or args.experts != "eager"
    ) and args.model not in GPT_OSS_PRESETS:
        parser.error(
            "nondefault attention/expert backends and decoder checkpointing require a GPT-OSS preset"
        )
    if (
        args.token_file is None
        and args.global_batch_tokens is None
        and args.padded_batch_tokens is None
        and args.microbatches is None
    ):
        args.microbatches = DEFAULT_MICROBATCHES
    sizes = (
        args.steps,
        args.microbatches,
        args.global_batch_tokens,
        args.padded_batch_tokens,
        args.microbatch_size,
    )
    if any(size is not None and size < 1 for size in sizes):
        parser.error("step count, batch size and microbatch size must be positive")
    if args.lora_adapters is not None:
        from .layers.lora_config import LoRAConfig

        if (
            args.lora_rank is not None
            or args.lora_scope is not None
            or args.num_adapters != 1
        ):
            parser.error("--lora-adapters supplies rank, scope and adapter count")
        if not isinstance(args.lora_adapters, list) or not args.lora_adapters:
            parser.error("--lora-adapters requires a nonempty list of JSON objects")
        try:
            slots = [LoRAConfig(**spec) for spec in args.lora_adapters]
        except (TypeError, ValueError) as error:
            parser.error(f"--lora-adapters: {error}")
        args.lora_adapters = [asdict(slot) for slot in slots]
        args.num_adapters = len(slots)
        args.lora_rank = max(slot.rank for slot in slots)
        args.lora_scope = "tinker"
    if args.lora_rank is None:
        args.lora_rank = DEFAULT_LORA_RANK if args.model in MODEL_NAMES else 0
    if args.num_adapters < 1 or (args.num_adapters > 1 and not args.lora_rank):
        parser.error("--num-adapters must be positive and mixed slots require LoRA")
    try:
        args.lora_scope = resolve_lora_scope(
            args.model, args.lora_rank, args.lora_scope, parallelism=args.parallelism
        )
    except ValueError as error:
        parser.error(str(error))
    if args.fuse_dense and (args.model not in GPT_OSS_PRESETS or args.lora_rank < 1):
        parser.error("--fuse-dense requires a GPT-OSS LoRA preset")
    if args.head_chunk_size is None:
        args.head_chunk_size = (
            BenchmarkLM.cp_head_chunk_size
            if args.cp > 1 and args.model in MODEL_NAMES
            else 0
        )
    if args.head_backend in {"quack", "combined"} and (
        args.head_chunk_size <= 0 or args.model not in MODEL_NAMES
    ):
        parser.error(
            f"--head-backend {args.head_backend} requires a preset and positive --head-chunk-size"
        )
    if args.head_backend == "fused" and (
        args.model not in GPT_OSS_PRESETS
        or not args.lora_rank
        or args.head_chunk_size <= 0
    ):
        parser.error(
            "--head-backend fused requires a GPT-OSS LoRA preset and positive --head-chunk-size"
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
    elif args.global_batch_tokens is not None:
        if len(lengths) != 1:
            parser.error("--global-batch-tokens requires a single --seq-len")
    elif len(lengths) == 1:
        lengths *= args.microbatches
    elif len(lengths) != args.microbatches:
        parser.error("provide one sequence length, or one per microbatch")
    args.seq_len = lengths
    if args.routing and args.model == "tiny-dense":
        parser.error("--routing requires an MoE model")
    if args.model not in MODEL_NAMES and ":" not in args.model:
        parser.error(
            f"unknown model {args.model!r}. Select a preset or package.module:factory"
        )
    if (
        args.weights == "pretrained"
        and args.model != "gpt-oss-20b"
        and ":" not in args.model
    ):
        parser.error(
            "--weights pretrained requires gpt-oss-20b or a factory that loads weights"
        )
    return args


def plan_token_batches(
    global_tokens: int, seq_len: int, microbatch_size: int, world_size: int, rank: int
) -> list[tuple[int, ...]]:
    """Real document lengths for each backward call on one rank."""
    if (
        min(global_tokens, microbatch_size, world_size) < 1
        or seq_len < 2
        or not 0 <= rank < world_size
    ):
        raise ValueError("expected positive sizes, seq_len >= 2 and a valid rank")
    # With length two every document contributes an even number of inputs.
    unit = 2 if seq_len == 2 else 1
    if global_tokens % unit:
        raise ValueError(
            "an odd global token budget cannot be split into length-2 sequences"
        )
    units, extras = divmod(global_tokens // unit, world_size)
    local_tokens = unit * (units + int(rank < extras))
    capacity = seq_len * microbatch_size
    global_capacity = capacity * world_size
    calls = (global_tokens + global_capacity - 1) // global_capacity
    if unit * units < 2 * calls:
        raise ValueError(
            "global token budget cannot provide a sequence of length >= 2 for every rank and backward call"
        )

    layout = []
    for calls_left in range(calls - 1, -1, -1):
        # Reserve a legal document for each remaining synchronized backward call.
        tokens = min(capacity, local_tokens - 2 * calls_left)
        rows = (tokens + seq_len - 1) // seq_len
        width, longer = divmod(tokens, rows)
        layout.append((width + 1,) * longer + (width,) * (rows - longer))
        local_tokens -= tokens
    return layout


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
        "global_flops_per_step": None,
        "aggregate_peak_tflops": peak,
        "forward_backward_percent": None,
        "step_percent": None,
    }
    if any(count is None for count in counts):
        result["unavailable_reason"] = (
            "A model provider did not supply FLOP accounting."
        )
        return result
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


def gpt_oss_expert_precision(
    model: nn.Module, backend: str, pretrained: bool
) -> tuple[dict[str, Any], int]:
    banks = [layer.mlp.experts for layer in model.backbone.layers]
    packed = hasattr(banks[0], "logical_weight_elements")
    if packed:
        metadata = dict(banks[0].precision_metadata)
        metadata["weight_decode"] = (
            "native_blockscaled_mma"
            if banks[0].forward_dtype != "bf16"
            else "inside_gemm_tile"
            if backend == "fused-tiles"
            else "temporary_bf16_projection"
        )
        logical_elements = sum(bank.logical_weight_elements for bank in banks)
        resident_bytes = sum(bank.resident_projection_bytes for bank in banks)
    else:
        projection_tensors = [
            w for bank in banks for w in (bank.gate_up_proj, bank.down_proj)
        ]
        logical_elements = sum(w.numel() for w in projection_tensors)
        resident_bytes = sum(w.nbytes for w in projection_tensors)
        dtype = str(projection_tensors[0].dtype).removeprefix("torch.")
        metadata = {
            "resident_format": dtype,
            "forward_arithmetic": dtype,
            "input_gradient_arithmetic": dtype,
            "projection_backend": backend,
        }
    ep = getattr(model, "expert_parallel", None)
    degree = dist.get_world_size(ep.group) if ep is not None else 1
    sharded = set(model.expert_sharded_parameters()) if ep is not None else set()
    logical_elements *= degree
    metadata.update(
        experts_per_rank=banks[0].down_proj_bias.shape[0],
        router_weight_dtype=str(model.backbone.layers[0].mlp.router.weight.dtype),
        # The pinned GPT-OSS router passes its projection dtype to top-k softmax.
        router_score_dtype=str(model.backbone.layers[0].mlp.router.weight.dtype),
        checkpoint_format="mxfp4_e2m1_e8m0" if pretrained else None,
        logical_projection_elements=logical_elements,
        resident_projection_bytes=resident_bytes,
        expert_projection_weight_gradients=not packed
        and banks[0].gate_up_proj.requires_grad,
        expert_adapter_parameters=sum(
            p.numel() * (degree if p in sharded else 1)
            for bank in banks
            if hasattr(bank, "expert_lora")
            for p in bank.expert_lora.parameters()
        ),
    )
    return metadata, logical_elements if packed else 0


def benchmark(
    args: argparse.Namespace, device: torch.device, rank: int, world_size: int
) -> None:
    args.parallelism.validate_runtime(world_size)
    cp = args.parallelism.cp
    dp = args.parallelism.dp
    dp_rank, cp_rank = divmod(rank, cp)
    context_group = args.parallelism.create_context_group()
    rows = None
    widths = None
    packed_widths = None
    padded_tokens = args.padded_batch_tokens
    context = args.seq_len[0] if args.seq_len else None
    data = {"kind": "synthetic"}
    if args.token_file is not None:
        rows, data = load_token_file(args.token_file, context)
        microbatches = args.microbatches or DEFAULT_MICROBATCHES
        if isinstance(rows, RaggedRows):
            if (
                padded_tokens is None
                and args.global_batch_tokens is None
                and args.microbatches is None
            ):
                padded_tokens = data.get("padded_batch_tokens")
                if padded_tokens is not None and (
                    type(padded_tokens) is not int or padded_tokens < 1
                ):
                    raise ValueError(
                        "the manifest padded token capacity must be a positive integer"
                    )
            observed_max = int((rows.offsets[1:] - rows.offsets[:-1]).max())
            context = context or data.get("max_seq_len", observed_max)
            if not isinstance(context, int) or context < observed_max:
                raise ValueError("context cap must cover every sequence in the file")
            budget = padded_tokens or args.global_batch_tokens
            if args.pack_tokens is not None and budget is None:
                raise ValueError(
                    "--microbatch-tokens requires an explicit global token budget or a manifest capacity"
                )
            if (
                args.pack_tokens is None
                and budget is not None
                and args.microbatch_size == 1
                and not args.pad_to_longest
                and (cp > 1 or args.attention == "fa4")
            ):
                args.pack_tokens = default_microbatch_tokens(
                    context,
                    padded_tokens,
                    cp,
                    preactivation=args.moe_save_preactivation,
                )
        else:
            if args.padded_batch_tokens is not None or args.pack_tokens:
                raise ValueError(
                    "--padded-batch-tokens and --microbatch-tokens require a ragged .npz file"
                )
            context = rows.shape[1]
            layout, row_range = plan_file_batches(
                rows.shape,
                args.global_batch_tokens,
                microbatches,
                args.microbatch_size,
                dp,
                dp_rank,
            )
    elif args.global_batch_tokens is None:
        layout = [(length,) * args.microbatch_size for length in args.seq_len]
    else:
        layout = plan_token_batches(
            args.global_batch_tokens,
            args.seq_len[0],
            args.microbatch_size,
            dp,
            dp_rank,
        )
    activities = args.trace_activities or (
        "cpu,cuda" if device.type == "cuda" else "cpu"
    )
    if device.type == "cpu" and (
        args.peak_tflops is not None or (args.trace_dir and "cuda" in activities)
    ):
        raise ValueError("CUDA traces and per-GPU peak TFLOP/s require a CUDA device")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported(
        including_emulation=False
    )
    if args.dtype == "bf16" and device.type == "cuda" and not use_bf16:
        raise ValueError("This GPU lacks native BF16. Use --dtype fp32.")
    base_format = DType.BF16 if use_bf16 else DType.FP32
    if args.dtype != "auto":
        base_format = DType(args.dtype)
    dtype = base_format.as_torch()
    if args.attention in {"flex", "fa4"} and device.type != "cuda":
        raise ValueError(f"{args.attention} attention requires CUDA")
    if (
        args.attention == "fa4"
        and cp > 1
        and dtype not in (torch.bfloat16, torch.float16)
    ):
        raise ValueError("--attention fa4 with CP requires BF16 or FP16 model math")
    if args.attention == "fa4" and cp == 1 and dtype != torch.bfloat16:
        raise ValueError("--attention fa4 requires BF16 model math")
    if args.fuse_dense and (device.type != "cuda" or dtype != torch.bfloat16):
        raise ValueError("--fuse-dense requires CUDA and BF16")
    if args.head_backend in {"fused", "quack", "combined"} and (
        device.type != "cuda" or dtype != torch.bfloat16
    ):
        raise ValueError(f"--head-backend {args.head_backend} requires CUDA and BF16")
    if args.experts == "grouped" and (device.type != "cuda" or dtype != torch.bfloat16):
        raise ValueError("--experts grouped requires CUDA and BF16")
    if args.experts == "cute" and (
        device.type != "cuda"
        or dtype != torch.bfloat16
        or torch.cuda.get_device_capability(device)[0] != 10
    ):
        raise ValueError("--experts cute requires a Blackwell SM100/SM103 GPU and BF16")
    if args.expert_weights == "mxfp4" and (
        device.type != "cuda" or dtype != torch.bfloat16
    ):
        raise ValueError(
            "packed MXFP4 expert execution requires CUDA and BF16 model math"
        )
    torch.manual_seed(args.seed)
    model = build_model(
        args.model,
        device=device,
        dtype=dtype,
        **(
            {"lora_adapters": args.lora_adapters}
            if args.lora_adapters is not None
            else {
                "lora_rank": args.lora_rank,
                "num_adapters": args.num_adapters,
                "lora_scope": args.lora_scope,
            }
        ),
        weights=args.weights,
        expert_weights=args.expert_weights,
        parallelism=args.parallelism,
    )
    if args.head_backend == "fused":
        if (
            not isinstance(model.lm_head, torch.nn.Linear)
            or model.lm_head.weight.requires_grad
        ):
            raise ValueError(
                "--head-backend fused requires a frozen linear output head"
            )
        model.lm_head.loom_head_backend = "fused"
    elif args.head_backend in {"quack", "combined"}:
        model.lm_head.loom_head_backend = args.head_backend
    if args.model in GPT_OSS_PRESETS and (
        args.attention != "eager"
        or args.checkpoint_layers
        or args.experts != "eager"
        or args.fuse_dense
    ):
        from .models.gpt_oss import configure_gpt_oss_training

        configure_gpt_oss_training(
            model,
            attention="eager" if args.attention == "auto" else args.attention,
            checkpoint_layers=args.checkpoint_layers,
            experts=args.experts,
            **(
                {
                    "expert_compute": DType(args.expert_compute),
                    "expert_grad_rounding": args.expert_grad_rounding,
                }
                if args.expert_compute != "bf16"
                else {}
            ),
            **({"fuse_dense": True} if args.fuse_dense else {}),
        )
    if cp > 1:
        configure_cp = getattr(model, "configure_context_parallel", None)
        if configure_cp is not None:
            configure_cp(
                backend="torch" if args.attention == "eager" else args.attention
            )
        elif args.attention != "auto":
            raise ValueError(
                "custom model must implement configure_context_parallel() to select a CP attention backend"
            )
    tokens_per_rank = None
    if args.ep_backend != "torch":
        capacity = args.pack_tokens or (
            context * args.microbatch_size
            if isinstance(rows, RaggedRows)
            else max(map(sum, layout))
        )
        tokens_per_rank = (capacity + cp - 1) // cp
    ep_backend = args.parallelism.configure_experts(
        model, backend=args.ep_backend, tokens_per_rank=tokens_per_rank
    )
    if args.moe_save_preactivation:
        model.configure_moe_recompute(DType(args.moe_save_preactivation))
    from .parameter_policy import configure_parameter_numerics

    try:
        policies = configure_parameter_numerics(
            model, args.numerics, parallelism=args.parallelism
        )
        numerics = {name: policy.to_dict() for name, policy in policies.items()}
        numerics_unavailable = None
    except UnrepresentedDType as error:
        if args.numerics is not None or ":" not in args.model:
            raise
        # A custom provider can train with its own unmodeled formats.
        numerics = None
        numerics_unavailable = str(error)
    sharded = set(model.expert_sharded_parameters()) if ep_backend else set()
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
    balance_causal = balances_causal_shards(model)
    cp_alignment = 2 * cp if cp > 1 and balance_causal else 1
    document_order = None
    source_slots = None
    if rows is not None and args.num_adapters > 1:
        if isinstance(rows, RaggedRows):
            doc_count = selected_ragged_rows(
                rows,
                global_tokens=args.global_batch_tokens,
                padded_tokens=padded_tokens,
                microbatches=microbatches,
                microbatch_size=args.microbatch_size,
                world_size=1 if args.pack_tokens else dp,
            )
        else:
            doc_count = (row_range[1] - row_range[0]) * dp
        # Attach the benchmark's round-robin IDs in original source order.
        # Every replica then plans from the same sorted descriptors before DP slicing.
        per_rank, extra = divmod(doc_count, dp)
        source_slots = [
            (worker + i) % args.num_adapters
            for worker in range(dp)
            for i in range(per_rank + int(worker < extra))
        ]
        document_order = sorted(range(doc_count), key=source_slots.__getitem__)
    if isinstance(rows, RaggedRows):
        layout, widths, row_range = plan_ragged_batches(
            rows,
            global_tokens=args.global_batch_tokens,
            padded_tokens=padded_tokens,
            microbatches=microbatches,
            microbatch_size=args.microbatch_size,
            world_size=1 if args.pack_tokens else dp,
            rank=0 if args.pack_tokens else dp_rank,
            context=min(context, args.pack_tokens) if args.pack_tokens else context,
            pad_to_longest=args.pad_to_longest,
            defer_packed_padding=bool(args.pack_tokens and cp_alignment > 1),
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
                padded_tokens=padded_tokens if cp_alignment > 1 else None,
                keep_doc_padding=args.pad_to_longest,
            )
            widths = None
    real_lengths = [length for microbatch in layout for length in microbatch]
    pad_token_id = getattr(model, "pad_token_id", 0)
    if rows is not None:
        batches = file_microbatches(
            rows,
            layout,
            row_range[0],
            model.vocab_size,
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
            model.vocab_size,
            args.seed + dp_rank + 1,
            device,
            args.pad_to_longest,
            pad_token_id=pad_token_id,
        )
    document_slots = None
    if args.num_adapters > 1:
        if document_order is not None:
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
    runner, optimizer = training_optimizer(
        model, device, args.lr, broadcast_buffers=args.expert_weights != "mxfp4"
    )

    def run_step() -> StepResult:
        return train_step(
            runner,
            optimizer,
            batches,
            head_chunk_size=args.head_chunk_size,
            context_group=context_group,
        )

    for _ in range(args.warmup):
        run_step()
    if world_size > 1:
        dist.barrier()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    results = [asdict(run_step()) for _ in range(args.steps)]
    counts = [
        context_token_counts(batch, lengths, cp, cp_rank, balance_causal=balance_causal)
        for batch, lengths in zip(batches, layout, strict=True)
    ]
    physical_tokens, real_tokens, documents = map(sum, zip(*counts, strict=True))
    physical_widths = [
        sum(aligned_document_lengths(b.packed.physical_lengths, cp_alignment))
        if b.packed is not None and cp_alignment > 1
        else sum(context_shard_widths(b.input_ids.size(1), cp, balance_causal))
        for b in batches
    ]
    local = {
        "rank": rank,
        "dp_rank": dp_rank,
        "cp_rank": cp_rank,
        "device": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "cpu",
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
    flop_slots = document_slots if args.lora_adapters is not None else None
    count = estimate_model_flops(model, real_lengths, adapter_slots=flop_slots)
    # A sequence spans CP ranks. Credit its useful FLOPs once per replica.
    local["useful_flops_per_step"] = (
        {key: n // cp + int(cp_rank < n % cp) for key, n in asdict(count).items()}
        if count is not None
        else None
    )
    local["compute_peak"] = resolve_peak(local["device"], str(dtype), args.peak_tflops)
    if args.routing:
        from .layers.adapter_routing import AdapterRouting, use_adapter_routing

        counts = []
        for logical_batch in batches:
            batch = prepare_microbatch(
                logical_batch,
                context_group,
                balance_causal=balance_causal,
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
            with use_adapter_routing(routing):
                counts.append(model.expert_row_counts(batch["input_ids"], **options))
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
    close_experts = getattr(model, "close_expert_parallel", None)
    if ep_backend and close_experts is not None:
        close_experts()
    ranks = [local]
    if world_size > 1:
        ranks = [None] * world_size
        dist.all_gather_object(ranks, local)
    if rank != 0:
        return
    real_tokens = sum(r["real_input_tokens_per_step"] for r in ranks)
    steps, averages = summarize(ranks, real_tokens, world_size)
    if device.type == "cpu":
        averages = {k.replace("_per_gpu", "_per_rank"): v for k, v in averages.items()}
    expert_precision = None
    packed_elements = 0
    if args.model in GPT_OSS_PRESETS:
        expert_precision, packed_elements = gpt_oss_expert_precision(
            model, args.experts, args.weights == "pretrained"
        )
    report = {
        "model": args.model,
        "data": data,
        "weights": args.weights,
        "seed": args.seed,
        "base_dtype": str(dtype),
        "numerics": numerics,
        "parameters": parameter_count + packed_elements,
        "trainable_by_dtype": trainable_by_dtype,
        "lora_rank": args.lora_rank,
        "num_adapters": args.num_adapters,
        "lora_adapters": args.lora_adapters,
        "lora_scope": args.lora_scope,
        "lora_targets": list(model.lora_targets) if args.lora_rank else [],
        "head_chunk_size": args.head_chunk_size,
        "head_backend": args.head_backend,
        "attention": args.attention if args.model in GPT_OSS_PRESETS else None,
        "cp_attention_backend": getattr(model, "cp_attention_backend", None)
        if cp > 1
        else None,
        "cp_attention_strategy": getattr(model, "cp_attention_strategy", None)
        if cp > 1
        else None,
        "experts": args.experts if args.model in GPT_OSS_PRESETS else None,
        "expert_weights": args.expert_weights,
        "expert_compute": args.expert_compute,
        "expert_grad_rounding": args.expert_grad_rounding
        if args.expert_compute != "bf16"
        else None,
        "expert_precision": expert_precision,
        "ep_backend": ep_backend,
        "moe_save_preactivation": args.moe_save_preactivation,
        "checkpoint_layers": args.checkpoint_layers,
        "fuse_dense": args.fuse_dense,
        "optimizer": "AdamW",
        "fused_optimizer": device.type == "cuda",
        "lr": args.lr,
        "parallelism": {
            **args.parallelism.to_dict(),
            "dp_replicas": args.parallelism.dp,
            "pp": 1,
            "tp": 1,
        },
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
    if (
        args.global_batch_tokens is None
        and padded_tokens is None
        and not isinstance(rows, RaggedRows)
    ):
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
        if padded_tokens is not None:
            report["padded_batch_tokens"] = padded_tokens
        if args.pack_tokens:
            report["microbatch_tokens"] = args.pack_tokens
            report["pack_tokens"] = args.pack_tokens
            report["max_sequences_per_microbatch"] = max(
                r["max_documents_per_pack"] for r in ranks
            )
    if args.weights == "pretrained" and args.model == "gpt-oss-20b":
        from .models.gpt_oss.checkpoint import CHECKPOINT_ID, CHECKPOINT_REVISION

        report.update(checkpoint=CHECKPOINT_ID, revision=CHECKPOINT_REVISION)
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
    with training_device(args.device) as device:
        benchmark(args, device, dist.get_rank() if world_size > 1 else 0, world_size)


if __name__ == "__main__":
    main()
