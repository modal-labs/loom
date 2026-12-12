"""Benchmark eager AdamW updates over a fixed set of microbatches."""

import argparse
from collections import Counter
from dataclasses import asdict
from itertools import groupby
import json
import math
import os
from pathlib import Path
from statistics import mean

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from .engine import Microbatch, train_step
from .flops import estimate_model_flops
from .hardware import resolve_peak
from .models import GPT_OSS_PRESETS, MODEL_NAMES, build_model, resolve_lora_scope
from .numerics import DType, UnrepresentedDType
from .parallelism import Parallelism
from .token_file import (
    RaggedRows,
    file_microbatches,
    load_token_file,
    pack_file_rows,
    plan_file_batches,
    plan_ragged_batches,
)

DEFAULT_MICROBATCHES = 4


def parse_args():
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
        "--expert-weights",
        choices=["mxfp4", "bf16"],
        help="resident format of the released GPT-OSS expert projections",
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--dp",
        type=int,
        help="replicated data-parallel degree (default: torchrun WORLD_SIZE)",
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
        help="expert-parallel degree on the dense ranks (current backend: 1)",
    )
    parser.add_argument(
        "--cp", type=int, default=1, help="context-parallel degree (current backend: 1)"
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
    parser.add_argument(
        "--trace-dir",
        type=Path,
        help="capture one extra update as a Perfetto trace per rank",
    )
    parser.add_argument(
        "--trace-mode",
        choices=["operators", "phases"],
        default="operators",
        help="trace individual PyTorch operators and CUDA kernels, or only forward, backward and optimizer phases",
    )
    parser.add_argument(
        "--trace-activities",
        choices=["cpu,cuda", "cuda", "cpu"],
        help="default: cpu,cuda on GPU or cpu on CPU",
    )
    parser.add_argument(
        "--trace-stacks",
        action="store_true",
        help="capture host call stacks with CPU activity in operators mode",
    )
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
        help="exact physical input positions per update, replaying every row of a ragged .npz (default from its manifest)",
    )
    parser.add_argument(
        "--microbatch-size",
        type=int,
        default=1,
        help="independent sequences per microbatch (maximum in token-budget mode)",
    )
    parser.add_argument(
        "--pack-tokens",
        type=int,
        help="coalesce whole ragged documents into FA4 varlen microbatches of at most this many physical tokens",
    )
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
        choices=["eager", "flex", "fa4"],
        default="eager",
        help="GPT-OSS attention backend",
    )
    parser.add_argument(
        "--experts",
        choices=["eager", "grouped", "cute", "fused", "fused-tiles"],
        help="GPT-OSS expert matrix multiplication backend",
    )
    parser.add_argument(
        "--checkpoint-layers",
        action="store_true",
        help="enable non-reentrant layer activation checkpointing for GPT-OSS",
    )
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
        "--lora-rank",
        type=int,
        help="adapter rank, 0 for full training (default 8 on presets, 0 on custom factories)",
    )
    parser.add_argument(
        "--lora-scope",
        choices=["all", "qv"],
        help="GPT-OSS adapter targets: all adapts Q/K/V/O and expert gate/up/down (default), qv adapts Q/V",
    )
    parser.add_argument(
        "--head-chunk-size",
        type=int,
        default=0,
        help="target rows per head chunk (0 uses full logits; eager chunks use checkpointing)",
    )
    parser.add_argument(
        "--head-backend",
        choices=["eager", "fused"],
        default="eager",
        help="GPT-OSS LoRA can fuse the chunked vocabulary loss and save its hidden-state gradients",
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
            dp=world_size if args.dp is None else args.dp,
            fsdp=args.fsdp,
            ep=args.ep,
            cp=args.cp,
        )
        args.parallelism.validate_runtime(world_size)
    except ValueError as error:
        parser.error(str(error))
    if (
        args.trace_mode != "operators" or args.trace_activities or args.trace_stacks
    ) and not args.trace_dir:
        parser.error("trace options require --trace-dir")
    if args.trace_stacks and args.trace_mode == "phases":
        parser.error("--trace-stacks requires --trace-mode operators")
    if args.trace_stacks and args.trace_activities == "cuda":
        parser.error("--trace-stacks requires CPU trace activity")
    if args.peak_tflops is not None and not (0 < args.peak_tflops < math.inf):
        parser.error("--peak-tflops must be positive and finite")
    if args.padded_batch_tokens is not None and not args.token_file:
        parser.error("--padded-batch-tokens requires a ragged --token-file")
    if args.pack_tokens is not None and (
        args.pack_tokens < 2
        or args.attention != "fa4"
        or not args.token_file
        or args.microbatch_size != 1
        or args.microbatches is not None
    ):
        parser.error(
            "--pack-tokens requires a cap >= 2, --attention fa4, a ragged --token-file and a token budget; omit --microbatches and use --microbatch-size 1"
        )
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
    if (
        args.attention != "eager" or args.checkpoint_layers or args.experts != "eager"
    ) and args.model not in GPT_OSS_PRESETS:
        parser.error(
            "nondefault attention/expert backends and --checkpoint-layers require a GPT-OSS preset"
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
    if args.lora_rank is None:
        args.lora_rank = 8 if args.model in MODEL_NAMES else 0
    try:
        args.lora_scope = resolve_lora_scope(
            args.model, args.lora_rank, args.lora_scope
        )
    except ValueError as error:
        parser.error(str(error))
    if args.fuse_dense and (args.model not in GPT_OSS_PRESETS or args.lora_rank < 1):
        parser.error("--fuse-dense requires a GPT-OSS LoRA preset")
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
    if args.expert_weights == "mxfp4" and args.experts in {"grouped", "cute"}:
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


def plan_token_batches(global_tokens, seq_len, microbatch_size, world_size, rank):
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
    layout, vocab_size, seed, device, pad_to_longest, pad_token_id=0
):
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


def make_batches(
    lengths, batch_size, vocab_size, seed, device, pad_to_longest, pad_token_id=0
):
    layout = [(length,) * batch_size for length in lengths]
    return materialize_batches(
        layout, vocab_size, seed, device, pad_to_longest, pad_token_id
    )


def summarize(rank_reports, input_tokens, world_size):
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


def summarize_mfu(rank_reports, averages):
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


def gpt_oss_expert_precision(model, backend, pretrained):
    banks = [layer.mlp.experts for layer in model.backbone.layers]
    packed = hasattr(banks[0], "logical_weight_elements")
    if packed:
        metadata = dict(banks[0].precision_metadata)
        metadata["weight_decode"] = (
            "inside_gemm_tile"
            if backend == "fused-tiles"
            else "temporary_bf16_projection"
        )
        logical_elements = sum(bank.logical_weight_elements for bank in banks)
        projection_tensors = (
            getattr(bank, name)
            for bank in banks
            for name in (
                "gate_up_proj_blocks",
                "gate_up_proj_scales",
                "down_proj_blocks",
                "down_proj_scales",
            )
        )
    else:
        projection_tensors = [
            w for bank in banks for w in (bank.gate_up_proj, bank.down_proj)
        ]
        logical_elements = sum(w.numel() for w in projection_tensors)
        dtype = str(projection_tensors[0].dtype).removeprefix("torch.")
        metadata = {
            "resident_format": dtype,
            "forward_arithmetic": dtype,
            "input_gradient_arithmetic": dtype,
            "projection_backend": backend,
        }
    metadata.update(
        router_weight_dtype=str(model.backbone.layers[0].mlp.router.weight.dtype),
        # The pinned GPT-OSS router passes its projection dtype to top-k softmax.
        router_score_dtype=str(model.backbone.layers[0].mlp.router.weight.dtype),
        checkpoint_format="mxfp4_e2m1_e8m0" if pretrained else None,
        logical_projection_elements=logical_elements,
        resident_projection_bytes=sum(
            w.numel() * w.element_size() for w in projection_tensors
        ),
        expert_projection_weight_gradients=not packed
        and banks[0].gate_up_proj.requires_grad,
        expert_adapter_parameters=sum(
            p.numel()
            for bank in banks
            if hasattr(bank, "expert_lora")
            for p in bank.expert_lora.parameters()
        ),
    )
    return metadata, logical_elements if packed else 0


def benchmark(args, device, rank, world_size):
    args.parallelism.validate_runtime(world_size)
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
            if args.pack_tokens is not None:
                if padded_tokens is None and args.global_batch_tokens is None:
                    raise ValueError(
                        "--pack-tokens requires an explicit global token budget or a manifest capacity"
                    )
            layout, widths, row_range = plan_ragged_batches(
                rows,
                global_tokens=args.global_batch_tokens,
                padded_tokens=padded_tokens,
                microbatches=microbatches,
                microbatch_size=args.microbatch_size,
                world_size=1 if args.pack_tokens else world_size,
                rank=0 if args.pack_tokens else rank,
                context=min(context, args.pack_tokens) if args.pack_tokens else context,
                pad_to_longest=args.pad_to_longest,
            )
            if args.pack_tokens:
                layout, packed_widths, row_range = pack_file_rows(
                    [doc[0] for doc in layout],
                    widths,
                    args.pack_tokens,
                    world_size,
                    rank,
                )
                widths = None
        else:
            if args.padded_batch_tokens is not None or args.pack_tokens:
                raise ValueError(
                    "--padded-batch-tokens and --pack-tokens require a ragged .npz file"
                )
            context = rows.shape[1]
            layout, row_range = plan_file_batches(
                rows.shape,
                args.global_batch_tokens,
                microbatches,
                args.microbatch_size,
                world_size,
                rank,
            )
    elif args.global_batch_tokens is None:
        layout = [(length,) * args.microbatch_size for length in args.seq_len]
    else:
        layout = plan_token_batches(
            args.global_batch_tokens,
            args.seq_len[0],
            args.microbatch_size,
            world_size,
            rank,
        )
    real_lengths = [length for microbatch in layout for length in microbatch]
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
        raise ValueError(
            f"GPT-OSS {args.attention} attention requires CUDA for attention sinks"
        )
    if args.attention == "fa4" and dtype != torch.bfloat16:
        raise ValueError("--attention fa4 requires BF16 model math")
    if args.fuse_dense and (device.type != "cuda" or dtype != torch.bfloat16):
        raise ValueError("--fuse-dense requires CUDA and BF16")
    if args.head_backend == "fused" and (
        device.type != "cuda" or dtype != torch.bfloat16
    ):
        raise ValueError("--head-backend fused requires CUDA and BF16")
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
        lora_rank=args.lora_rank,
        lora_scope=args.lora_scope,
        weights=args.weights,
        expert_weights=args.expert_weights,
    )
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
    if args.head_backend == "fused":
        if (
            not isinstance(model.lm_head, torch.nn.Linear)
            or model.lm_head.weight.requires_grad
        ):
            raise ValueError(
                "--head-backend fused requires a frozen linear output head"
            )
        model.lm_head.loom_head_backend = "fused"
    if (
        args.attention != "eager"
        or args.checkpoint_layers
        or args.experts != "eager"
        or args.fuse_dense
    ):
        from .models.gpt_oss import configure_gpt_oss_training

        configure_gpt_oss_training(
            model,
            attention=args.attention,
            checkpoint_layers=args.checkpoint_layers,
            experts=args.experts,
            **({"fuse_dense": True} if args.fuse_dense else {}),
        )
    max_seq_len = getattr(model, "max_seq_len", None)
    requested_context = max(args.seq_len) if args.seq_len else context
    if max_seq_len is not None and requested_context > max_seq_len:
        raise ValueError(f"{args.model} supports sequence lengths up to {max_seq_len}")
    if args.routing and not callable(getattr(model, "expert_row_counts", None)):
        raise ValueError(
            "--routing requires a model that implements expert_row_counts(input_ids)"
        )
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
        )
    else:
        batches = materialize_batches(
            layout,
            model.vocab_size,
            args.seed + rank + 1,
            device,
            args.pad_to_longest,
            pad_token_id=pad_token_id,
        )
    runner = model
    if world_size > 1:
        runner = DistributedDataParallel(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=getattr(model, "ddp_find_unused_parameters", False),
        )
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable, lr=args.lr, fused=device.type == "cuda", foreach=False
    )
    for _ in range(args.warmup):
        train_step(runner, optimizer, batches, head_chunk_size=args.head_chunk_size)
    if world_size > 1:
        dist.barrier()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    results = [
        asdict(
            train_step(runner, optimizer, batches, head_chunk_size=args.head_chunk_size)
        )
        for _ in range(args.steps)
    ]
    physical_tokens = sum(b.input_ids.numel() for b in batches)
    real_tokens = sum(real_lengths)
    local = {
        "rank": rank,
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
        else max(b.input_ids.shape[1] for b in batches),
        "sequences_per_step": len(real_lengths),
        "padding_tokens_per_step": physical_tokens - real_tokens,
    }
    if args.global_batch_tokens is not None or isinstance(rows, RaggedRows):
        physical_widths = (batch.input_ids.shape[1] for batch in batches)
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
    if rows is not None:
        local["source_row_range"] = row_range
    if packed_widths is not None:
        local["max_documents_per_pack"] = max(map(len, layout))
        local["max_physical_tokens_per_pack"] = max(map(sum, packed_widths))
    count = estimate_model_flops(model, real_lengths)
    local["useful_flops_per_step"] = asdict(count) if count is not None else None
    local["compute_peak"] = resolve_peak(local["device"], str(dtype), args.peak_tflops)
    if args.routing:
        counts = sum(
            model.expert_row_counts(b.input_ids, packed=b.packed)
            if b.packed is not None
            else model.expert_row_counts(b.input_ids)
            for b in batches
        )
        local["expert_rows_by_layer"] = counts.tolist()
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
            sequence_lengths=layout,
            path=args.trace_dir / filename,
        )
        local["trace"] = {
            "file": filename,
            "mode": args.trace_mode,
            "activities": activities.split(","),
            "with_stack": args.trace_stacks,
        }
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
    trainable_by_dtype = Counter()
    for p in trainable:
        trainable_by_dtype[str(p.dtype)] += p.numel()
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
        "parameters": sum(p.numel() for p in model.parameters()) + packed_elements,
        "trainable_by_dtype": trainable_by_dtype,
        "lora_rank": args.lora_rank,
        "lora_scope": args.lora_scope,
        "lora_targets": list(model.lora_targets) if args.lora_rank else [],
        "head_chunk_size": args.head_chunk_size,
        "head_backend": args.head_backend,
        "attention": args.attention if args.model in GPT_OSS_PRESETS else None,
        "experts": args.experts if args.model in GPT_OSS_PRESETS else None,
        "expert_weights": args.expert_weights,
        "expert_precision": expert_precision,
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
            report["pack_tokens"] = args.pack_tokens
            report["max_sequences_per_microbatch"] = max(
                r["max_documents_per_pack"] for r in ranks
            )
    if args.weights == "pretrained" and args.model == "gpt-oss-20b":
        from .models.gpt_oss_checkpoint import CHECKPOINT_ID, CHECKPOINT_REVISION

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


def main():
    args = parse_args()
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    device_type = (
        args.device
        if args.device != "auto"
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    device = (
        torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        if device_type == "cuda"
        else torch.device("cpu")
    )
    if world_size > 1:
        if device.type == "cuda":
            torch.cuda.set_device(device)
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        benchmark(args, device, dist.get_rank() if world_size > 1 else 0, world_size)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
