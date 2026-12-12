"""Measure or check the NVLink reachability required by the whole-layer CuTe MoK."""

import argparse
from dataclasses import replace
from datetime import timedelta
import json
import os
from pathlib import Path
from statistics import median

import torch
import torch.distributed as dist

from loom.hardware import resolve_peak
from loom.layers.moe_config import MoEActivation
from loom.kernels.persistent_moe import prepare
from loom.layers.moe import routed_moe, reduce_shared_lora_grads


def probe(device):
    """Use the same symmetric allocation and peer pointer access as CuTe MoK."""
    import torch.distributed._symmetric_memory as symm

    group = dist.group.WORLD
    symm.set_backend("NCCL")
    symm.enable_symm_mem_for_group(group.group_name)
    buf = symm.empty(1, device=device, dtype=torch.int32)
    handle = symm.rendezvous(buf, group.group_name)
    connected = [idx for idx, address in enumerate(handle.buffer_ptrs) if address]
    if len(connected) != dist.get_world_size():
        raise RuntimeError(
            f"rank {dist.get_rank()} reaches only NVLink peers {connected}"
        )
    buf.fill_(dist.get_rank())
    torch.cuda.synchronize()
    dist.barrier()
    peer = (dist.get_rank() + 1) % dist.get_world_size()
    observed = handle.get_buffer(peer, (1,), torch.int32).item()
    if observed != peer:
        raise RuntimeError(f"peer read {observed}, expected {peer}")
    dist.barrier()
    if dist.get_rank() == 0:
        print(
            f"All {len(connected)} NCCL symmetric peers addressable; ring reads passed.",
            flush=True,
        )


def run(opts, device):
    rank, world = dist.get_rank(), dist.get_world_size()
    E, h, i, k, r, t = 24, 4608, 2304, 8, opts.lora_rank, opts.tokens
    torch.cuda.synchronize()
    free_before_plan, _ = torch.cuda.mem_get_info()
    allocated_before_plan = torch.cuda.memory_allocated()
    plan = prepare(
        dist.group.WORLD,
        device,
        max_tokens_per_rank=t,
        num_local_experts=E,
        topk=k,
        hidden=h,
        intermediate=i,
        activation=MoEActivation.SOFTCAPPED_SWIGLU,
        precision=opts.precision,
    )
    torch.cuda.synchronize()
    plan_bytes = torch.tensor(
        [
            torch.cuda.memory_allocated() - allocated_before_plan,
            free_before_plan - torch.cuda.mem_get_info()[0],
        ],
        dtype=torch.int64,
        device=device,
    )
    dist.all_reduce(plan_bytes, op=dist.ReduceOp.MAX)
    torch.manual_seed(47 + rank)

    def sample(shape, scale=1.0, dtype=torch.bfloat16, train=False):
        return (torch.randn(shape, device=device, dtype=dtype) * scale).requires_grad_(
            train
        )

    x = sample((t, h), train=True)
    dy = torch.randn_like(x)
    scores, ids = torch.rand((t, E * world), device=device).topk(k)
    scores = (k * scores / scores.sum(1, keepdim=True)).requires_grad_()
    banks = [
        sample((E, 2 * i, h), h**-0.5, train=r == 0),
        sample((E, h, i), i**-0.5, train=r == 0),
    ]
    if opts.storage != "bf16":
        from loom.kernels.inkling_quant import InklingPackedWeight

        banks = [InklingPackedWeight.quantize(v.detach(), opts.storage) for v in banks]
    factors = None
    leaves = [x, scores]
    labels = ["output", "input_gradient", "router_gradient"]
    if r:
        gb, ub = [
            sample((E, i, r), 0.2 * r**-0.5, torch.float32, True) for _ in range(2)
        ]
        da = sample((E, r, i), i**-0.5, torch.float32, True)
        torch.manual_seed(567)
        ga, ua = [sample((r, h), h**-0.5, torch.float32, True) for _ in range(2)]
        db = sample((h, r), 0.2 * r**-0.5, torch.float32, True)
        factors = (ga, gb, ua, ub, da, db)
        leaves.extend(factors)
        labels.extend(("gate_A", "gate_B", "up_A", "up_B", "down_A", "down_B"))
    elif opts.storage == "bf16":
        leaves.extend(banks)
        labels.extend(("gate_up_weight", "down_weight"))

    common = dict(
        group=dist.group.WORLD, lora=factors, activation=MoEActivation.SOFTCAPPED_SWIGLU
    )
    calls = {
        "reference": lambda: routed_moe(
            x, ids, scores, *banks, backend="torch", **common
        )
    }
    cases = {}
    for fwd_sms, bwd_sms in opts.comm_sms:
        name = f"cutemok-{fwd_sms}x{bwd_sms}"
        variant = replace(
            plan,
            config=replace(
                plan.config, fwd_num_comm_sms=fwd_sms, bwd_num_comm_sms=bwd_sms
            ),
        )
        calls[name] = lambda variant=variant: routed_moe(
            x,
            ids,
            scores,
            *banks,
            backend="persistent",
            persistent_plan=variant,
            **common,
        )
        cases[name] = dict(
            provider="nvidia_cutemok",
            math=opts.precision,
            adapters="merged",
            forward_comm_sms=fwd_sms,
            backward_comm_sms=bwd_sms,
        )
    if opts.compare_loom:
        loom_banks = banks
        base_schedule = "adapter" if r else "base"
        math = "bf16"
        if opts.precision == "mxfp8":
            from loom.kernels.blockscaled_moe import (
                NativeMXFP8Weight,
                NativeNVFP4Weight,
            )

            bank_type = (
                NativeNVFP4Weight if opts.storage == "nvfp4" else NativeMXFP8Weight
            )
            loom_banks = [bank_type.prepare(w) for w in banks]
            base_schedule = "base"
            math = "nvfp4_forward_mxfp8_dgrad" if opts.storage == "nvfp4" else "mxfp8"
        stream = torch.cuda.Stream(device=device)
        for schedule in opts.loom_schedules:
            name = f"loom-{schedule}"
            options = dict(
                tile_m=256, tile_n=256, cluster_m=2, cluster_n=1, schedule=base_schedule
            )
            calls[name] = lambda schedule=schedule, options=options: routed_moe(
                x,
                ids,
                scores,
                *loom_banks,
                backend="cute",
                schedule=schedule,
                projection_stream=stream,
                kernel_options=options,
                **common,
            )
            cases[name] = dict(
                provider="loom_quack", math=math, adapters="unmerged", schedule=schedule
            )

    chunk_counts = sorted(
        set(opts.loom_chunks) | {c for c in opts.merged_chunks if c > 1}
    )
    if chunk_counts:
        from loom.layers import moe_chunks

        pool = moe_chunks.prepare(dist.group.WORLD, max(chunk_counts), device)
        chunk_plans = {count: pool[:count] for count in chunk_counts}
    if opts.loom_chunks:
        for count in opts.loom_chunks:
            cp = chunk_plans[count]
            name = f"loom-chunks-{count}"
            chunk_options = dict(
                tile_m=256, tile_n=256, cluster_m=2, cluster_n=1, schedule=base_schedule
            )
            calls[name] = lambda cp=cp, chunk_options=chunk_options: moe_chunks.run(
                x,
                ids,
                scores,
                *loom_banks,
                plan=cp,
                backend="cute",
                schedule="serial",
                kernel_options=chunk_options,
                lora=factors,
                activation=MoEActivation.SOFTCAPPED_SWIGLU,
            )
            cases[name] = dict(
                provider="loom_quack", math=math, adapters="unmerged", chunks=count
            )
    if opts.merged_chunks:
        from loom.kernels.merged_moe import prepare_merged

        prep_stream = torch.cuda.Stream(device)

        def merged_step(count):
            local = prepare_merged(
                *banks, factors=factors, precision=opts.precision, stream=prep_stream
            )
            options = dict(
                backend="cute",
                lora=None,
                local_mlp=local,
                activation=MoEActivation.SOFTCAPPED_SWIGLU,
            )
            if count == 1:
                return routed_moe(
                    x, ids, scores, *banks, group=dist.group.WORLD, **options
                )
            return moe_chunks.run(
                x, ids, scores, *banks, plan=chunk_plans[count], **options
            )

        for count in opts.merged_chunks:
            name = f"loom-merged-{count}"
            calls[name] = lambda count=count: merged_step(count)
            cases[name] = dict(
                provider="loom_quack",
                math=opts.precision,
                adapters="merged_sparse_factor_grad",
                chunks=count,
            )

    def step(name):
        for leaf in leaves:
            leaf.grad = None
        dist.barrier()
        torch.cuda.synchronize()
        start_bytes = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        start, middle, end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        start.record()
        y = calls[name]()
        middle.record()
        y.backward(dy)
        if factors:
            reduce_shared_lora_grads(factors, group=dist.group.WORLD)
        end.record()
        end.synchronize()
        times = torch.tensor(
            [
                start.elapsed_time(middle),
                middle.elapsed_time(end),
                start.elapsed_time(end),
            ],
            device=device,
        )
        peak = torch.cuda.max_memory_allocated()
        memory = torch.tensor(
            [start_bytes, peak, peak - start_bytes, torch.cuda.max_memory_reserved()],
            dtype=torch.int64,
            device=device,
        )
        dist.all_reduce(times, op=dist.ReduceOp.MAX)
        dist.all_reduce(memory, op=dist.ReduceOp.MAX)
        return y.detach(), times.tolist(), memory.tolist()

    def snapshot(name):
        y, _, _ = step(name)
        return [y, *(v.grad.detach().clone() for v in leaves)]

    def relative(result, reference):
        errors = torch.stack(
            [
                (a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)
                for a, b in zip(result, reference, strict=True)
            ]
        )
        dist.all_reduce(errors, op=dist.ReduceOp.MAX)
        return dict(zip(labels, errors.tolist(), strict=True))

    ref = snapshot("reference")
    mok_ref = None
    for name, row in cases.items():
        if not rank:
            print(f"Checking outputs and gradients for {name}", flush=True)
        result = snapshot(name)
        errors = relative(result, ref)
        if not all(
            v <= (0.035 if opts.precision == "bf16" else 0.3) for v in errors.values()
        ):
            raise RuntimeError(f"{name} mismatch vs unmerged BF16 native: {errors}")
        row["rel_l2_vs_unmerged_native"] = errors
        if mok_ref is None:
            mok_ref = result
        if row["provider"] != "nvidia_cutemok":
            row["rel_l2_vs_cutemok"] = relative(result, mok_ref)
        row["samples"], row["memory_bytes"] = [], []
    del ref, result, mok_ref
    names = list(cases)
    orders = []
    for iteration in range(opts.warmup + opts.steps):
        shift = iteration % len(names)
        order = names[shift:] + names[:shift]
        if iteration >= opts.warmup:
            orders.append(order)
        for name in order:
            output, timing, memory = step(name)
            del output
            if iteration >= opts.warmup:
                cases[name]["samples"].append(timing)
                cases[name]["memory_bytes"].append(memory)
    for name, row in cases.items():
        f, b, total = map(median, zip(*row["samples"], strict=True))
        row.update(forward_ms=f, backward_ms=b, median_total_ms=total)
        memory_summary = map(max, zip(*row.pop("memory_bytes"), strict=True))
        row["memory_bytes"] = dict(
            zip(
                (
                    "start_allocated",
                    "peak_allocated",
                    "peak_increment",
                    "peak_reserved",
                ),
                memory_summary,
                strict=True,
            )
        )
    configs = [v for v in cases.values() if v["provider"] == "nvidia_cutemok"]
    best_name = min(
        (n for n in names if cases[n]["provider"] == "nvidia_cutemok"),
        key=lambda n: cases[n]["median_total_ms"],
    )
    best = cases[best_name]
    trace_name = opts.trace_provider or best_name
    if trace_name not in calls:
        raise ValueError(
            f"unknown trace provider {trace_name!r}; choose one of {names}"
        )
    for name, row in cases.items():
        row["time_ratio_to_best_cutemok"] = {
            key: row[key] / best[key]
            for key in ("forward_ms", "backward_ms", "median_total_ms")
        }
        # Each round exercises all providers. Also report the median paired
        # ratio, which is less sensitive to between-round clock drift.
        ratios = [
            [a / b for a, b in zip(current, baseline, strict=True)]
            for current, baseline in zip(row["samples"], best["samples"], strict=True)
        ]
        row["median_paired_time_ratio"] = dict(
            zip(
                ("forward", "backward", "total"),
                map(median, zip(*ratios, strict=True)),
                strict=True,
            )
        )
    rows = best["samples"]
    if opts.trace and rank == 0:
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as prof:
            step(trace_name)
        prof.export_chrome_trace(str(opts.trace))
    elif opts.trace:
        step(trace_name)
    f, b, total = map(median, zip(*rows, strict=True))
    per_rank = (
        resolve_peak(torch.cuda.get_device_name(), "bf16")["tflops_per_gpu"] * 1e12
    )
    base = 6 * t * k * h * i
    # Logical training FLOPs. The merged backend additionally computes dense
    # dW and merges factors; neither is charged as useful adapter training work.
    adapter = 4 * t * h * r + t * k * r * (6 * i + 2 * h)
    forward_flops = base + adapter
    backward_flops = (base + 2 * adapter) if r or opts.storage != "bf16" else 2 * base
    for row in cases.values():
        row["forward_bf16_mfu_pct"] = (
            100 * forward_flops / (per_rank * row["forward_ms"] * 1e-3)
        )
        row["backward_bf16_mfu_pct"] = (
            100 * backward_flops / (per_rank * row["backward_ms"] * 1e-3)
        )
        row["combined_bf16_mfu_pct"] = (
            100
            * (forward_flops + backward_flops)
            / (per_rank * row["median_total_ms"] * 1e-3)
        )
    return dict(
        gpu=torch.cuda.get_device_name(),
        ep=world,
        local_experts=E,
        topk=k,
        hidden=h,
        intermediate=i,
        tokens_per_rank=t,
        precision=opts.precision,
        storage=opts.storage,
        lora_rank=r,
        merged=bool(r),
        samples=rows,
        forward_ms=f,
        backward_ms=b,
        total_ms=total,
        bf16_peak_per_gpu=per_rank,
        forward_flops_per_rank=forward_flops,
        backward_flops_per_rank=backward_flops,
        forward_bf16_mfu_pct=100 * forward_flops / (f * 1e-3 * per_rank),
        backward_bf16_mfu_pct=100 * backward_flops / (b * 1e-3 * per_rank),
        combined_bf16_mfu_pct=100
        * (forward_flops + backward_flops)
        / (total * 1e-3 * per_rank),
        rel_l2_vs_unmerged_native=best["rel_l2_vs_unmerged_native"],
        forward_comm_sms=best["forward_comm_sms"],
        backward_comm_sms=best["backward_comm_sms"],
        comm_sms_sweep=configs,
        providers=cases,
        measured_order=orders,
        trace_provider=trace_name if opts.trace else None,
        warmup=opts.warmup,
        plan_residency_bytes=dict(
            zip(("torch_allocated", "device_used"), plan_bytes.tolist(), strict=True)
        ),
        memory_note="Peak increment is active PyTorch bytes above each step's baseline. Both providers share the fixture and the resident CuTe MoK plan; external NCCL allocations are excluded from PyTorch peaks.",
        input="Seeded synthetic hidden states and independent top-k routes; positive normalized scores and nonzero FP32 adapter factors.",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace", type=Path)
    parser.add_argument(
        "--trace-provider", help="Provider to trace after the timed comparison"
    )
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument("--precision", choices=("bf16", "mxfp8"), default="bf16")
    parser.add_argument(
        "--storage", choices=("bf16", "nvfp4", "mxfp8"), default="nvfp4"
    )

    def parse_sms(value):
        try:
            f, b = map(int, value.lower().split("x"))
        except ValueError:
            raise argparse.ArgumentTypeError(
                "expected forward_x_backward SM counts, e.g. 40x28"
            ) from None
        if min(f, b) <= 0 or max(f, b) >= 152 or f % 2 or b % 2:
            raise argparse.ArgumentTypeError(
                "expected two even positive GB200 communication SM counts below 152"
            )
        return f, b

    parser.add_argument(
        "--compare-loom",
        action="store_true",
        help="Interleave Loom with NVIDIA CuTe MoK using the same inputs, upstream gradient and weights",
    )
    parser.add_argument(
        "--loom-schedules",
        choices=("serial", "pipeline", "packed", "overlap"),
        nargs="+",
        default=["serial", "pipeline"],
    )
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--loom-chunks", nargs="+", type=int, default=[])
    parser.add_argument("--comm-sms", type=parse_sms, nargs="+", default=[(40, 28)])
    parser.add_argument("--merged-chunks", type=int, nargs="+", default=[])
    parser.add_argument("--probe-only", action="store_true")
    args = parser.parse_args()
    if args.steps < 1 or args.lora_rank < 0 or args.tokens < 512 or args.tokens % 256:
        parser.error("require steps >=1, rank >=0, and tokens >=512 divisible by 256")
    if args.merged_chunks and (min(args.merged_chunks) < 1 or not args.lora_rank):
        parser.error("merged comparisons require trainable LoRA and at least one chunk")
    if args.loom_chunks and (not args.compare_loom or min(args.loom_chunks) < 2):
        parser.error(
            "chunk comparisons require --compare-loom and a minimum of two chunks"
        )
    if args.warmup < 0 or (
        args.compare_loom and args.lora_rank == 0 and "pipeline" in args.loom_schedules
    ):
        parser.error("warmup must be nonnegative; pipeline needs LoRA")
    if args.compare_loom and args.precision == "mxfp8" and args.storage == "bf16":
        parser.error("native Loom block-scaled math needs an NVFP4 or MXFP8 bank")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(seconds=120))
    try:
        if dist.get_world_size() > 1:
            probe(device)
        report = (
            dict(
                ep=dist.get_world_size(),
                gpu=torch.cuda.get_device_name(),
                peer_read=True,
            )
            if args.probe_only
            else run(args, device)
        )
        if not dist.get_rank():
            report["fabric_host_peers"] = os.getenv("LOOM_FABRIC_PEERS")
            args.output.write_text(json.dumps(report, indent=2))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
