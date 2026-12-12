"""Time one complete expert-parallel gated MoE layer, including collectives."""

import argparse
import json
import os
from pathlib import Path
from statistics import median

import torch
import torch.distributed as dist

from loom.hardware import resolve_peak
from loom.layers.moe import routed_moe, reduce_shared_lora_grads


def layer_bench(args):
    from loom.kernels.torch_moe import torch_mlp as native_layer

    world, rank = dist.get_world_size(), dist.get_rank()
    if args.experts % world:
        raise ValueError("the global experts must divide evenly across EP ranks")
    experts, h, i, k, r, t = (
        args.experts // world,
        args.hidden,
        args.intermediate,
        args.top_k,
        args.lora_rank,
        args.tokens_per_rank,
    )

    def sample(shape, scale=1.0, dtype=torch.bfloat16, grad=False):
        return (
            torch.randn(shape, device="cuda", dtype=dtype)
            .mul_(scale)
            .requires_grad_(grad)
        )

    torch.manual_seed(4711 + rank)
    x = sample((t, h), grad=True)
    upstream = sample((t, h))
    logits = sample((t, args.experts), dtype=torch.float32)
    ids = logits.topk(k).indices
    selected = logits.gather(1, ids)
    if args.routing_weights == "scaled-sigmoid":
        selected = selected.sigmoid()
        scores = k * selected / selected.sum(1, keepdim=True)
    else:
        scores = selected.softmax(dim=1)
    scores.requires_grad_()
    training_mx = args.train_base and args.storage == "mxfp8"
    bank_dtype = torch.float32 if training_mx else torch.bfloat16
    banks = [
        sample((experts, 2 * i, h), h**-0.5, bank_dtype, grad=args.train_base),
        sample((experts, h, i), i**-0.5, bank_dtype, grad=args.train_base),
    ]
    if args.storage != "bf16" and not training_mx:
        from loom.kernels.inkling_quant import InklingPackedWeight

        banks = [InklingPackedWeight.quantize(w, args.storage) for w in banks]
    bg, bd = (
        sample((experts, dim), 0.0625) if args.expert_bias else None
        for dim in (2 * i, h)
    )
    lora = None
    if r:
        kw = dict(dtype=torch.float32, grad=True)
        gb, ub = (sample((experts, i, r), r**-0.5, **kw) for _ in range(2))
        da = sample((experts, r, i), i**-0.5, **kw)
        torch.manual_seed(77)
        ga, ua = (sample((r, h), h**-0.5, **kw) for _ in range(2))
        db = sample((h, r), r**-0.5, **kw)
        lora = (ga, gb, ua, ub, da, db)
    leaves = [x, scores, *(banks if args.train_base else ()), *(lora or ())]
    stream = torch.cuda.Stream()
    providers = args.providers.split(",")
    if not r and "adapter" in providers:
        raise ValueError("the adapter epilogue requires a positive LoRA rank")
    schedules = args.schedules.split(",") if r else ["serial"]
    allowed = {
        "native",
        "cute",
        "adapter",
        "blockscaled",
        "peer",
        "peer-blockscaled",
        "chunks",
        "chunks-blockscaled",
    }
    if not set(providers) <= allowed:
        raise ValueError(f"providers must be drawn from {sorted(allowed)}")
    chunk_plan = None
    if any(p.startswith("chunks") for p in providers):
        from loom.layers import moe_chunks

        chunk_plan = moe_chunks.prepare(dist.group.WORLD, args.ep_chunks, x.device)
    peer_plan = None
    if any(p in ("peer", "peer-blockscaled") for p in providers):
        from loom.kernels.nvlink_moe import prepare_peer_plan

        peer_plan = prepare_peer_plan(
            dist.group.WORLD,
            x.device,
            max_rows=t * k * 5 // 4 + 1024,
            max_width=h + 2 * r,
            max_slots=t * k,
        )
    native_banks = None
    if training_mx:
        from loom.kernels.mxfp8_training import MXFP8TrainingWeight

        native_banks = [MXFP8TrainingWeight(master) for master in banks]
    elif any(p.endswith("blockscaled") for p in providers):
        from loom.kernels.blockscaled_moe import NativeMXFP8Weight, NativeNVFP4Weight

        if args.storage == "bf16":
            raise ValueError("blockscaled requires nvfp4 or mxfp8 storage")
        weight_type = (
            NativeNVFP4Weight if args.storage == "nvfp4" else NativeMXFP8Weight
        )
        native_banks = [weight_type.prepare(w) for w in banks]
    variants = [
        (p, s)
        for p in providers
        for s in schedules
        if (
            s != "pipeline"
            or p in ("adapter", "blockscaled", "chunks", "chunks-blockscaled")
        )
        and (not p.startswith("peer") or s == "serial")
    ]
    if not variants:
        raise ValueError("no supported provider and schedule combinations selected")
    tile = dict(
        zip(("tile_m", "tile_n", "cluster_m", "cluster_n"), args.tile, strict=True)
    )

    def bf16_from_masters(rows, ends, w13, w2, **options):
        from loom.kernels.cute_moe import routed_mlp

        # Charge both reference-weight casts to the same forward as native MXFP8.
        return routed_mlp(rows, ends, w13.to(rows.dtype), w2.to(rows.dtype), **options)

    def run(provider, schedule, timings, wire=None):
        for tensor in leaves:
            tensor.grad = None
        dist.barrier()
        events = {} if timings else None
        if provider.startswith("chunks"):
            layer, routing_args = moe_chunks.run, {"plan": chunk_plan}
        else:
            layer, routing_args = (
                routed_moe,
                {
                    "group": dist.group.WORLD,
                    "projection_stream": stream,
                    "peer_plan": peer_plan if provider.startswith("peer") else None,
                },
            )
        local_mlp = native_layer if provider == "native" else None
        if training_mx and local_mlp is None and not provider.endswith("blockscaled"):
            local_mlp = bf16_from_masters
        forward = layer(
            x,
            ids,
            scores,
            *(native_banks if provider.endswith("blockscaled") else banks),
            activation=args.activation,
            gate_up_bias=bg,
            down_bias=bd,
            **routing_args,
            lora=lora,
            schedule=schedule,
            wire_dtype=args.wire_dtype if wire is None else wire,
            local_mlp=local_mlp,
            kernel_options={
                **tile,
                "schedule": "adapter"
                if provider in ("adapter", "peer", "chunks") and r
                else "base",
            }
            if provider != "native"
            else None,
            events=events,
        )
        if timings:
            events["forward"] = torch.cuda.Event(enable_timing=True)
            events["forward"].record()
        forward.backward(upstream)
        if r:
            reduce_shared_lora_grads(lora, dist.group.WORLD)
        if timings:
            events["backward"] = torch.cuda.Event(enable_timing=True)
            events["backward"].record()
        torch.cuda.synchronize()
        return forward.detach(), events

    def snapshot(output):
        return (output, *(v.grad.detach().clone() for v in leaves))

    labels = [
        "output",
        "dx",
        "dscores",
        *(["dgate_up", "ddown"] if args.train_base else []),
        *(["dgate_A", "dgate_B", "dup_A", "dup_B", "ddown_A", "ddown_B"] if r else []),
    ]

    def relative_errors(result, reference):
        errors = torch.stack(
            [
                (a.float() - b.float()).norm() / b.float().norm().clamp_min(1.0e-12)
                for a, b in zip(result, reference, strict=True)
            ]
        )
        dist.all_reduce(errors, op=dist.ReduceOp.MAX)
        if not torch.isfinite(errors).all():
            raise RuntimeError(
                "nonfinite output or gradient in distributed precision check"
            )
        return dict(zip(labels, errors.tolist(), strict=True))

    bf16_reference = snapshot(run("native", "serial", False, wire="bf16")[0])
    checks, precision_drift = {}, {}
    # Packed FP8 uses a common row scale for the concatenated X and A payload.
    # Each other schedule exchanges A separately. Compare like precision policies.
    for p, s in variants:
        ref_provider = "blockscaled" if p.endswith("blockscaled") else "native"
        ref_schedule = (
            "packed" if args.wire_dtype == "fp8" and s == "packed" else "serial"
        )
        use_bf16_ref = ref_provider == "native" and args.wire_dtype == "bf16"
        ref = (
            bf16_reference
            if use_bf16_ref
            else snapshot(run(ref_provider, ref_schedule, False)[0])
        )
        result = snapshot(run(p, s, False)[0])
        checks[p, s] = relative_errors(result, ref)
        precision_drift[p, s] = (
            checks[p, s] if use_bf16_ref else relative_errors(result, bf16_reference)
        )
        if max(checks[p, s].values()) > 0.035:
            raise RuntimeError(
                f"{p}/{s} failed same-precision distributed parity: {checks[p, s]}"
            )
        del result, ref
    del bf16_reference
    measurements = {pair: [] for pair in variants}
    for step in range(args.warmup + args.steps):
        for p, s in variants[step % len(variants) :] + variants[: step % len(variants)]:
            _, events = run(p, s, True)
            origin = events["start"]
            ms = {n: origin.elapsed_time(event) for n, event in events.items()}
            # A and dispatch are event envelopes on their submitting streams.
            # NCCL kernels can occupy a smaller portion of the dispatch interval.
            overlap = max(
                0.0,
                min(ms.get("A_end", 0.0), ms.get("dispatch_end", 0.0))
                - max(ms.get("A_start", 0.0), ms.get("dispatch_start", 0.0)),
            )
            intervals = torch.tensor(
                [
                    ms["forward"],
                    ms["backward"] - ms["forward"],
                    ms["backward"],
                    overlap,
                    ms.get("A_end", 0.0) - ms.get("A_start", 0.0),
                ],
                device="cuda",
            )
            dist.all_reduce(intervals, op=dist.ReduceOp.MAX)
            if step >= args.warmup:
                measurements[p, s].append(intervals.tolist())
    if args.trace_output:
        # Profile the last selected variant, outside the timed samples.
        p, s = variants[-1]
        if rank == 0:
            activities = [torch.profiler.ProfilerActivity.CUDA]
            if args.trace_activities == "cpu,cuda":
                activities.append(torch.profiler.ProfilerActivity.CPU)
            options = {}
            if args.trace_stacks:
                options["experimental_config"] = torch.profiler._ExperimentalConfig(
                    verbose=True
                )
            with torch.profiler.profile(
                activities=activities, with_stack=args.trace_stacks, **options
            ) as profile:
                run(p, s, False)
            profile.export_chrome_trace(str(args.trace_output))
        else:
            run(p, s, False)
    # All useful linear FLOPs, excluding routing/reductions/softcaps. The shared gate
    # and up A execute on original source tokens. Other factors use routed rows.
    base = 6 * t * k * h * i
    adapters = 4 * t * h * r + t * k * r * (6 * i + 2 * h)
    forward_flops = world * (base + adapters)
    backward_flops = world * ((1 + int(args.train_base)) * base + 2 * adapters)
    peak = (
        resolve_peak(torch.cuda.get_device_name(), "bf16")["tflops_per_gpu"]
        * 1.0e12
        * world
    )
    rows = []
    for (p, s), samples in measurements.items():
        f, b, total, overlap, a = map(median, zip(*samples, strict=True))
        rows.append(
            dict(
                provider=p,
                schedule=s,
                math=(
                    (
                        "mxfp8 forward, dX and dW"
                        if training_mx
                        else f"{args.storage} forward, mxfp8 dX"
                    )
                    if p.endswith("blockscaled")
                    else "bf16"
                ),
                parity_reference=(
                    "blockscaled serial"
                    if p.endswith("blockscaled")
                    else "torch BF16 GEMMs"
                )
                + " with matching transport policy",
                vs_bf16_compute_and_wire_rel_l2=precision_drift[p, s],
                forward_ms=f,
                backward_ms=b,
                total_ms=total,
                forward_bf16_mfu_pct=100 * forward_flops / (peak * f * 1e-3),
                backward_bf16_mfu_pct=100 * backward_flops / (peak * b * 1e-3),
                combined_bf16_mfu_pct=100
                * (forward_flops + backward_flops)
                / (peak * total * 1e-3),
                a_dispatch_event_overlap_ms=overlap,
                source_a_ms=a,
                max_rank_rel_l2=checks[p, s],
                samples=samples,
            )
        )
    return dict(
        activation=args.activation,
        routing_weights=args.routing_weights,
        expert_bias=args.expert_bias,
        gpu=torch.cuda.get_device_name(),
        ep=world,
        local_experts=experts,
        hidden=h,
        intermediate=i,
        top_k=k,
        train_base=args.train_base,
        master_dtype="float32"
        if training_mx
        else "bfloat16"
        if args.train_base
        else None,
        lora_rank=r,
        storage=args.storage,
        wire_dtype=args.wire_dtype,
        source_tokens_per_rank=t,
        input="seeded synthetic activations, independent uniform top-k expert IDs",
        tile=args.tile,
        forward_flops=forward_flops,
        backward_flops=backward_flops,
        bf16_peak_per_gpu=peak / world,
        warmup=args.warmup,
        samples=args.steps,
        results=rows,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--activation",
        choices=("swiglu", "gpt_oss", "softcapped_swiglu"),
        default="softcapped_swiglu",
    )
    parser.add_argument("--hidden", type=int, default=4608)
    parser.add_argument("--intermediate", type=int, default=2304)
    parser.add_argument("--experts", type=int, default=384)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument(
        "--routing-weights",
        choices=("scaled-sigmoid", "softmax"),
        default="scaled-sigmoid",
    )
    parser.add_argument("--train-base", action="store_true")
    parser.add_argument("--expert-bias", action="store_true")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--trace-output", type=Path)
    parser.add_argument(
        "--trace-activities", choices=["cuda", "cpu,cuda"], default="cpu,cuda"
    )
    parser.add_argument("--trace-stacks", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokens-per-rank", type=int, default=2048)
    parser.add_argument("--ep-chunks", type=int, default=2)
    parser.add_argument("--providers", default="native,cute")
    parser.add_argument("--schedules", default="serial,overlap,packed")
    parser.add_argument("--tile", type=int, nargs=4, default=[256, 256, 2, 1])
    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument("--storage", choices=["bf16", "nvfp4", "mxfp8"], default="bf16")
    parser.add_argument("--wire-dtype", choices=["bf16", "fp8"], default="bf16")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--steps", type=int, default=5)
    args = parser.parse_args()
    if args.train_base and args.storage == "nvfp4":
        parser.error("full training requires BF16 or MXFP8 base weights")
    if args.trace_stacks and args.trace_activities == "cuda":
        parser.error("tracebacks require CPU activity")
    if (
        args.steps < 1
        or args.warmup < 0
        or args.tokens_per_rank < 1
        or args.lora_rank < 0
        or min(args.hidden, args.intermediate, args.experts, args.top_k) < 1
        or args.top_k > args.experts
    ):
        parser.error("invalid benchmark sizes")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(
        "nccl", device_id=torch.device("cuda", torch.cuda.current_device())
    )
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        if args.probe:
            source = torch.arange(world, device="cuda") + rank * world
            dest = torch.empty_like(source)
            dist.all_to_all_single(dest, source)
            torch.testing.assert_close(
                dest, torch.arange(world, device="cuda") * world + rank
            )
            report = dict(
                ep=world, gpu=torch.cuda.get_device_name(), all_to_all_verified=True
            )
        else:
            report = layer_bench(args)
        if rank == 0:
            args.output.write_text(json.dumps(report, indent=2))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
