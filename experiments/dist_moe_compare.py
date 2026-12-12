"""Compare Meta Dist-MoE and Loom on identical rank-local inputs with real NCCL peers.

Both run a complete BF16 routed layer and produce dX, dScores, dW13 and dW2.
The caller supplies route IDs and scores. With --lora-rank, both decode frozen NVFP4 weights and train six shared-outer adapter factors.
"""

import argparse
from contextlib import nullcontext
import gzip
import importlib.metadata
import json
import os
from pathlib import Path
import statistics

import torch
import torch.distributed as dist
from loom.layers.moe import routed_moe

ACTIVATIONS = {
    "swiglu": "swiglu",
    "gpt_oss": "swiglu_clamped",
    "softcapped_swiglu": "situ_glu",
}


GRAPH_CHUNKS = {"merged_graph2", "merged_graph3"}
SCATTER = {"scatter", "scatter_dX"}
GRAPHABLE = GRAPH_CHUNKS | {"dist_moe", "peergraph"} | SCATTER
PROVIDERS = GRAPHABLE | {"cute", "torch", "owner", "merged_chunk2"}


def rank_times(start, midpoint, end, device):
    sample = torch.tensor(
        [
            start.elapsed_time(midpoint),
            midpoint.elapsed_time(end),
            start.elapsed_time(end),
        ],
        device=device,
    )
    dist.all_reduce(sample, op=dist.ReduceOp.MAX)
    return sample.tolist()


def summarize(samples, flops):
    medians = [statistics.median(v) for v in zip(*samples, strict=True)]
    return {
        "samples_ms_max_rank": samples,
        "median_ms": dict(
            zip(("forward", "backward", "combined"), medians, strict=True)
        ),
        "dense_bf16_equivalent_mfu_percent": 100 * flops / (medians[2] * 1e-3 * 2.5e15),
    }


def relative(got, ref):
    totals = torch.zeros(2, device=got.device, dtype=torch.float64)
    for a, b in zip(
        got.flatten().split(1 << 21), ref.flatten().split(1 << 21), strict=True
    ):
        af, bf = a.float(), b.float()
        totals += torch.stack(((af - bf).square().sum(), bf.square().sum()))
    return (totals[0] / totals[1].clamp_min(1e-30)).sqrt()


def capture_trace(args, name, graph, step):
    """Profile exactly one extra distributed step, exporting rank zero's lanes."""
    rank = dist.get_rank()
    activities = [torch.profiler.ProfilerActivity.CUDA]
    if args.trace_activities == "cpu,cuda":
        activities.append(torch.profiler.ProfilerActivity.CPU)
    options = {}
    if args.trace_stacks:
        options["experimental_config"] = torch.profiler._ExperimentalConfig(
            verbose=True
        )
    profile = (
        torch.profiler.profile(
            activities=activities, with_stack=args.trace_stacks, **options
        )
        if rank == 0
        else nullcontext()
    )
    mode = "cuda_graph_replay" if graph is not None else "eager"
    with profile:
        dist.barrier()
        torch.cuda.synchronize()
        with torch.profiler.record_function(f"loom.{name}.{mode}.forward_backward"):
            if graph is not None:
                graph.replay()
            else:
                step(name)
            torch.cuda.synchronize()
    result = None
    if rank == 0:
        args.trace_output.parent.mkdir(parents=True, exist_ok=True)
        profile.export_chrome_trace(str(args.trace_output))
        opener = gzip.open if args.trace_output.suffix == ".gz" else open
        with opener(args.trace_output, "rt") as stream:
            events = json.load(stream)["traceEvents"]
        kernels = [e for e in events if e.get("cat") == "kernel" and e.get("ph") == "X"]
        if not any("nccl" not in e["name"].lower() for e in kernels):
            raise RuntimeError(f"trace for {name} contains no model CUDA kernel events")
        result = dict(
            provider=name,
            mode=mode,
            rank=0,
            activities=args.trace_activities,
            with_stack=args.trace_stacks,
            cuda_kernel_events=len(kernels),
        )
    dist.barrier()
    return result


def run(args):
    import dist_moe

    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    world, rank = dist.get_world_size(), dist.get_rank()
    group = dist.group.WORLD
    e, t, h, i, k = (
        args.experts,
        args.tokens,
        args.hidden,
        args.intermediate,
        args.top_k,
    )
    if min(e, t, h, i, k) < 1 or e % world or k > e:
        raise ValueError(
            "expected positive sizes, experts divisible by ranks, and top_k <= experts"
        )
    torch.manual_seed(547 + rank)

    def noise(shape, std=1):
        return (
            torch.randn(shape, dtype=torch.bfloat16, device=device) * std
        ).requires_grad_()

    x = noise((t, h))
    dy = torch.randn_like(x)
    w_dist = noise((e // world, 2 * i, h), h**-0.5)
    w_loom = (
        w_dist.detach()
        .reshape(e // world, 2, i, h)
        .transpose(1, 2)
        .contiguous()
        .view_as(w_dist)
        .requires_grad_()
    )
    down = noise((e // world, h, i), i**-0.5)
    ids = (
        (torch.arange(t, device=device)[:, None] + rank * t) * k
        + torch.arange(k, device=device)
    ) % e
    if args.routing == "spread":
        from math import gcd

        stride = max(1, e // k)
        while gcd(stride, e) != 1:
            stride += 1
        ids = ids.mul_(stride).remainder_(e)
    elif args.routing == "random":
        if args.lora_rank:
            selected, ids = torch.randn(t, e, device=device).topk(k)
        else:
            ids = torch.rand(t, e, device=device).topk(k, sorted=False).indices
    owners = ids // (e // world)
    counts = torch.bincount(owners.flatten(), minlength=world)
    dist.all_reduce(counts)
    max_received = int(counts.max().item())
    capacity = max_received / (t * k)
    ordered = owners.sort(dim=1).values
    distinct = 1 + (ordered[:, 1:] != ordered[:, :-1]).sum(dim=1)
    avg_owners = distinct.float().mean()
    dist.all_reduce(avg_owners)
    avg_owners = float(avg_owners) / world
    del owners, ordered, distinct
    if args.lora_rank:
        if args.routing != "random":
            selected = torch.randn(t, k, device=device)
        selected = selected.sigmoid()
        score = (k * selected / selected.sum(-1, keepdim=True)).requires_grad_()
    else:
        score = torch.randn(t, k, device=device).softmax(-1).requires_grad_()

    cfg = dist_moe.Config(
        max_num_local_input_tokens=t,
        hidden_dim=h,
        intermediate_dim=i,
        top_k=k,
        num_experts=e,
        max_moe_layers_per_activation_slot=1,
        num_activation_slots=1,
        device_scratch_capacity_factor=capacity,
        activation_slot_capacity_factor=capacity,
        activation=ACTIVATIONS[args.activation],
        bf16_grouped_gemm_preset=args.dist_preset,
        wgrad_dtype=torch.bfloat16,
    )
    graph_names = args.graph_providers.split(",") if args.graph_providers else []
    if args.dist_graph and "dist_moe" not in graph_names:
        graph_names.insert(0, "dist_moe")
    if args.pair_graph_with == "dist_moe_both":
        graph_names = [
            "dist_moe",
            *(name for name in graph_names if name != "dist_moe"),
        ]
    providers = list(dict.fromkeys([*args.providers.split(","), *graph_names]))
    if world > 2 or set(providers) & (GRAPH_CHUNKS | {"peergraph"} | SCATTER):
        import torch.distributed._symmetric_memory as symm

        symm.set_backend("NCCL")
        symm.enable_symm_mem_for_group(group.group_name)
        probe = symm.empty(1, device=device, dtype=torch.int32)
        handle = symm.rendezvous(probe, group.group_name)
        if any(not ptr for ptr in handle.buffer_ptrs):
            raise RuntimeError(
                "Dist-MoE requires rank-addressable symmetric peer memory"
            )
        probe.fill_(rank)
        torch.cuda.synchronize()
        dist.barrier()
        peer = (rank + 1) % world
        if handle.get_buffer(peer, (1,), torch.int32).item() != peer:
            raise RuntimeError("symmetric ring peer read failed")
        dist.barrier()
    if rank == 0:
        print(
            dist_moe.plan_memory(cfg, ep_size=world, device=device).explain(),
            flush=True,
        )
    context = dist_moe.create_context(group=group, config=cfg, device=device)

    tiles = {}
    for option in args.tiles.split(","):
        sizes = tuple(map(int, option.split("x")))
        if len(sizes) != 4 or min(sizes) <= 0:
            raise ValueError("tiles require MxNxClusterMxClusterN")
        tiles["cute-" + option] = dict(
            zip(("tile_m", "tile_n", "cluster_m", "cluster_n"), sizes, strict=True)
        )

    chunks = {}
    for provider in providers:
        if provider in GRAPH_CHUNKS or provider == "merged_chunk2":
            from math import ceil
            from loom.layers import moe_chunks

            if not args.lora_rank:
                raise ValueError("merged chunk providers require a positive LoRA rank")
            n = int(provider[-1])
            per_chunk = ceil(t / n)
            cap = dict(
                max_rows=ceil(1.03 * per_chunk * k) + 128,
                max_width=h,
                max_slots=per_chunk * k,
            )
            chunks[provider] = moe_chunks.prepare(
                group,
                n,
                device,
                peer_capacity=cap if provider in GRAPH_CHUNKS else None,
            )
    graph_peer = None
    if "peergraph" in providers:
        from loom.kernels.nvlink_moe import prepare_peer_plan

        graph_peer = prepare_peer_plan(
            group,
            device,
            max_rows=max(t, max_received + 256),
            max_width=h,
            max_slots=t * k,
            graphable=True,
        )
    scatter_plan = None
    if SCATTER.intersection(providers):
        if args.lora_rank:
            raise ValueError("the scatter backend requires trainable BF16 experts")
        from loom.kernels.scatter_moe import prepare_scatter_moe

        scatter_plan = prepare_scatter_moe(
            group,
            device,
            tokens=t,
            topk=k,
            hidden=h,
            experts_per_rank=e // world,
            capacity=max_received + 256,
        )
    factors = None
    prepare_ms = {}
    fast_options = next(iter(tiles.values()))
    base_flops = 6 * t * k * h * i
    forward_flops, backward_flops = base_flops, 2 * base_flops
    useful_flops = forward_flops + backward_flops
    gradient_names = ("out", "dx", "dscores", "dw13", "dw2")
    if args.lora_rank:
        from dist_moe_lora import effective_weights, make_factors
        from loom.kernels.inkling_quant import InklingPackedWeight
        from loom.kernels.merged_moe import prepare_merged

        r = args.lora_rank
        w_loom = InklingPackedWeight.quantize(w_loom.detach(), "nvfp4")
        down = InklingPackedWeight.quantize(down.detach(), "nvfp4")
        w_dist = None
        factors = make_factors(e // world, h, i, r, device)
        prep_stream = torch.cuda.Stream(device=device)
        adapters = 4 * t * h * r + t * k * r * (6 * i + 2 * h)
        forward_flops, backward_flops = base_flops + adapters, base_flops + 2 * adapters
        useful_flops = forward_flops + backward_flops
        gradient_names = (
            "out",
            "dx",
            "dscores",
            "gate_A",
            "gate_B",
            "up_A",
            "up_B",
            "down_A",
            "down_B",
        )
        for method in ("decode_banks", "dist_decode_merge", "loom_decode_merge"):
            costs = []
            for sample in range(5):
                dist.barrier()
                a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                a.record()
                if method == "decode_banks":
                    result = w_loom.dequantize(), down.dequantize()
                elif method == "dist_decode_merge":
                    result = effective_weights(w_loom, down, factors, interleaved=False)
                else:
                    result = prepare_merged(
                        w_loom,
                        down,
                        factors=factors,
                        precision="bf16",
                        stream=prep_stream,
                    )
                    torch.cuda.current_stream().wait_stream(prep_stream)
                b.record()
                b.synchronize()
                elapsed = torch.tensor(a.elapsed_time(b), device=device)
                dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
                if sample:
                    costs.append(elapsed.item())
                del result
            prepare_ms[method] = statistics.median(costs)

    def step(name):
        if factors is not None:
            leaves = (x, score, *factors)
            if name in ("torch", "dist_moe"):
                w, d = effective_weights(
                    w_loom, down, factors, interleaved=name == "torch"
                )
                if name == "dist_moe":
                    return dist_moe.routed_experts(x, ids, score, w, d, context), leaves
                return routed_moe(
                    x,
                    ids,
                    score,
                    w,
                    d,
                    group=group,
                    backend="torch",
                    activation=args.activation,
                ), leaves
            local = prepare_merged(
                w_loom, down, factors=factors, precision="bf16", stream=prep_stream
            )
            opts = {}
        else:
            if name == "dist_moe":
                return dist_moe.routed_experts(x, ids, score, w_dist, down, context), (
                    x,
                    score,
                    w_dist,
                    down,
                )
            local = None
            leaves = (x, score, w_loom, down)
            opts = tiles.get(name, fast_options)
        if name in SCATTER:
            return routed_moe(
                x,
                ids,
                score,
                w_loom,
                down,
                group=group,
                backend="scatter",
                scatter_plan=scatter_plan,
                activation=args.activation,
                kernel_options={"scatter_forward": name == "scatter"},
            ), leaves
        if name in chunks:
            y = moe_chunks.run(
                x,
                ids,
                score,
                w_loom,
                down,
                plan=chunks[name],
                local_mlp=local,
                backend="cute",
                activation=args.activation,
            )
            return y, leaves
        if name == "owner":
            from moe_owner_exchange import routed_owner

            return routed_owner(
                x,
                ids,
                score,
                w_loom,
                down,
                group=group,
                activation=args.activation,
                kernel_options=opts,
                local_mlp=local,
            ), leaves
        return routed_moe(
            x,
            ids,
            score,
            w_loom,
            down,
            group=group,
            backend="torch" if name == "torch" else "cute",
            local_mlp=local,
            peer_plan=graph_peer if name == "peergraph" else None,
            activation=args.activation,
            kernel_options=None if name == "torch" else opts,
        ), leaves

    def grads(y, leaves):
        result = torch.autograd.grad(y, leaves, dy)
        if factors is not None:
            # Shared gate A, up A and down B receive a sum across EP. Each other
            # factor belongs exclusively to this rank's experts.
            for grad in (result[2], result[4], result[7]):
                dist.all_reduce(grad, group=group)
        return result

    def timed_eager(name):
        a, b, c = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        a.record()
        y, leaves = step(name)
        b.record()
        gradients = grads(y, leaves)
        c.record()
        c.synchronize()
        del y, gradients
        return a, b, c

    def snapshot(name):
        y, leaves = step(name)
        values = list(grads(y, leaves))
        if factors is None and name == "dist_moe":
            values[2] = (
                values[2]
                .reshape(e // world, 2, i, h)
                .transpose(1, 2)
                .contiguous()
                .view_as(w_loom)
            )
        return tuple(v.detach() for v in (y, *values))

    trace_info = None
    trace_target = args.trace_provider or (
        graph_names[-1] if graph_names else providers[-1]
    )
    if trace_target == "cute":
        trace_target = list(tiles)[-1]

    def report(stage, metrics):
        if rank == 0:
            result = {
                "stage": stage,
                "device": torch.cuda.get_device_name(),
                "world": world,
                "fabric_host_peers": os.getenv("LOOM_FABRIC_PEERS"),
                "tokens_per_rank": t,
                "hidden": h,
                "intermediate": i,
                "experts": e,
                "top_k": k,
                "activation": args.activation,
                "routing": args.routing,
                "mean_unique_owners_per_token": avg_owners,
                "max_received_rows": max_received,
                "scatter_cuda_allocation_bytes_per_rank": scatter_plan.slots.span
                if scatter_plan
                else 0,
                "base": "frozen NVFP4, decoded for every forward"
                if factors is not None
                else "trainable BF16",
                "lora_rank": args.lora_rank,
                "routing_scores": "normalized sigmoid times top_k"
                if factors is not None
                else "softmax",
                "isolated_prepare_ms": prepare_ms,
                "useful_combined_flops_per_rank": useful_flops,
                "useful_forward_flops_per_rank": forward_flops,
                "useful_backward_flops_per_rank": backward_flops,
                "compared_outputs": list(gradient_names),
                "dist_preset": args.dist_preset or "upstream training policy",
                "source": importlib.metadata.distribution("dist-moe").read_text(
                    "direct_url.json"
                ),
                "seed_per_rank": "547+rank",
                "warmup": args.warmup,
                "steps": args.steps,
                "mode": stage,
                "torch": str(torch.__version__),
                "cuda": torch.version.cuda,
                "cutlass": importlib.metadata.version("nvidia-cutlass-dsl"),
                "quack": importlib.metadata.version("quack-kernels"),
                "dense_bf16_pflops": 2.5,
                "results": metrics,
                "trace": trace_info,
            }
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2) + "\n")
            print(json.dumps(result), flush=True)

    try:
        oracle = snapshot("torch")
        names = []
        for provider in providers:
            names.extend(tiles if provider == "cute" else [provider])
        metrics = {}
        for name in names:
            got = snapshot(name)
            err = torch.stack(
                [relative(a, b) for a, b in zip(got, oracle, strict=True)]
            )
            dist.all_reduce(err, op=dist.ReduceOp.MAX)
            errors = err.tolist()
            if any(not 0 <= v < 0.04 for v in errors):
                raise ValueError(
                    f"{name} disagrees with BF16 torch reference: {errors}"
                )
            metrics[name] = {
                "relative_l2_max_rank": dict(zip(gradient_names, errors, strict=True))
            }
            if rank == 0:
                print(f"validated {name}: {metrics[name]}", flush=True)
            del got
        del oracle
        samples = {name: [] for name in names}
        for trial in range(args.warmup + args.steps):
            for index in range(len(names)):
                name = names[(index + trial) % len(names)]
                dist.barrier()
                torch.cuda.synchronize()
                events = timed_eager(name)
                if trial >= args.warmup:
                    samples[name].append(rank_times(*events, device))
        for name, trials in samples.items():
            metrics[name].update(summarize(trials, useful_flops))
        if rank == 0:
            print(
                "eager timing",
                {name: metrics[name]["median_ms"] for name in names},
                flush=True,
            )
        if graph_names:
            report("eager", metrics)
        vendor_capture = None
        for graph_name in graph_names:
            # Capture only after the eager sweep so the graph pool cannot
            # distort the other providers' peak memory use or timings.
            dist.barrier()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                # Autograd records the creation stream of each leaf accumulator.
                # Use fresh leaves for this capture; warm and trace on that stream.
                x, score = [
                    leaf.detach().clone().requires_grad_() for leaf in (x, score)
                ]
                if factors is not None:
                    factors = tuple(
                        v.detach().clone().requires_grad_() for v in factors
                    )
                else:
                    down = down.detach().clone().requires_grad_()
                    if graph_name == "dist_moe":
                        w_dist = w_dist.detach().clone().requires_grad_()
                    else:
                        w_loom = w_loom.detach().clone().requires_grad_()
                for _ in range(2):
                    y, w = step(graph_name)
                    grads(y, w)
                y, w = step(graph_name)
                eager = tuple(v.detach().clone() for v in (y, *grads(y, w)))
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            a, b, c = [
                torch.cuda.Event(enable_timing=True, external=True) for _ in range(3)
            ]
            if rank == 0:
                print(f"capturing {graph_name}", flush=True)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                a.record()
                y_graph, w = step(graph_name)
                b.record()
                captured = (y_graph, *grads(y_graph, w))
                c.record()
            graph.replay()
            c.synchronize()
            graph_error = torch.stack(
                [relative(a0, b0) for a0, b0 in zip(captured, eager, strict=True)]
            )
            dist.all_reduce(graph_error, op=dist.ReduceOp.MAX)
            if (
                not torch.isfinite(graph_error).all()
                or graph_error.max().item() > 0.001
            ):
                raise ValueError(
                    f"{graph_name} graph vs eager mismatch {graph_error.tolist()}"
                )
            del eager
            # Permute whole tokens (preserving distinct experts per top-k) and the
            # histogram. This exercises new routing indices inside the replay,
            # while preserving a capacity-bounded synthetic workload.
            original_ids = ids.clone()
            ids.copy_(original_ids.roll(1, dims=0))
            y, w = step(graph_name)
            eager_changed = tuple(v.detach().clone() for v in (y, *grads(y, w)))
            graph.replay()
            c.synchronize()
            changed_error = torch.stack(
                [relative(u, v) for u, v in zip(captured, eager_changed, strict=True)]
            )
            dist.all_reduce(changed_error, op=dist.ReduceOp.MAX)
            if (
                not torch.isfinite(changed_error).all()
                or changed_error.max().item() > 0.001
            ):
                raise ValueError(
                    f"{graph_name} CUDA graph did not follow changed routes: {changed_error.tolist()}"
                )
            del eager_changed, y
            ids.copy_(original_ids)
            samples_by_mode = {"graph": []}
            if args.pair_graph_with:
                samples_by_mode["eager"] = []
            if vendor_capture is not None:
                samples_by_mode["vendor_graph"] = []
            modes = list(samples_by_mode)
            for trial in range(args.warmup + args.steps):
                for i in range(len(modes)):
                    mode = modes[(trial + i) % len(modes)]
                    dist.barrier()
                    torch.cuda.synchronize()
                    if mode == "graph":
                        graph.replay()
                        c.synchronize()
                        events = (a, b, c)
                    elif mode == "vendor_graph":
                        reference, replay_events, *_keep = vendor_capture
                        reference.replay()
                        replay_events[-1].synchronize()
                        events = replay_events
                    else:
                        events = timed_eager("dist_moe")
                    if trial >= args.warmup:
                        samples_by_mode[mode].append(rank_times(*events, device))
            timed = samples_by_mode["graph"]
            graph_result = {
                **summarize(timed, useful_flops),
                "relative_l2_graph_vs_eager": graph_error.tolist(),
                "relative_l2_changed_route_graph_vs_eager": changed_error.tolist(),
            }
            for mode, label in (("eager", "eager"), ("vendor_graph", "graph")):
                if mode in samples_by_mode:
                    baseline = samples_by_mode[mode]
                    graph_result["interleaved_dist_moe_" + label] = summarize(
                        baseline, useful_flops
                    )
                    graph_result["median_graph_over_dist_" + label + "_ratio"] = (
                        statistics.median(
                            g[2] / v[2] for g, v in zip(timed, baseline, strict=True)
                        )
                    )
            metrics[graph_name + "_graph"] = graph_result
            if rank == 0:
                print(
                    f"graph timing {graph_name}: {metrics[graph_name + '_graph']['median_ms']}",
                    flush=True,
                )
            if args.trace_output and trace_target == graph_name:
                trace_info = capture_trace(args, graph_name, graph, timed_eager)
            report("graph-" + graph_name, metrics)
            if args.pair_graph_with == "dist_moe_both" and graph_name == "dist_moe":
                # CUDA graphs borrow input pointers. Keep the leaf tensors,
                # outputs, external events and graph alive across later captures.
                vendor_capture = (graph, (a, b, c), w, captured)
            else:
                graph.reset()
            del captured, y_graph, graph
        if vendor_capture is not None:
            vendor_capture[0].reset()
            del vendor_capture
        if args.trace_output and trace_target not in graph_names:
            if trace_target not in names:
                raise ValueError(
                    f"trace provider {trace_target} was not selected for this run"
                )
            trace_info = capture_trace(args, trace_target, None, timed_eager)
        if args.profile:
            for name in names:
                dist.barrier()
                if rank == 0:
                    with torch.profiler.profile(
                        activities=[
                            torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA,
                        ]
                    ) as prof:
                        y, w = step(name)
                        values = grads(y, w)
                        torch.cuda.synchronize()
                    kernels = {}
                    for event in prof.events():
                        if event.device_type == torch.autograd.DeviceType.CUDA:
                            rec = kernels.setdefault(
                                event.name,
                                {"name": event.name, "launches": 0, "total_us": 0.0},
                            )
                            rec["launches"] += 1
                            rec["total_us"] += event.time_range.elapsed_us()
                    metrics[name]["profile_cuda"] = sorted(
                        kernels.values(), key=lambda rec: -rec["total_us"]
                    )
                else:
                    y, w = step(name)
                    values = grads(y, w)
                    torch.cuda.synchronize()
                del y, values
                dist.barrier()
        report("complete", metrics)
        if graph_names:
            # Each torchrun worker exclusively owns its CUDA context. Explicit
            # process-group teardown after collective graph capture can wait
            # indefinitely on NCCL window registrations in this torch build.
            # All graph replays, reductions and the rank-0 report are complete.
            dist.barrier()
            torch.cuda.synchronize()
            if scatter_plan is not None:
                scatter_plan.close()
            os._exit(0)
    except Exception:
        # A peer can fail inside capture before its neighbors leave a device
        # barrier. Let torchrun terminate all workers; synchronous NCCL teardown
        # in this exception path can otherwise hide the original traceback.
        import traceback

        traceback.print_exc()
        os._exit(1)
    else:
        context.close()
        if scatter_plan is not None:
            scatter_plan.close()
        for plan in chunks.values():
            for chunk in plan:
                dist.destroy_process_group(chunk.group)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokens", type=int, default=1536, help="Source tokens per rank")
    p.add_argument("--experts", type=int, default=48, help="Global expert count")
    p.add_argument("--hidden", type=int, default=4608)
    p.add_argument("--intermediate", type=int, default=2304)
    p.add_argument(
        "--routing", choices=("cyclic", "spread", "random"), default="random"
    )
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--activation", choices=ACTIVATIONS, default="softcapped_swiglu")
    p.add_argument(
        "--tiles",
        default="256x256x2x1",
        help="Comma-separated Loom MxNxClusterMxClusterN configurations",
    )
    p.add_argument(
        "--trace-output", type=Path, help="Rank-zero Chrome trace (.json or .json.gz)"
    )
    p.add_argument(
        "--trace-provider",
        help="Selected provider to trace; replays its CUDA graph if captured, otherwise runs eager",
    )
    p.add_argument(
        "--trace-activities", choices=("cpu,cuda", "cuda"), default="cpu,cuda"
    )
    p.add_argument(
        "--trace-stacks",
        action="store_true",
        help="Collect host launch stacks with CPU+CUDA activity",
    )
    p.add_argument(
        "--profile", action="store_true", help="Capture CUDA launch totals after timing"
    )
    p.add_argument(
        "--dist-graph",
        action="store_true",
        help="Also capture Dist-MoE and validate replay after changing the route IDs",
    )
    p.add_argument(
        "--graph-providers",
        default="",
        help="Comma-separated graphable backend names to capture. Replays are validated against changed route IDs.",
    )
    p.add_argument(
        "--pair-graph-with",
        choices=("dist_moe", "dist_moe_both"),
        help="Interleave each replay with Dist-MoE eager, or with both Dist-MoE eager and graph",
    )
    p.add_argument(
        "--dist-preset",
        help="Optional Meta BF16 grouped GEMM preset. Default uses its shape-dependent production training policy.",
    )
    p.add_argument(
        "--lora-rank",
        type=int,
        default=0,
        help="Positive rank compares freshly decoded NVFP4 effective-weight adapters",
    )
    p.add_argument("--providers", default="dist_moe,cute")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--steps", type=int, default=7)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.lora_rank and args.tiles != "256x256x2x1":
        p.error("the merged LoRA kernel fixes its tile geometry at 256x256x2x1")
    if args.graph_providers and (set(args.graph_providers.split(",")) - GRAPHABLE):
        p.error("that provider does not implement graph replay")
    if args.pair_graph_with and not (args.graph_providers or args.dist_graph):
        p.error("--pair-graph-with requires a captured provider")
    if args.trace_provider and not args.trace_output:
        p.error("--trace-provider requires --trace-output")
    if args.trace_stacks and args.trace_activities == "cuda":
        p.error("host stacks require --trace-activities cpu,cuda")
    invalid = set(args.providers.split(",")) - PROVIDERS
    if invalid:
        p.error(f"unknown providers {sorted(invalid)}; choose from {sorted(PROVIDERS)}")
    if args.warmup < 1 or args.steps < 1 or args.lora_rank < 0:
        p.error("warmup and steps must be positive and LoRA rank nonnegative")
    # Lifetime order matters for NCCL symmetric windows and captured graphs.
    # Release closures, scratch, graph pools and context before communicators.
    import gc

    run(args)
    gc.collect()
    torch.cuda.empty_cache()
    dist.barrier()
    dist.destroy_process_group()
