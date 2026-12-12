"""Benchmark the local expert work of an Inkling 2 Small EP16 rank on one CUDA GPU.

Rows are already sorted by expert. Timings exclude cross-rank communication,
routing, shared expert work, and optimizer updates. All MFU uses dense BF16 peak.
"""

import argparse
import importlib.metadata
import json
import math
import statistics
import tempfile
from dataclasses import replace
from itertools import product
from pathlib import Path

import torch
from torch.nn import functional as F

from loom.hardware import resolve_peak
from loom.kernels.torch_moe import torch_mlp as native_layer


def tile_geometry(counts, width, tile, sms):
    """Logical output wave estimate, assuming one resident CTA per SM and no cluster tails."""
    tm, tn, cm, _ = tile
    ctas = 2 if cm % 2 == 0 and tm in (128, 256) else 1
    tiles = sum(math.ceil(n / tm) for n in counts) * math.ceil(width / tn)
    return {
        "output_tiles": tiles,
        "ctas_per_mma": ctas,
        "estimated_waves": tiles * ctas / sms,
    }


def make_counts(rows, experts, skew):
    weights = [
        1 if not skew else (0 if i == 0 else 1 + (i * 3) % 7) for i in range(experts)
    ]
    counts = [rows * weight // sum(weights) for weight in weights]
    order = sorted(
        range(experts), key=lambda i: (rows * weights[i]) % sum(weights), reverse=True
    )
    for i in order[: rows - sum(counts)]:
        counts[i] += 1
    return counts


def variants(spec):
    tiles = []
    for s in spec.split(","):
        tile = tuple(int(v) for v in s.split("x"))
        if len(tile) != 4 or min(tile) < 1:
            raise ValueError("tiles must be positive MxNxClusterMxClusterN tuples")
        tiles.append(tile)
    return tiles


def round_robin(calls, warmup, steps):
    labels = list(calls)
    times = {name: [] for name in labels}
    for trial in range(warmup + steps):
        start = trial % len(labels)
        for name in labels[start:] + labels[:start]:
            pair = calls[name]()
            if trial >= warmup:
                times[name].append(pair)
    return times


def as_stats(samples, flops, peak):
    median = statistics.median(samples)
    return {
        "median_ms": median,
        "samples_ms": samples,
        "useful_flops": flops,
        "bf16_equivalent_mfu_percent": 100 * flops / (median * 1e-3 * peak * 1e12),
    }


def rel_l2(actual, expected):
    # Chunked norms avoid allocating an FP32 copy of every weight or activation.
    device = actual.device
    norms = torch.zeros((2,), device=device, dtype=torch.float64)
    for aa, bb in zip(
        actual.detach().reshape(-1).split(1 << 22),
        expected.detach().reshape(-1).split(1 << 22),
        strict=True,
    ):
        a, b = aa.float(), bb.float()
        norms += torch.stack(((a - b).square().sum(), b.square().sum())).double()
    error, denom = norms.tolist()
    return math.sqrt(error / max(denom, 1e-30))


def projection_sweep(args, counts, ends, peak, sms):
    from quack.gemm_config import default_config
    from quack.gemm_interface import gemm_tuned

    rows, e, h, i = sum(counts), len(counts), args.hidden, args.intermediate
    cu = F.pad(ends, (1, 0))
    results = []
    for name, n, k in [
        ("gate_up.forward", 2 * i, h),
        ("gate_up.dx", h, 2 * i),
        ("down.forward", h, i),
        ("down.dx", i, h),
    ]:
        x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
        if name.endswith("dx"):
            w = torch.randn(e, k, n, device="cuda", dtype=torch.bfloat16)
        else:
            w = torch.randn(e, n, k, device="cuda", dtype=torch.bfloat16).mT
        ref = F.grouped_mm(x, w, offs=ends)
        calls = {"native": lambda x=x, w=w: F.grouped_mm(x, w, offs=ends)}
        info = {"native": {}}
        for tile in args.tiles:
            tm, tn, cm, cn = tile
            config = replace(
                default_config(x.device),
                tile_m=tm,
                tile_n=tn,
                cluster_m=cm,
                cluster_n=cn,
            )

            def kernel(config=config, x=x, w=w, ref=ref):
                out = torch.empty_like(ref)
                gemm_tuned.fn(x, w, out, cu_seqlens_m=cu, config=config)
                return out

            tag = "x".join(map(str, tile))
            info[tag] = tile_geometry(counts, n, tile, sms)
            try:
                err = rel_l2(kernel(), ref)
                if not math.isfinite(err) or err > 0.02:
                    raise ValueError(f"relative L2 mismatch {err}")
                info[tag]["relative_l2"] = err
                calls[tag] = kernel
            except (RuntimeError, ValueError, AssertionError) as exc:
                info[tag]["error"] = str(exc)

        def timer(fn):
            def once():
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                y = fn()
                end.record()
                end.synchronize()
                del y
                return start.elapsed_time(end)

            return once

        samples = round_robin(
            {k: timer(fn) for k, fn in calls.items()}, args.warmup, args.steps
        )
        for tag, values in samples.items():
            info[tag].update(as_stats(values, 2 * rows * n * k, peak))
        results.append(
            {"projection": name, "rows": rows, "n": n, "k": k, "variants": info}
        )
        print(
            name,
            {k: round(v.get("median_ms", -1), 3) for k, v in info.items()},
            flush=True,
        )
    return results


def launch_profile(fn, grads, sms):
    """Capture actual CUDA launch grids; persistent launch size differs from scheduled output tiles."""
    from torch.profiler import ProfilerActivity, profile

    activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
    with profile(activities=activities) as profiler:
        out = fn()
        grads(out)
        torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "trace.json"
        profiler.export_chrome_trace(str(path))
        events = json.loads(path.read_text())["traceEvents"]
    kernels = []
    for event in events:
        if event.get("cat") != "kernel":
            continue
        meta = event.get("args", {})
        grid = meta.get("grid")
        kernels.append(
            {
                "name": event["name"],
                "duration_us": event.get("dur"),
                "grid": grid,
                "block": meta.get("block"),
                "registers_per_thread": meta.get("registers per thread"),
                "shared_memory": meta.get("shared memory"),
                "launched_ctas_per_sm": math.prod(grid) / sms if grid else None,
            }
        )
    if not kernels:
        raise RuntimeError("Profiler did not record CUDA kernels; check CUPTI support")
    return kernels


def layer_sweep(args, counts, ends, peak, sms):
    from loom.kernels.cute_moe import routed_mlp

    rows, e, h, i, r = (
        sum(counts),
        len(counts),
        args.hidden,
        args.intermediate,
        args.lora_rank,
    )

    def init(shape, scale, dtype, trainable=False):
        value = torch.randn(shape, device="cuda", dtype=dtype).mul_(scale)
        return value.requires_grad_(trainable)

    training_mx = args.native_blockscaled and args.train_base

    def bank(n, k):
        if training_mx:
            # The reference casts this very same master to BF16 in grouped_linear.
            return init((e, n, k), k**-0.5, torch.float32, True)
        weight = init((e, n, k), k**-0.5, torch.bfloat16, args.train_base)
        if args.storage == "bf16":
            return weight
        from loom.kernels.inkling_quant import InklingPackedWeight

        return InklingPackedWeight.quantize(weight, args.storage)

    x = init((rows, h), 1, torch.bfloat16, True)
    upstream = init((rows, h), 1, torch.bfloat16)
    gate_up, down = bank(2 * i, h), bank(h, i)
    leaves = {"dx": x}
    if args.train_base:
        leaves.update(d_gate_up=gate_up, d_down=down)
    lora = None
    if r:
        names = ["gate_A", "gate_B", "up_A", "up_B", "down_A", "down_B"]
        shapes = [(r, h), (e, i, r), (r, h), (e, i, r), (e, r, i), (h, r)]
        lora = tuple(
            init(shape, shape[-1] ** -0.5 * 0.5, torch.float32, True)
            for shape in shapes
        )
        leaves.update(dict(zip(names, lora, strict=True)))

    def grads(y):
        return torch.autograd.grad(y, tuple(leaves.values()), grad_outputs=upstream)

    model_options = {"activation": args.activation}
    if args.expert_bias:
        for name, dim in (("gate_up_bias", 2 * i), ("down_bias", h)):
            bias = init((e, dim), 0.0625, x.dtype, args.train_base)
            model_options[name] = bias
            if args.train_base:
                leaves[name] = bias

    def native():
        return native_layer(x, ends, gate_up, down, lora, **model_options)

    native_y = native()
    references = (native_y.detach(), *(v.detach() for v in grads(native_y)))
    del native_y
    calls = {"native": native}
    result = {"native": {}}
    if args.native_blockscaled:
        from loom.kernels.blockscaled_moe import NativeMXFP8Weight, NativeNVFP4Weight

        if training_mx:
            from loom.kernels.mxfp8_training import MXFP8TrainingWeight

            gate_native, down_native = (
                MXFP8TrainingWeight(gate_up),
                MXFP8TrainingWeight(down),
            )
            name = "mxfp8-training"
            reference_name = "bf16_from_same_fp32_masters"
            metadata = {
                "weight_gradient_compute": "mxfp8",
                "master_dtype": "float32",
                "weight_gradient_dtype": "float32",
                "weight_scale_tile": [32, 32],
                "forward_activation_scale_tile": [1, 32],
                "weight_gradient_activation_scale_tile": [32, 1],
                "weight_cast_in_timing": True,
            }
        else:
            cls = NativeMXFP8Weight if args.storage == "mxfp8" else NativeNVFP4Weight
            gate_native, down_native = cls.prepare(gate_up), cls.prepare(down)
            name = f"{args.storage}-forward-mxfp8-dx"
            reference_name = "bf16_of_same_packed_weights"
            metadata = {
                "prepared_weight_bytes_forward_and_dx": gate_native.storage_bytes
                + down_native.storage_bytes,
            }

        def blockscaled():
            return routed_mlp(
                x, ends, gate_native, down_native, lora=lora, **model_options
            )

        y = blockscaled()
        values = (y, *grads(y))
        errors = dict(
            zip(
                ["output", *leaves],
                (rel_l2(a, b) for a, b in zip(values, references, strict=True)),
                strict=True,
            )
        )
        # Activation rounding is intentional. Projection tests validate each
        # direction separately against independently quantized operands.
        if any(not math.isfinite(v) for v in errors.values()):
            raise ValueError(f"nonfinite native block-scaled result {errors}")
        del y, values
        calls[name] = blockscaled
        result["native"]["base_compute"] = reference_name
        result[name] = {
            "forward_compute": args.storage,
            "input_gradient_compute": "mxfp8",
            "adjoint_rounding": "nearest",
            f"relative_l2_vs_{reference_name}": errors,
            **metadata,
        }
    side_stream = torch.cuda.Stream() if "adapter-stream" in args.schedules else None
    for tile, schedule in product(
        [] if args.native_blockscaled else args.tiles, args.schedules
    ):
        tm, tn, cm, cn = tile
        name = "x".join(map(str, tile)) + ("" if schedule == "base" else "-" + schedule)

        extra = {}
        if schedule in {"adapter", "adapter-stream"}:
            extra = {"schedule": "adapter"}
        if schedule == "adapter-stream":
            extra["projection_stream"] = side_stream

        def candidate(tm=tm, tn=tn, cm=cm, cn=cn, extra=extra):
            return routed_mlp(
                x,
                ends,
                gate_up,
                down,
                lora=lora,
                tile_m=tm,
                tile_n=tn,
                cluster_m=cm,
                cluster_n=cn,
                **model_options,
                **extra,
            )

        metrics = {
            "gate_up_forward_geometry": tile_geometry(counts, 2 * i, tile, sms),
            "down_forward_geometry": tile_geometry(counts, h, tile, sms),
        }
        result[name] = metrics
        try:
            y = candidate()
            tensors = (y, *grads(y))
            errors = dict(
                zip(
                    ["output", *leaves],
                    (rel_l2(a, b) for a, b in zip(tensors, references, strict=True)),
                    strict=True,
                )
            )
            metrics["relative_l2"] = errors
            if any(not math.isfinite(v) or v > 0.03 for v in errors.values()):
                raise ValueError(f"BF16 reference disagreement {errors}")
            calls[name] = candidate
            del y, tensors
        except Exception as exc:  # noqa: BLE001 -- a failing tile must not end a sweep
            metrics["error"] = f"{type(exc).__name__}: {exc}"
            print(name, metrics["error"][:2500], flush=True)
    del references
    if len(calls) == 1:
        raise RuntimeError(f"no candidate passed the reference check: {result}")

    def timer(fn):
        if args.cuda_graph:
            # External event nodes survive capture and delimit both phases on replay.
            start, middle, end = (
                torch.cuda.Event(enable_timing=True, external=True) for _ in range(3)
            )
            graph = torch.cuda.CUDAGraph()
            torch.cuda.synchronize()
            with torch.cuda.graph(graph):
                start.record()
                out = fn()
                middle.record()
                values = grads(out)
                end.record()

            def replay():
                # Retain outputs for the lifetime of this graph.
                assert out is not None and values
                graph.replay()
                end.synchronize()
                return start.elapsed_time(middle), middle.elapsed_time(end)

            return replay

        def once():
            start, middle, end = (
                torch.cuda.Event(enable_timing=True) for _ in range(3)
            )
            start.record()
            y = fn()
            middle.record()
            dx = grads(y)
            end.record()
            end.synchronize()
            del y, dx
            return start.elapsed_time(middle), middle.elapsed_time(end)

        return once

    samples = round_robin(
        {k: timer(fn) for k, fn in calls.items()}, args.warmup, args.steps
    )
    base_flops = 6 * rows * h * i
    # Already-dispatched rows, so both shared outer factors and per-expert factors see M rows.
    adapter_flops = 6 * rows * r * (h + i)
    forward_flops = base_flops + adapter_flops
    backward_flops = base_flops * (1 + int(args.train_base)) + 2 * adapter_flops
    for name, pairs in samples.items():
        f, b = zip(*pairs, strict=True)
        result[name].update(
            forward=as_stats(f, forward_flops, peak),
            backward=as_stats(b, backward_flops, peak),
            combined=as_stats(
                [a + b for a, b in pairs], forward_flops + backward_flops, peak
            ),
        )
        print(
            name,
            {
                k: round(result[name][k]["median_ms"], 3)
                for k in ("forward", "backward", "combined")
            },
            flush=True,
        )
    if args.profile_launches and len(calls) > 1:
        candidates = [k for k in calls if k != "native"]
        best = min(candidates, key=lambda tag: result[tag]["combined"]["median_ms"])
        for name in ("native", best):
            result[name]["launch_profile"] = launch_profile(calls[name], grads, sms)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["projections", "layer"], default="layer")
    p.add_argument("--hidden", type=int, default=4608)
    p.add_argument("--intermediate", type=int, default=2304)
    p.add_argument("--experts", type=int, default=24, help="Local routed experts")
    p.add_argument(
        "--rows", type=int, default=16384, help="Local expert-sorted routed rows"
    )
    p.add_argument(
        "--skew",
        action="store_true",
        help="Deterministic imbalanced counts with an empty expert",
    )
    p.add_argument(
        "--tiles",
        type=variants,
        default=variants("128x128x1x1,256x192x2x1,256x256x2x1"),
    )
    p.add_argument(
        "--schedules",
        nargs="+",
        choices=("base", "adapter", "adapter-stream"),
        default=["base"],
    )
    p.add_argument("--storage", choices=["bf16", "mxfp8", "nvfp4"], default="bf16")
    p.add_argument(
        "--native-blockscaled",
        action="store_true",
        help="Run native block-scaled GEMMs. With --storage mxfp8 --train-base, compare MXFP8 forward/dX/dW against BF16 compute from identical FP32 masters.",
    )
    p.add_argument(
        "--activation",
        choices=("swiglu", "gpt_oss", "softcapped_swiglu"),
        default="softcapped_swiglu",
    )
    p.add_argument("--expert-bias", action="store_true")
    p.add_argument("--lora-rank", type=int, default=0)
    p.add_argument("--train-base", action="store_true")
    p.add_argument(
        "--cuda-graph",
        action="store_true",
        help="Time a fixed routing/shape using one CUDA graph per comparison variant.",
    )
    p.add_argument(
        "--profile-launches",
        action="store_true",
        help="Record CUDA launch grids for native and the fastest validated fused tile.",
    )
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--seed", type=int, default=731)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if (
        min(args.rows, args.experts, args.intermediate, args.hidden, args.steps) < 1
        or args.warmup < 0
    ):
        p.error("positive geometry and measured steps are required")
    if any(s != "base" for s in args.schedules) and (
        not args.lora_rank or args.stage != "layer"
    ):
        p.error("adapter schedule requires a layer benchmark with a positive LoRA rank")
    if args.native_blockscaled and (
        args.stage != "layer" or args.storage == "bf16" or args.schedules != ["base"]
    ):
        p.error(
            "--native-blockscaled requires --stage layer, --storage nvfp4 or mxfp8, and --schedules base"
        )
    if args.skew and args.experts < 2:
        p.error("skew requires at least two experts")
    if args.lora_rank < 0:
        p.error("LoRA rank must be nonnegative")
    if (
        args.train_base
        and args.storage != "bf16"
        and not (args.native_blockscaled and args.storage == "mxfp8")
    ):
        p.error(
            "full training requires a BF16 base or --native-blockscaled --storage mxfp8"
        )
    if args.stage == "projections" and (
        args.train_base
        or args.storage != "bf16"
        or args.lora_rank
        or args.profile_launches
        or args.cuda_graph
    ):
        p.error(
            "projection sweep measures only frozen BF16 base forward and input gradients"
        )
    props = torch.cuda.get_device_properties(0)
    peak = resolve_peak(props.name, "bf16")
    if not peak["tflops_per_gpu"]:
        p.error(f"unknown BF16 peak for {props.name}")
    torch.manual_seed(args.seed)
    counts = make_counts(args.rows, args.experts, args.skew)
    ends = torch.tensor(counts, device="cuda", dtype=torch.int32).cumsum(
        0, dtype=torch.int32
    )
    runner = projection_sweep if args.stage == "projections" else layer_sweep
    results = runner(
        args, counts, ends, peak["tflops_per_gpu"], props.multi_processor_count
    )
    report = {
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "quack": importlib.metadata.version("quack-kernels"),
        "cutlass_dsl": importlib.metadata.version("nvidia-cutlass-dsl"),
        "device": props.name,
        "sm_count": props.multi_processor_count,
        "peak": peak,
        "config": {k: v for k, v in vars(args).items() if k != "output"},
        "rows_per_expert": counts,
        "wave_assumption": "logical output tiles * CTAs per MMA / SM count; one CTA per SM. Excludes cluster padding and tail scheduling.",
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
