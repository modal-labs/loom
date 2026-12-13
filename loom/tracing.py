"""Export an extra optimizer update as a Perfetto-readable Chrome trace."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter, defaultdict
from collections.abc import Callable, Generator, Iterable, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch.profiler import ProfilerActivity, profile, supported_activities

from .engine import (
    Microbatch,
    _order_step_documents,
    balances_causal_shards,
    context_token_counts,
    train_step,
)

# Autograd can execute backward and checkpoint recomputation on worker threads.
_cpu_operator_traces: set[object] = set()


def add_trace_arguments(
    parser: argparse.ArgumentParser, *, default_dir: Path | None = None
) -> None:
    dest = parser.add_mutually_exclusive_group()
    dest.add_argument(
        "--trace-dir",
        default=default_dir,
        type=Path,
        help="capture a Perfetto trace per rank"
        + (f" (default: {default_dir})" if default_dir else ""),
    )
    if default_dir is not None:
        dest.add_argument(
            "--no-trace",
            dest="trace_dir",
            action="store_const",
            const=None,
            help="skip Perfetto capture",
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
        "--trace-labels",
        choices=("layers", "all"),
        default="layers",
        help="label layers, head chunks and the optimizer step on the main GPU stream, or keep all annotations",
    )
    parser.add_argument(
        "--trace-stacks",
        action="store_true",
        help="capture host call stacks with CPU activity in operators mode",
    )


def validate_trace_arguments(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> None:
    if (
        args.trace_mode != "operators"
        or args.trace_activities
        or args.trace_stacks
        or args.trace_labels != "layers"
    ) and not args.trace_dir:
        parser.error("trace options require --trace-dir")
    if args.trace_stacks and args.trace_mode == "phases":
        parser.error("--trace-stacks requires --trace-mode operators")
    if args.trace_stacks and args.trace_activities == "cuda":
        parser.error("--trace-stacks requires CPU trace activity")


@contextmanager
def record_adapter_ranges() -> Generator[None]:
    """Label LoRA A and B operations during a CPU operator trace."""
    token = object()
    _cpu_operator_traces.add(token)
    try:
        yield
    finally:
        _cpu_operator_traces.discard(token)


def adapter_range(name: str) -> AbstractContextManager:
    """Label adapter compute only during a CPU operator trace."""
    return operator_range(f"lora.{name}")


def operator_range(name: str) -> AbstractContextManager:
    if _cpu_operator_traces:
        return torch.profiler.record_function(f"loom.{name}")
    return nullcontext()


@contextmanager
def _decoder_ranges(
    model: nn.Module,
) -> Generator[Callable[[str], AbstractContextManager]]:
    """Annotate decoder calls and the gradient intervals between residual streams."""
    module = (
        model.module
        if isinstance(model, nn.parallel.DistributedDataParallel)
        else model
    )
    layers = getattr(module, "decoder_layers", tuple)()
    labels: dict[nn.Module, str] = {
        layer: f"loom.layer.{i}" for i, layer in enumerate(layers)
    }
    backward = False
    with ExitStack() as hooks, ExitStack() as forward, ExitStack() as adjoint:

        @contextmanager
        def observe(phase: str) -> Generator[None]:
            nonlocal backward
            backward = phase == "backward"
            try:
                yield
            finally:
                adjoint.close()
                backward = False

        def enter(layer: nn.Module, inputs: tuple) -> None:
            name = "recompute" if backward else "forward"
            forward.enter_context(
                torch.profiler.record_function(f"{labels[layer]}.{name}")
            )

        def leave(layer: nn.Module, inputs: tuple, output: Any) -> None:
            forward.close()
            if backward or output is None:
                return
            hidden = (
                output[getattr(layer, "residual_output_index", 0)]
                if isinstance(output, tuple)
                else output
            )
            if isinstance(hidden, torch.Tensor) and hidden.requires_grad:

                def start_gradient(grad: torch.Tensor) -> None:
                    # The first decoder input can be a frozen embedding. End
                    # its backward range at phase exit even without an input grad.
                    adjoint.close()
                    adjoint.enter_context(
                        torch.profiler.record_function(f"{labels[layer]}.backward")
                    )

                hidden.register_hook(start_gradient)

        for layer in labels:
            hooks.enter_context(layer.register_forward_pre_hook(enter))
            # Non-reentrant checkpoint replay can end early via an exception.
            hooks.enter_context(layer.register_forward_hook(leave, always_call=True))
        yield observe


def _capture_phases(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    batches: Sequence[Microbatch],
    head_chunk_size: int | None,
    names: set[str],
    sequence_lengths: Sequence[Sequence[int]] | None,
    path: Path,
    context_group: dist.ProcessGroup | None,
) -> None:
    """Bracket actual training phases on the host and current CUDA stream."""
    if sequence_lengths is not None:
        if len(sequence_lengths) != len(batches):
            raise ValueError("Expected document lengths for each microbatch")
        for lengths, batch in zip(sequence_lengths, batches, strict=True):
            rows, width = batch.input_ids.shape
            physical = (
                batch.packed.physical_lengths
                if batch.packed is not None
                else (width,) * rows
            )
            if (
                tuple(lengths) == (0,)
                and len(physical) == 1
                and batch.loss_mask is not None
                and not batch.loss_mask.any()
            ):
                # A replica with too few documents can have a fully masked
                # participation call to match the other replica's backward.
                continue
            if len(lengths) != len(physical) or any(
                n < 1 or n > cap for n, cap in zip(lengths, physical)
            ):
                raise ValueError("Document lengths do not fit the input tensors")

    batches, order = _order_step_documents(model, batches, context_group)
    if order is not None and sequence_lengths is not None:
        real_lengths = [n for lengths in sequence_lengths for n in lengths]
        sequence_lengths = [
            tuple(real_lengths[i] for i in indices) or (0,) for indices in order
        ]
    cp = dist.get_world_size(context_group) if context_group is not None else 1
    cp_rank = dist.get_rank(context_group) if context_group is not None else 0
    token_counts = [
        context_token_counts(
            batch,
            sequence_lengths[i]
            if sequence_lengths is not None
            else (
                batch.packed.physical_lengths
                if batch.packed
                else [batch.input_ids.size(1)] * batch.input_ids.size(0)
            ),
            cp,
            cp_rank,
            balance_causal=balances_causal_shards(model),
        )
        for i, batch in enumerate(batches)
    ]
    if order is not None:
        for i, indices in enumerate(order):
            if not indices:
                token_counts[i] = (token_counts[i][0], 0, 0)

    tracks = {1: "CPU training thread", 2: "CUDA training stream (event intervals)"}
    events: list[dict[str, Any]] = [
        {
            "ph": "M",
            "pid": 1,
            "tid": tid,
            "name": "thread_name",
            "args": {"name": tracks[tid]},
        }
        for name, tid in (("cpu", 1), ("cuda", 2))
        if name in names
    ]
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    events.append(
        {
            "ph": "M",
            "pid": 1,
            "tid": 0,
            "name": "process_name",
            "args": {"name": f"Loom rank {rank}"},
        }
    )

    def add_span(
        tid: int, name: str, start_us: float, duration_us: float, args: dict[str, Any]
    ) -> None:
        events.append(
            {
                "pid": 1,
                "tid": tid,
                "ph": "X",
                "cat": "loom",
                "name": name,
                "ts": start_us,
                "dur": duration_us,
                "args": args,
            }
        )

    stream = (
        torch.cuda.current_stream(batches[0].input_ids.device)
        if "cuda" in names
        else None
    )
    origin = perf_counter_ns()
    gpu_offset_us = alignment_error_us = None
    if stream is not None:
        stream.synchronize()
        anchor = torch.cuda.Event(enable_timing=True)
        before = perf_counter_ns()
        anchor.record(stream)
        anchor.synchronize()
        after = perf_counter_ns()
        # The GPU timestamp was recorded between these two host timestamps.
        gpu_offset_us = ((before + after) / 2 - origin) / 1000
        alignment_error_us = (after - before) / 2000

    counters = Counter()
    cuda_spans = []

    @contextmanager
    def observe(phase: str) -> Generator[None]:
        index = counters[phase]
        counters[phase] += 1
        args = {}
        if phase in {"forward", "backward"}:
            rows, width = batches[index].input_ids.shape
            physical, real, documents = token_counts[index]
            args = {
                "microbatch": index + 1,
                "sequences": documents,
                "width": physical // rows,
                "processed_tokens": physical,
            }
            if sequence_lengths is not None:
                args.update(
                    sequence_lengths=list(sequence_lengths[index]),
                    real_input_tokens=real,
                    padding_tokens=physical - real,
                )
        if stream is not None:
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record(stream)
        enter = perf_counter_ns()
        yield
        leave = perf_counter_ns()
        if stream is not None:
            end.record(stream)
            cuda_spans.append((phase, start, end, args))
        if "cpu" in names:
            add_span(
                1,
                f"loom.{phase}",
                (enter - origin) / 1000,
                (leave - enter) / 1000,
                args,
            )

    enter = perf_counter_ns()
    result = train_step(
        model,
        optimizer,
        batches,
        head_chunk_size=head_chunk_size,
        phase_observer=observe,
        context_group=context_group,
    )
    leave = perf_counter_ns()
    if stream is not None:
        stream.synchronize()
        for phase, start, end, args in cuda_spans:
            # CUDA reports FP32 milliseconds. Refer both ends to the same anchor
            # so rounding on a many-minute update preserves stream ordering.
            start_ms = anchor.elapsed_time(start)
            add_span(
                2,
                f"loom.{phase}",
                gpu_offset_us + 1000 * start_ms,
                1000 * (anchor.elapsed_time(end) - start_ms),
                args,
            )
    if "cpu" in names:
        summary = {
            "microbatches": len(batches),
            "global_target_tokens": result.target_tokens,
            "processed_tokens_this_rank": sum(n[0] for n in token_counts),
        }
        if sequence_lengths is not None:
            summary["real_input_tokens_this_rank"] = sum(n[1] for n in token_counts)
        if alignment_error_us is not None:
            summary["cpu_cuda_alignment_uncertainty_us"] = alignment_error_us
        add_span(
            1,
            "loom.train_step",
            (enter - origin) / 1000,
            (leave - enter) / 1000,
            summary,
        )
    events.sort(key=lambda e: (e.get("ts", -1), -e.get("dur", 0)))
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8") as out:
        json.dump(
            {"traceEvents": events, "displayTimeUnit": "ms"}, out, allow_nan=False
        )


def _nest_gpu_ranges(events: list[dict]) -> None:
    """Project nested Loom ranges onto each stream's actual CUDA work.

    Kineto projects the innermost user annotation per launch. That leaves
    holes in outer ranges when e.g. checkpoint replay is the first operation.
    Match launches by correlation ID, never by host/device clock proximity.
    """
    phases = {"loom.forward", "loom.backward", "loom.optimizer"}

    def outer(event: dict) -> bool:
        name = event["name"]
        return name in phases or name.startswith(("loom.layer.", "loom.head."))

    gpu: dict[int, list[dict]] = {}
    host = []
    for event in events:
        if event.get("ph") != "X":
            continue
        cat = event.get("cat")
        if cat in ("kernel", "gpu_memcpy", "gpu_memset"):
            correlation = event.get("args", {}).get("correlation")
            if correlation is not None:
                gpu.setdefault(correlation, []).append(event)
        elif cat in ("cuda_runtime", "cuda_driver") or (
            cat == "user_annotation" and outer(event)
        ):
            host.append(event)
    if not gpu:
        return

    active: list[dict] = []
    spans: dict[tuple[int, int, int], dict] = {}
    for event in sorted(host, key=lambda e: (e["ts"], -e["dur"])):
        active = [s for s in active if s["ts"] + s["dur"] > event["ts"]]
        if event["cat"] == "user_annotation":
            if "External id" in event.get("args", {}):
                active.append(event)
            continue
        for op in gpu.get(event.get("args", {}).get("correlation"), ()):
            for scope in active:
                # The top-level phase also covers autograd worker threads.
                if scope["tid"] != event["tid"] and scope["name"] not in phases:
                    continue
                key = (op["pid"], op["tid"], scope["args"]["External id"])
                start, end = op["ts"], op["ts"] + op["dur"]
                if key not in spans:
                    spans[key] = dict(
                        ph="X",
                        cat="gpu_user_annotation",
                        pid=key[0],
                        tid=key[1],
                        name=scope["name"],
                        ts=start,
                        dur=op["dur"],
                        args={"External id": key[2]},
                    )
                else:
                    span = spans[key]
                    end = max(end, span["ts"] + span["dur"])
                    span["ts"] = min(start, span["ts"])
                    span["dur"] = end - span["ts"]

    if spans:
        # Kineto pads each inner GPU annotation by one nanosecond on both
        # sides. Nest coincident starts in Perfetto without touching kernels.
        for span in spans.values():
            name = span["name"]
            margin = (
                0.007
                if name in phases
                else 0.003
                if name.endswith(".recompute")
                else 0.005
            )
            span["ts"] = round(span["ts"] - margin, 3)
            span["dur"] = round(span["dur"] + 2 * margin, 3)
        events[:] = [
            e for e in events if e.get("cat") != "gpu_user_annotation" or not outer(e)
        ]
        events[:0] = sorted(spans.values(), key=lambda e: (e["ts"], -e["dur"]))


def _layer_labels(events: list[dict]) -> None:
    """Annotate the busiest stream per GPU. Keep every stream's kernel events."""
    durations: dict[int, Counter] = defaultdict(Counter)
    for event in events:
        if event.get("cat") == "kernel" and event.get("ph") == "X":
            durations[event["pid"]][event["tid"]] += event["dur"]
    primary = {pid: streams.most_common(1)[0][0] for pid, streams in durations.items()}
    events[:] = [
        e
        for e in events
        if e.get("cat") not in ("user_annotation", "gpu_user_annotation")
        or (
            (
                e["name"].startswith("Optimizer.step#")
                or (
                    e["name"].startswith(("loom.layer.", "loom.head."))
                    and e["name"].endswith((".forward", ".backward"))
                )
            )
            and (e["cat"] == "user_annotation" or e["tid"] == primary.get(e["pid"]))
        )
    ]


def _export_ranges(source: Path, target: Path, labels: str) -> None:
    with source.open("rb") as f:
        trace = json.load(f)
    _nest_gpu_ranges(trace["traceEvents"])
    if labels == "layers":
        _layer_labels(trace["traceEvents"])
    opener = gzip.open if target.suffix == ".gz" else open
    with opener(target, "wt", encoding="utf-8") as out:
        out.write(json.dumps(trace, separators=(",", ":")))


def capture_trace(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    batches: Sequence[Microbatch],
    *,
    path: str | Path,
    head_chunk_size: int | None = None,
    activities: str | Iterable[str] = ("cpu", "cuda"),
    with_stack: bool = False,
    context_group: dist.ProcessGroup | None = None,
    mode: str = "operators",
    labels: str = "layers",
    sequence_lengths: Sequence[Sequence[int]] | None = None,
) -> None:
    """Run one update on all ranks. Each caller supplies a distinct trace path."""
    path = Path(path)
    if not path.name.endswith((".json", ".json.gz")):
        raise ValueError("Trace path must end in .json or .json.gz")
    if isinstance(activities, str):
        activities = activities.split(",")
    names = {name.strip().lower() for name in activities}
    if not names or not names <= {"cpu", "cuda"}:
        raise ValueError("Choose cpu, cuda, or cpu,cuda trace activities")
    if not batches:
        raise ValueError("Trace capture requires at least one microbatch")
    if "cuda" in names and batches[0].input_ids.device.type != "cuda":
        raise ValueError("CUDA profiling requires CUDA inputs")
    if with_stack and "cpu" not in names:
        raise ValueError("Stack capture requires the cpu trace activity")
    path.parent.mkdir(parents=True, exist_ok=True)
    if mode == "phases":
        if with_stack:
            raise ValueError("Stack capture requires operators trace mode")
        with TemporaryDirectory(dir=path.parent) as staging:
            trace = Path(staging) / path.name
            _capture_phases(
                model,
                optimizer,
                batches,
                head_chunk_size,
                names,
                sequence_lengths,
                trace,
                context_group,
            )
            trace.replace(path)
        return
    if labels not in ("layers", "all"):
        raise ValueError("Trace labels must be layers or all")
    if mode != "operators":
        raise ValueError("Trace mode must be operators or phases")
    requested = {getattr(ProfilerActivity, name.upper()) for name in names}
    if not requested <= supported_activities():
        raise RuntimeError(
            f"PyTorch profiler lacks support for {names}; CUDA traces need CUPTI"
        )

    # In PyTorch 2.9 verbose Kineto adds a Call stack field directly to CPU ops.
    experimental = (
        torch.profiler._ExperimentalConfig(verbose=True) if with_stack else None
    )
    with (
        profile(
            activities=requested,
            with_stack=with_stack,
            experimental_config=experimental,
        ) as profiler,
        record_adapter_ranges() if "cpu" in names else nullcontext(),
        _decoder_ranges(model) if "cpu" in names else nullcontext() as observe,
    ):
        train_step(
            model,
            optimizer,
            batches,
            head_chunk_size=head_chunk_size,
            trace_phases="cpu" in names,
            phase_observer=observe,
            context_group=context_group,
        )
    with TemporaryDirectory(dir=path.parent) as staging:
        trace = Path(staging) / path.name
        if "cpu" in names and ("cuda" in names or labels == "layers"):
            raw = Path(staging) / "kineto.json"
            profiler.export_chrome_trace(str(raw))
            _export_ranges(raw, trace, labels)
        else:
            profiler.export_chrome_trace(str(trace))
        trace.replace(path)
