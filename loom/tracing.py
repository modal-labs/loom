"""Export an extra optimizer update as a Perfetto-readable Chrome trace."""

from collections.abc import Iterable, Sequence
from collections import Counter
from contextlib import contextmanager, nullcontext
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import torch
from torch import nn
from torch.profiler import ProfilerActivity, profile, supported_activities

from .engine import Microbatch, train_step


# Autograd can execute backward and checkpoint recomputation on worker threads.
_cpu_operator_traces: set[object] = set()


def adapter_range(name: str):
    """Label adapter compute only during a CPU operator trace."""
    if _cpu_operator_traces:
        return torch.profiler.record_function(f"loom.lora.{name}")
    return nullcontext()


def _capture_phases(
    model, optimizer, batches, head_chunk_size, names, sequence_lengths, path
):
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
            if len(lengths) != len(physical) or any(
                n < 1 or n > cap for n, cap in zip(lengths, physical)
            ):
                raise ValueError("Document lengths do not fit the input tensors")

    tracks = {1: "CPU training thread", 2: "CUDA training stream (event intervals)"}
    events = [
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

    def add_span(tid, name, start_us, duration_us, args):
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
    def observe(phase):
        index = counters[phase]
        counters[phase] += 1
        args = {}
        if phase in {"forward", "backward"}:
            rows, width = batches[index].input_ids.shape
            args = {
                "microbatch": index + 1,
                "sequences": len(batches[index].packed.physical_lengths)
                if batches[index].packed is not None
                else rows,
                "width": width,
                "processed_tokens": rows * width,
            }
            if sequence_lengths is not None:
                lengths = sequence_lengths[index]
                args.update(
                    sequence_lengths=list(lengths),
                    real_input_tokens=sum(lengths),
                    padding_tokens=rows * width - sum(lengths),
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
            "processed_tokens_this_rank": sum(b.input_ids.numel() for b in batches),
        }
        if sequence_lengths is not None:
            summary["real_input_tokens_this_rank"] = sum(map(sum, sequence_lengths))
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


def capture_trace(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    batches: Sequence[Microbatch],
    *,
    path: str | Path,
    head_chunk_size: int = 0,
    activities: str | Iterable[str] = ("cpu", "cuda"),
    with_stack: bool = False,
    mode: str = "operators",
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
            )
            trace.replace(path)
        return
    if mode != "operators":
        raise ValueError("Trace mode must be operators or phases")
    requested = {getattr(ProfilerActivity, name.upper()) for name in names}
    if not requested <= supported_activities():
        raise RuntimeError(
            f"PyTorch profiler lacks support for {names}; CUDA traces need CUPTI"
        )

    # In PyTorch 2.9 verbose Kineto adds a Call stack field directly to CPU ops.
    extra = {}
    if with_stack:
        extra["experimental_config"] = torch.profiler._ExperimentalConfig(verbose=True)
    with profile(activities=requested, with_stack=with_stack, **extra) as profiler:
        if "cpu" in names:
            _cpu_operator_traces.add(profiler)
        try:
            train_step(
                model,
                optimizer,
                batches,
                head_chunk_size=head_chunk_size,
                trace_phases="cpu" in names,
            )
        finally:
            _cpu_operator_traces.discard(profiler)
    with TemporaryDirectory(dir=path.parent) as staging:
        trace = Path(staging) / path.name
        profiler.export_chrome_trace(str(trace))
        trace.replace(path)
