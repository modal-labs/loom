"""Pipeline NVLink gathers with expert gate/up GEMMs on the caller stream."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from torch import Tensor

from ..triton_utils import next_power_of_2

DEFAULT_GATE_CHUNK_ROWS = 32768


@triton.jit
def _chunk_offsets(
    CU: tl.tensor,
    LOCAL_CU: tl.tensor,
    M: tl.tensor,
    CHUNK: tl.constexpr,
    E: tl.constexpr,
    WIDTH: tl.constexpr,
) -> None:
    chunk = tl.program_id(0)
    cols = tl.arange(0, WIDTH)
    begin = chunk * CHUNK
    cu = tl.load(CU + cols, cols <= E, 0)
    local_cu = tl.minimum(tl.maximum(cu - begin, 0), tl.minimum(CHUNK, M - begin))
    tl.store(LOCAL_CU + chunk * (tl.cdiv(E + 1, 4) * 4) + cols, local_cu, cols <= E)


@dataclass
class GateWave:
    rows: slice
    cu: Tensor
    ready: torch.cuda.Event


def stage_waves[T](
    cu: Tensor,
    m: int,
    chunk_rows: int,
    stream: torch.cuda.Stream,
    gather: Callable[[slice, Tensor], T],
) -> Iterator[tuple[GateWave, T]]:
    """Clip expert boundaries on device and signal each wave independently."""
    if chunk_rows < 1:
        raise ValueError("gate_chunk_rows must be positive or None")
    consumer = torch.cuda.current_stream(cu.device)
    stream.wait_stream(consumer)
    chunks = triton.cdiv(m, chunk_rows)
    e = cu.numel() - 1
    with torch.cuda.stream(stream):
        # Each QuACK offset vector must start on a 16-byte boundary.
        offsets = cu.new_empty((chunks, triton.cdiv(e + 1, 4) * 4))[:, : e + 1]
        _chunk_offsets[(chunks,)](cu, offsets, m, chunk_rows, e, next_power_of_2(e + 1))
    offsets.record_stream(consumer)
    for i in range(chunks):
        rows = slice(i * chunk_rows, min((i + 1) * chunk_rows, m))
        with torch.cuda.stream(stream):
            local = offsets[i]
            value = gather(rows, local)
            ready = stream.record_event()
        yield GateWave(rows, local, ready), value


type GateWaves = Iterator[tuple[GateWave, None]]


def project_waves(
    x: Tensor,
    width: int,
    waves: GateWaves,
    project: Callable[[Tensor, Tensor, Tensor], None],
) -> Tensor:
    """Write one contiguous preactivation. Backward uses the original expert boundaries."""
    out = x.new_empty((x.size(0), width))
    stream = torch.cuda.current_stream(x.device)
    for wave, _ in waves:
        stream.wait_event(wave.ready)
        project(x[wave.rows], wave.cu, out[wave.rows])
    return out
