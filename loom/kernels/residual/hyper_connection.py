"""Gated updates and input gradients for parallel BF16 residual streams."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra.cuda import libdevice

from ..autograd import Function, FunctionCtx
from ..triton_utils import next_power_of_2


def checked_stream_width(streams: int, hidden_size: int) -> int:
    # The full-width kernels cover a token without padding either axis.
    width = streams * hidden_size
    if not (
        0 < streams <= width <= 16384
        and streams.bit_count() == hidden_size.bit_count() == 1
    ):
        raise ValueError(
            "Residual stream count and hidden size must be positive powers of two "
            f"with a total width at most 16384, got {streams} x {hidden_size}"
        )
    return width


@triton.jit
def _activate(
    pre: tl.tensor,
    act: tl.tensor,
    gates: tl.tensor,
    grad: tl.tensor,
    S: tl.constexpr,
    K: tl.constexpr,
    WIDTH: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, next_power_of_2(K))
    idx = row * WIDTH + col
    a = row * K + col
    # Match ATen's FP32 exponential, division and SiLU backward FMA after BF16 scaling.
    x = tl.load(pre + idx, col < K, 0.0).to(tl.float32)
    x = (x / S).to(tl.bfloat16).to(tl.float32)
    den = 1.0 + libdevice.exp(-x)
    if grad is None:
        tl.store(act + a, tl.div_rn(x, den), col < K)
    else:
        sig = tl.div_rn(1.0, den)
        dy = tl.load(act + a, col < K, 0.0).to(tl.float32)
        dpre = (dy * sig * (1.0 + x * (1.0 - sig))).to(tl.bfloat16)
        tl.store(grad + idx, dpre.to(tl.float32) / S, col < K)
    if WIDTH > K and (gates is not None or grad is not None):
        j = tl.arange(0, next_power_of_2(WIDTH - K))
        h = row * WIDTH + K + j
        gate = row * S + j
        val = tl.load(pre + h, j < S, 0.0).to(tl.float32)
        z = (val / S).to(tl.bfloat16).to(tl.float32)
        g = tl.div_rn(1.0, 1.0 + libdevice.exp(-z)).to(tl.bfloat16)
        if grad is None:
            tl.store(gates + gate, g * 2.0, j < S)
        elif gates is None:
            tl.store(grad + h, 0.0, j < WIDTH - K)
        else:
            di = tl.load(gates + gate, j < S, 0.0)
            # sigmoid_backward rounds after each BF16 operation.
            dgate = (
                (2.0 * di).to(tl.bfloat16)
                * (1.0 - g.to(tl.float32)).to(tl.bfloat16)
                * g
            )
            tl.store(
                grad + h, tl.where(j < S, dgate.to(tl.float32) / S, 0.0), j < WIDTH - K
            )


def activate(
    pre: Tensor, rank: int, streams: int, *, inject: bool
) -> tuple[Tensor, Tensor | None]:
    """Apply SiLU to the low-rank channels and twice sigmoid to the write gates."""
    shape = pre.shape[:-1]
    width = pre.size(-1)
    act = pre.new_empty((*shape, rank))
    gates = pre.new_empty((*shape, streams)) if inject else None
    _activate[(pre.numel() // width,)](
        pre, act, gates, None, streams, rank, width, num_warps=1, enable_fp_fusion=True
    )
    return act, gates


def activate_grad(pre: Tensor, da: Tensor, di: Tensor | None, streams: int) -> Tensor:
    """Combine both adjoints into a padded matrix for the down projection."""
    width = pre.size(-1)
    rank = da.size(-1)
    grad = pre.new_empty(pre.shape)
    if di is not None:
        di = di.contiguous()
    _activate[(pre.numel() // width,)](
        pre, da, di, grad, streams, rank, width, num_warps=1, enable_fp_fusion=True
    )
    return grad


@triton.jit
def _inject(
    streams: tl.tensor,
    update: tl.tensor,
    gates: tl.tensor,
    out: tl.tensor,
    dg: tl.tensor,
    S: tl.constexpr,
    D: tl.constexpr,
) -> None:
    token = tl.program_id(0).to(tl.int64)
    stream = tl.arange(0, S)
    col = tl.arange(0, D)
    rows = token * S + stream
    idx = rows[:, None] * D + col[None, :]
    values = tl.load(streams + idx)
    u = tl.load(update + token * D + col)
    g = tl.load(gates + rows)
    if dg is None:
        tl.store(out + idx, values + g[:, None] * u[None, :])
    else:
        # Both adjoints use the same full-width output gradient.
        gate_grad = tl.sum((values * u[None, :]).to(tl.float32), 1)
        update_grad = tl.sum((values * g[:, None]).to(tl.float32), 0)
        tl.store(dg + rows, gate_grad)
        tl.store(out + token * D + col, update_grad)


class _Inject(Function):
    @staticmethod
    def forward(
        ctx: FunctionCtx[Tensor, Tensor], hidden: Tensor, update: Tensor, gates: Tensor
    ) -> Tensor:
        ctx.save_for_backward(update, gates)
        out = torch.empty_like(hidden)
        # Round the product to BF16 before adding the residual.
        _inject[(gates.numel() // gates.size(-1),)](
            hidden,
            update,
            gates,
            out,
            None,
            gates.size(-1),
            update.size(-1),
            enable_fp_fusion=False,
        )
        return out

    @staticmethod
    def backward(
        ctx: FunctionCtx[Tensor, Tensor], grad: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        update, gates = ctx.saved_tensors
        return grad, *inject_grad(grad, update, gates)


def inject_grad(grad: Tensor, update: Tensor, gates: Tensor) -> tuple[Tensor, Tensor]:
    du, dg = torch.empty_like(update), torch.empty_like(gates)
    _inject[(gates.numel() // gates.size(-1),)](
        grad.contiguous(),
        update,
        gates,
        du,
        dg,
        gates.size(-1),
        update.size(-1),
        enable_fp_fusion=False,
    )
    return du, dg


def can_fuse_inject(hidden: Tensor, update: Tensor, gates: Tensor) -> bool:
    """Validate the residual write and check for the CUDA BF16 layout."""
    width = checked_stream_width(gates.size(-1), update.size(-1))
    if (
        hidden.numel() == 0
        or hidden.shape != (*update.shape[:-1], width)
        or hidden.shape[:-1] != gates.shape[:-1]
    ):
        raise ValueError(
            f"Incompatible residual shapes {hidden.shape}, {update.shape}, {gates.shape}"
        )
    return (
        hidden.is_cuda
        and hidden.device == update.device == gates.device
        and hidden.dtype == update.dtype == gates.dtype == torch.bfloat16
    )


def inject(hidden: Tensor, update: Tensor, gates: Tensor | None) -> Tensor:
    """Write the same update back to each residual stream with its own gate."""
    assert gates is not None
    if can_fuse_inject(hidden, update, gates):
        return _Inject.apply(
            hidden.contiguous(), update.contiguous(), gates.contiguous()
        )
    return hidden + (gates.unsqueeze(-1) * update.unsqueeze(-2)).flatten(-2)


@triton.jit
def _read_stream(
    hidden: tl.tensor,
    update: tl.tensor,
    gates: tl.tensor,
    row: tl.tensor,
    col: tl.tensor,
    S: tl.constexpr,
    D: tl.constexpr,
) -> tl.tensor:
    h = tl.load(hidden + row * D + col)
    if update is not None:
        h += tl.load(gates + row) * tl.load(update + (row // S) * D + col)
    return h


@triton.jit
def _stream_grad(
    hidden: tl.tensor,
    update: tl.tensor,
    gates: tl.tensor,
    gain: tl.tensor,
    inv: tl.tensor,
    logits: tl.tensor,
    projected: tl.tensor,
    mixed: tl.tensor,
    residual: tl.tensor,
    out: tl.tensor,
    partials: tl.tensor,
    rows: int,
    S: tl.constexpr,
    D: tl.constexpr,
) -> None:
    # The grid is a multiple of S, so every iteration sees the same gain.
    pid = tl.program_id(0)
    col = tl.arange(0, D)
    w = tl.load(gain + (pid % S) * D + col).to(tl.float32) + 1.0
    repeats = 1
    if partials is not None:
        acc = tl.zeros((D,), tl.float32)
        repeats = tl.cdiv(rows - pid, tl.num_programs(0))
    # Pipeline the gain reduction, allowing up to 96 KiB for four BF16
    # rows per stage. Wider streams run without prefetching.
    stages: tl.constexpr = 3 if D <= 4096 else 1
    for i in tl.range(repeats, num_stages=stages):
        row = (pid + i * tl.num_programs(0)).to(tl.int64)
        idx = row * D + col
        x = _read_stream(hidden, update, gates, row, col, S, D).to(tl.float32)
        r = tl.load(inv + row)
        gate = tl.sigmoid(tl.load(logits + idx).to(tl.float32)).to(tl.bfloat16)
        dy = (tl.load(mixed + (row // S) * D + col).to(tl.float32) / S).to(tl.bfloat16)
        # Combine the two BF16 paths once, before either RMSNorm adjoint.
        dx = (tl.load(projected + idx) + dy * gate).to(tl.float32)
        if partials is not None:
            acc += dx * (x * r)
        if out is not None:
            dx = dx * w
            dot = tl.sum(dx * x, 0) / D
            dh = (dx * r - x * (dot * (r * r * r))).to(tl.bfloat16)
            tl.store(out + idx, dh + tl.load(residual + idx))
    if partials is not None:
        tl.store(partials + pid * D + col, acc)


def stream_grad(
    hidden: Tensor,
    update: Tensor | None,
    gates: Tensor | None,
    gain: Tensor,
    inv: Tensor,
    logits: Tensor,
    projected: Tensor,
    mixed: Tensor,
    residual: Tensor | None,
    *,
    need_gain_grad: bool,
) -> tuple[Tensor | None, Tensor | None]:
    """Share the wide reads between the residual and gain gradients."""
    out = torch.empty_like(hidden) if residual is not None else None
    d = mixed.size(-1)
    streams = hidden.size(-1) // d
    tokens = mixed.numel() // d
    # Bound temporary storage and reduce FP32 partials in a fixed order.
    blocks = min(tokens, 1024) if need_gain_grad else tokens
    partials = (
        hidden.new_empty((blocks, hidden.size(-1)), dtype=torch.float32)
        if need_gain_grad
        else None
    )
    _stream_grad[(blocks * streams,)](
        hidden,
        update,
        gates,
        gain.contiguous(),
        inv,
        logits,
        projected,
        mixed.contiguous(),
        residual.contiguous() if residual is not None else None,
        out,
        partials,
        inv.numel(),
        streams,
        d,
        num_warps=8 if need_gain_grad and d >= 2048 else 4,
        enable_fp_fusion=False,
    )
    return out, partials.sum(0).to(gain.dtype) if partials is not None else None


@triton.jit
def _normalize(
    hidden: tl.tensor,
    gain: tl.tensor,
    inv: tl.tensor,
    out: tl.tensor,
    update: tl.tensor,
    gates: tl.tensor,
    injected: tl.tensor,
    EPS: tl.constexpr,
    S: tl.constexpr,
    D: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, D)
    idx = row * D + col
    h = _read_stream(hidden, update, gates, row, col, S, D)
    if update is not None:
        tl.store(injected + idx, h)
    x = h.to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, 0) / D + EPS)
    w = tl.load(gain + (row % S) * D + col).to(tl.float32) + 1.0
    tl.store(inv + row, r)
    tl.store(out + idx, (x * r * w).to(tl.bfloat16))


def normalize(
    hidden: Tensor,
    gain: Tensor,
    streams: int,
    eps: float,
    update: Tensor | None,
    gates: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor]:
    """RMS-normalize each stream and scale it by one plus its gain."""
    d = hidden.size(-1) // streams
    out = torch.empty_like(hidden)
    inv = hidden.new_empty((*hidden.shape[:-1], streams, 1), dtype=torch.float32)
    injected = torch.empty_like(hidden) if update is not None else None
    _normalize[(inv.numel(),)](
        hidden,
        gain.contiguous(),
        inv,
        out,
        update,
        gates,
        injected,
        eps,
        streams,
        d,
        enable_fp_fusion=False,
    )
    return hidden if injected is None else injected, out, inv


def _mix_tile(streams: int, d: int) -> tuple[int, int]:
    # Keep the reduction over streams local to a lane. Four warps cover
    # 1024 BF16 channels with 16-byte loads. Keep their reduction tree on
    # narrower rows, where splitting into single warps changes rounding.
    if d < 1024:
        return d, 4
    return max(256, 1024 // streams), 1


@triton.jit
def _mix_tile_indices(
    D: tl.constexpr, BLOCK: tl.constexpr
) -> tuple[tl.tensor, tl.tensor]:
    pid = tl.program_id(0)
    token = (pid // (D // BLOCK)).to(tl.int64)
    col = pid % (D // BLOCK) * BLOCK + tl.arange(0, BLOCK)
    return token, col


@triton.jit
def _mix(
    x: tl.tensor,
    logits: tl.tensor,
    out: tl.tensor,
    S: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    token, col = _mix_tile_indices(D, BLOCK)
    idx = (token * S + tl.arange(0, S))[:, None] * D + col[None, :]
    gate = tl.sigmoid(tl.load(logits + idx).to(tl.float32)).to(tl.bfloat16)
    # Round each gated stream to BF16 before averaging.
    y = (tl.load(x + idx).to(tl.float32) * gate.to(tl.float32)).to(tl.bfloat16)
    tl.store(out + token * D + col, (tl.sum(y.to(tl.float32), 0) / S).to(tl.bfloat16))


def mix(x: Tensor, logits: Tensor, streams: int) -> Tensor:
    """Average the streams, each gated by the sigmoid of its logits."""
    d = x.size(-1) // streams
    out = x.new_empty((*x.shape[:-1], d))
    block, warps = _mix_tile(streams, d)
    _mix[(out.numel() // block,)](
        x, logits, out, streams, d, block, num_warps=warps, enable_fp_fusion=False
    )
    return out


@triton.jit
def _gate_grad(
    hidden: tl.tensor,
    update: tl.tensor,
    gates: tl.tensor,
    gain: tl.tensor,
    inv: tl.tensor,
    logits: tl.tensor,
    mixed: tl.tensor,
    out: tl.tensor,
    normalized: tl.tensor,
    S: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    token, col = _mix_tile_indices(D, BLOCK)
    stream = tl.arange(0, S)
    rows = token * S + stream
    idx = rows[:, None] * D + col[None, :]
    # Rebuild the normalized streams with the forward pass's rounding.
    w = tl.load(gain + stream[:, None] * D + col[None, :]).to(tl.float32) + 1.0
    h = tl.load(hidden + idx)
    if update is not None:
        h += tl.load(gates + rows)[:, None] * tl.load(update + token * D + col)[None, :]
    x = h.to(tl.float32) * tl.load(inv + rows)[:, None]
    x = (x * w).to(tl.bfloat16)
    if normalized is not None:
        tl.store(normalized + idx, x)
    gate = tl.sigmoid(tl.load(logits + idx).to(tl.float32)).to(tl.bfloat16)
    gate = gate.to(tl.float32)
    dy = (tl.load(mixed + token * D + col).to(tl.float32) / S).to(tl.bfloat16)
    dg = (dy.to(tl.float32)[None, :] * x.to(tl.float32)).to(tl.bfloat16)
    slope = ((1.0 - gate).to(tl.bfloat16).to(tl.float32) * gate).to(tl.bfloat16)
    tl.store(out + idx, (dg.to(tl.float32) * slope.to(tl.float32)).to(tl.bfloat16))


def gate_grad(
    hidden: Tensor,
    update: Tensor | None,
    gates: Tensor | None,
    gain: Tensor,
    inv: Tensor,
    logits: Tensor,
    mixed: Tensor,
    *,
    keep_normalized: bool,
) -> tuple[Tensor, Tensor | None]:
    """Differentiate mix with respect to its logits from the unnormalized streams."""
    d = mixed.size(-1)
    out = torch.empty_like(hidden)
    normalized = torch.empty_like(hidden) if keep_normalized else None
    streams = hidden.size(-1) // d
    block, warps = _mix_tile(streams, d)
    _gate_grad[(mixed.numel() // block,)](
        hidden,
        update,
        gates,
        gain.contiguous(),
        inv,
        logits,
        mixed.contiguous(),
        out,
        normalized,
        streams,
        d,
        block,
        num_warps=warps,
        enable_fp_fusion=False,
    )
    return out, normalized
