"""Expert scatter destinations and input packing for grouped projections."""

from __future__ import annotations

import torch
from torch import Tensor

from loom.numerics import DType

from ...blockscaled.rows import cast_mxfp8_rows
from ...rounding import RoundingDraws
from ..weights.blockscaled import NativePeerWeight
from .projection import PackedRows, project


def _validate(
    rows: Tensor,
    cu: Tensor,
    shape: tuple[int, ...],
    slots: Tensor | None,
    out: Tensor,
    residual: Tensor | None = None,
    bias: Tensor | None = None,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> None:
    e, n, k = shape
    m = rows.size(0)
    if (
        rows.shape != (m, k)
        or rows.dtype != dtype
        or cu.shape != (e + 1,)
        or cu.dtype != torch.int32
        or out.ndim != 2
        or out.size(1) != n
        or not m <= out.size(0) < 2**31 - 1
        or out.dtype != torch.bfloat16
        or not rows.is_cuda
        or any(
            t.device != rows.device or not t.is_contiguous() for t in (rows, cu, out)
        )
    ):
        raise ValueError("invalid scatter GEMM operands, offsets or slot capacity")

    def check(t: Tensor | None, shape: tuple[int, ...], dtype: torch.dtype) -> None:
        if t is not None and (
            t.shape != shape
            or t.dtype != dtype
            or t.device != rows.device
            or not t.is_contiguous()
        ):
            raise ValueError(
                f"expected a contiguous {dtype} scatter operand of shape {shape}"
            )

    check(slots, (m,), torch.int32)
    check(residual, (m, n), torch.bfloat16)
    check(bias, (e, n), torch.bfloat16)
    if bias is not None and bias.requires_grad:
        raise ValueError("expected a frozen expert bias")


@torch.no_grad()
def scatter(
    rows: Tensor | PackedRows,
    cu: Tensor,
    bank: Tensor | NativePeerWeight,
    slots: Tensor | None,
    out: Tensor,
    residual: Tensor | None = None,
    bias: Tensor | None = None,
) -> PackedRows | None:
    """Project expert rows into peer slots, or in expert order for local replay.

    Nonnegative slots are unique. A slot of -1 skips a padded route. The caller
    owns peer synchronization. Keep the exact packed input for router gradients
    when the saved preactivation would change rounding on replay.
    """
    if isinstance(bank, Tensor):
        if (
            bank.ndim != 3
            or bank.dtype != torch.bfloat16
            or bank.size(1) % 8
            or bank.size(2) % 8
            or not (bank.is_contiguous() or bank.mT.is_contiguous())
            or not bank.is_cuda
            or torch.cuda.get_device_capability(bank.device)[0] not in (9, 10)
        ):
            raise ValueError("expected Hopper or Blackwell BF16 expert weights")
        weight = bank.mT
    else:
        weight = bank.forward_operand
    if bank.device != out.device:
        raise ValueError("expert bank and output must be on the same GPU")
    if isinstance(rows, Tensor):
        _validate(rows, cu, bank.shape, slots, out, residual, bias)
        if not rows.size(0):
            return None
        if isinstance(bank, NativePeerWeight):
            rows = bank.pack_rows(rows, cu)
    else:
        assert isinstance(bank, NativePeerWeight)
        q, _, outer = rows
        e, n, k = bank.shape
        fp8 = bank.activation_format == DType.MXFP8
        dtype = torch.float8_e4m3fn if fp8 else torch.float4_e2m1fn_x2
        _validate(
            q,
            cu,
            (e, n, k + bank.k_padding if fp8 else k // 2),
            slots,
            out,
            residual,
            bias,
            dtype=dtype,
        )
        if (outer is not None) != (bank.weight_format == DType.NVFP4):
            raise ValueError("only NVFP4 activations require an outer scale")
        if not q.size(0):
            return None
    with torch.cuda.device(bank.device):
        project(rows, weight, cu, out, slots=slots, residual=residual, bias=bias)
    return rows if isinstance(rows, tuple) else None


@torch.no_grad()
def scatter_input_grad(
    grad: Tensor,
    cu: Tensor,
    bank: NativePeerWeight,
    slots: Tensor,
    peer_tensor: Tensor,
    *,
    scales: Tensor | None = None,
    rounding: RoundingDraws | None = None,
) -> None:
    """Project each routed output gradient through the frozen MXFP8 transpose.

    Supply E4M3 codes and their ragged E8M0 scales when the producer emits MXFP8.
    Each nonnegative slot names a unique row of the BF16 peer mapping. A slot
    of -1 discards a padded route. The caller publishes and fences the mapping.
    """
    experts, k, n = bank.shape
    m = grad.size(0)
    if bank.device != grad.device:
        raise ValueError("expert bank and gradients must be on the same GPU")
    dtype = torch.bfloat16 if scales is None else torch.float8_e4m3fn
    _validate(grad, cu, (experts, n, k), slots, peer_tensor, dtype=dtype)
    if scales is not None and (
        scales.dtype != torch.float8_e8m0fnu
        or scales.shape
        != (1, (m + 127) // 128 + experts - 1, (k + 127) // 128, 32, 4, 4)
        or scales.device != grad.device
        or not scales.is_contiguous()
    ):
        raise ValueError(
            "expected QuACK ragged E8M0 scales for the prequantized gradient"
        )
    if m == 0:
        return
    with torch.cuda.device(grad.device):
        q, scales = (
            cast_mxfp8_rows(grad, cu, rounding=rounding)
            if scales is None
            else (grad, scales)
        )
        weight = bank.materialize_adjoint(cu=cu)
        project(
            (q, scales, None), weight, cu, peer_tensor, slots=slots, input_grad=True
        )
