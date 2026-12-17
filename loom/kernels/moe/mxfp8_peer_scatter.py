"""Blackwell MXFP8 expert input gradient with a direct peer scatter4 epilogue."""

from __future__ import annotations

import torch
from quack.cute_dsl_utils import get_max_active_clusters
from quack.gemm_config import blockscaled_default_config
from quack.gemm_tvm_ffi_utils import make_scheduler_args, make_varlen_args
from torch import Tensor

from ...numerics import DType
from ..rounding_rng import RoundingReservation, SeedGenerator
from .blockscaled import NativeNVFP4Weight, NativePeerWeight
from .inkling_dequant_cuda import cast_mxfp8_rows
from .nvfp4_peer_scatter import _compile


@torch.no_grad()
def scatter_input_grad(
    grad: Tensor,
    cu: Tensor,
    bank: NativePeerWeight,
    slots: Tensor,
    peer_tensor: Tensor,
    *,
    scales: Tensor | None = None,
    rounding: RoundingReservation | None = None,
    weight_rng: SeedGenerator | None = None,
) -> None:
    """Project each routed output gradient through the frozen MXFP8 transpose.

    Supply E4M3 codes and their ragged E8M0 scales when the producer emits MXFP8.
    Each nonnegative slot names a unique row of the BF16 peer mapping. A slot
    of -1 discards a padded route. The caller publishes and fences the mapping.
    """
    experts, k, n = bank.shape
    m = grad.size(0)
    if (
        grad.shape != (m, k)
        or grad.dtype != (torch.bfloat16 if scales is None else torch.float8_e4m3fn)
        or cu.shape != (experts + 1,)
        or slots.shape != (m,)
        or cu.dtype != torch.int32
        or slots.dtype != torch.int32
        or peer_tensor.ndim != 2
        or peer_tensor.size(1) != n
        or not m <= peer_tensor.size(0) < 2**31 - 1
        or peer_tensor.dtype != torch.bfloat16
        or bank.device != grad.device
        or any(
            t.device != grad.device or not t.is_contiguous()
            for t in (grad, cu, slots, peer_tensor)
        )
    ):
        raise ValueError(
            "invalid MXFP8 scatter gradient operands, expert offsets or slot table"
        )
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
        if isinstance(bank, NativeNVFP4Weight) and bank.routed_rng is not None:
            from .nvfp4_routed_adjoint import routed_nvfp4_adjoint

            routed_nvfp4_adjoint(
                q,
                scales,
                cu,
                bank,
                bank.routed_rng,
                gate=True,
                slots=slots,
                out=peer_tensor,
            )
            return
        capability = torch.cuda.get_device_capability(grad.device)
        config = blockscaled_default_config(m, n, capability[0])
        # A 192-column tile reduces scatter4 epilogue time on large, aligned
        # banks. Retain QuACK's small-matrix tile and avoid adding an N tail.
        tile_n = 192 if m >= 32768 and n % 192 == 0 else config.tile_n
        fn, arguments = _compile(
            capability,
            peer_tensor.size(0),
            config.tile_m,
            tile_n,
            config.cluster_m,
            False,
            fmt=DType.MXFP8,
        )
        weight = bank.materialize_adjoint(rounding_rng=weight_rng)
        fn(
            q,
            weight.qdata,
            None,
            None,
            arguments(dstrow=slots, dest=peer_tensor[:m]),
            make_scheduler_args(
                get_max_active_clusters(config.cluster_m), config.max_swizzle_size, None
            ),
            make_varlen_args(cu, None, None),
            scales,
            weight.scale,
        )
