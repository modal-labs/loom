"""Block-scaled grouped down projection with local or peer stores."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

import torch
from cutlass import BFloat16, Float4E2M1FN, Float8E4M3FN, Float8E8M0FNU, Float32, Int32
from quack.cute_dsl_utils import get_max_active_clusters
from quack.epilogue.frontend import gemm_epilogue
from quack.epilogue.math import F2
from quack.epilogue.ops import ColVecLoad, RowVecLoad, TileStore
from quack.gemm_config import blockscaled_default_config
from quack.gemm_runtime.host import FakeArgCtx
from quack.gemm_tvm_ffi_utils import (
    compile_gemm_kernel,
    make_fake_gemm_tensors,
    make_fake_scheduler_args,
    make_fake_sf_tensor,
    make_fake_varlen_args,
    make_scheduler_args,
    make_varlen_args,
)
from quack.rounding import RoundingMode

from loom.numerics import DType

from ...blockscaled_cast import cast_mxfp8_rows, cast_nvfp4_rows
from ...quack import round_bf16
from ..weights.blockscaled import NativeNVFP4Weight, NativePeerWeight
from ..weights.mx_cast import cast_mxfp4_rows
from .scatter_gemm import _ScatterTile

PackedDown = tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]


@lru_cache(maxsize=32)
def _compile(
    capability: tuple[int, int],
    capacity: int | None,
    tile_m: int,
    tile_n: int,
    cluster_m: int,
    with_residual: bool,
    *,
    fmt: DType,
    with_bias: bool = False,
    activation_format: DType,
) -> tuple[Callable[..., None], type]:
    nvfp4 = fmt == DType.NVFP4
    ops = {
        "outer": ColVecLoad("outer"),
        "bias": RowVecLoad("bias"),
        "dstrow": ColVecLoad("dstrow"),
    }
    store = TileStore("dest") if capacity is None else _ScatterTile(capacity)

    @gemm_epilogue(outputs=(store,), ops=ops)
    def scatter(
        acc: F2,
        dstrow: F2 | None = None,
        c: F2 | None = None,
        outer: F2 | None = None,
        bias: F2 | None = None,
    ) -> dict[str, F2]:
        # Match the BF16 projection, expert bias and LoRA addition in order.
        x = acc * outer if outer is not None else acc
        if bias is not None:
            x = round_bf16(x) + bias
        if c is not None:
            x = round_bf16(x) + c
        return {"dest": x}

    args = []
    if capacity is not None:
        args.append(("dstrow", "col"))
    if with_residual:
        args.append(("c", "c"))
    if nvfp4:
        args.append(("outer", "col"))
    if with_bias:
        args.append(("bias", "row"))
    # The generic QuACK epilogue frontend accepts blockscaled or grouped GEMMs
    # separately. Its SM100 mainloop supports both together with one padded
    # activation-scale tensor across experts and one scale tensor per weight bank.
    cls = scatter._mint(
        tuple(args), capability[0], False, False, (), RoundingMode.RN, (), False
    )
    value_dtype = Float8E4M3FN if fmt == DType.MXFP8 else Float4E2M1FN
    a_dtype = Float8E4M3FN if activation_format == DType.MXFP8 else Float4E2M1FN
    scale_dtype = Float8E4M3FN if nvfp4 else Float8E8M0FNU
    a, b, d, c, m, n, k, experts = make_fake_gemm_tensors(
        a_dtype,
        value_dtype,
        None,
        BFloat16 if with_residual else None,
        "k",
        "k",
        None,
        "n" if with_residual else None,
        varlen_m=True,
        b_kn=True,
    )
    ctx = FakeArgCtx(m, n, k, experts, True, True)
    vectors = {}
    if capacity is not None:
        vectors["dstrow"] = ops["dstrow"].host_fake_arg((Int32, 1), ctx)
    if nvfp4:
        vectors["outer"] = ops["outer"].host_fake_arg((Float32, 1), ctx)
    if with_bias:
        vectors["bias"] = ops["bias"].host_fake_arg((BFloat16, 2), ctx)
    fake_epi = cls.EpilogueArguments(
        **vectors,
        dest=store.host_fake_arg((BFloat16, "n"), ctx),
    )
    fn = compile_gemm_kernel(
        cls,
        a_dtype,
        (tile_m, tile_n),
        (cluster_m, 1, 1),
        False,
        True,
        False,
        True,
        capability,
        a,
        b,
        d,
        c,
        fake_epi,
        make_fake_scheduler_args(False, False, experts),
        make_fake_varlen_args(True, False, False, m),
        mSFA=make_fake_sf_tensor(scale_dtype, 1),
        mSFB=make_fake_sf_tensor(scale_dtype, experts),
        sf_vec_size=16 if nvfp4 else 32,
        b_transposed=True,
    )
    return fn, cls.EpilogueArguments


@torch.no_grad()
def scatter_down(
    act: torch.Tensor,
    cu: torch.Tensor,
    bank: NativePeerWeight,
    slots: torch.Tensor | None,
    peer_tensor: torch.Tensor,
    residual: torch.Tensor | None = None,
    *,
    packed: PackedDown | None = None,
    bias: torch.Tensor | None = None,
) -> PackedDown | None:
    """Write W2 results to peer slots or in expert order when slots is None.

    Offsets cover all activation rows, including any padded tail on the final
    expert. Nonnegative slots are unique, -1 suppresses a padded row. The caller
    owns remote memory, inter-rank synchronization and the gradient calculation.
    Return the packed operand for exact replay when gate/up saves are compressed.
    """
    if not isinstance(bank, NativePeerWeight):
        raise ValueError("down scatter requires a native block-scaled weight")
    experts, n, k = bank.shape
    m = act.size(0)
    if (
        act.shape != (m, k)
        or act.dtype != torch.bfloat16
        or cu.shape != (experts + 1,)
        or cu.dtype != torch.int32
        or peer_tensor.ndim != 2
        or peer_tensor.size(1) != n
        or not m <= peer_tensor.size(0) < 2**31 - 1
        or peer_tensor.dtype != torch.bfloat16
        or bank.device != act.device
        or any(
            t.device != act.device or not t.is_contiguous()
            for t in (act, cu, peer_tensor)
        )
    ):
        raise ValueError("invalid block-scaled projection operands or expert offsets")
    if slots is not None and (
        slots.shape != (m,)
        or slots.dtype != torch.int32
        or slots.device != act.device
        or not slots.is_contiguous()
    ):
        raise ValueError("expected contiguous int32 destination indices per expert row")
    if bias is not None and (
        bias.shape != (experts, n)
        or bias.dtype != act.dtype
        or bias.device != act.device
        or bias.requires_grad
        or not bias.is_contiguous()
    ):
        raise ValueError("expected frozen contiguous BF16 [experts,output] down bias")
    if residual is not None and (
        residual.shape != (m, n)
        or residual.dtype != act.dtype
        or residual.device != act.device
        or not residual.is_contiguous()
    ):
        raise ValueError("expected contiguous BF16 [rows,output] LoRA residual")
    if not m:
        return None
    if packed is None:
        if bank.activation_format == DType.MXFP4:
            a = cast_mxfp4_rows(act, cu)
            packed = a.qdata, a.scale, None
        elif bank.activation_format == DType.MXFP8:
            q, scales = cast_mxfp8_rows(
                act,
                cu,
                padded_width=bank.forward_operand.shape[1],
                ceil_scale=bank.ceil_mxfp8_scale,
            )
            packed = q, scales, None
        else:
            assert isinstance(bank, NativeNVFP4Weight)
            packed = cast_nvfp4_rows(act, cu, bank.expert_scales)
    scatter_packed_down(packed, cu, bank, slots, peer_tensor, residual, bias)
    return packed


@torch.no_grad()
def scatter_packed_down(
    packed: PackedDown,
    cu: torch.Tensor,
    bank: NativePeerWeight,
    slots: torch.Tensor | None,
    peer_tensor: torch.Tensor,
    residual: torch.Tensor | None,
    bias: torch.Tensor | None,
) -> None:
    """Keep the projection and BF16 additions identical for both store modes."""
    q, s, outer = packed
    if (outer is not None) != (bank.weight_format == DType.NVFP4):
        raise ValueError("only NVFP4 activations require an outer scale")
    expected = (
        torch.float8_e4m3fn
        if bank.activation_format == DType.MXFP8
        else torch.float4_e2m1fn_x2
    )
    if q.dtype != expected:
        raise ValueError("packed activation codes must match the activation format")
    m, n = q.size(0), bank.shape[1]
    with torch.cuda.device(bank.device):
        capability = torch.cuda.get_device_capability(bank.device)
        config = blockscaled_default_config(m, n, capability[0])
        fn, arguments = _compile(
            capability,
            peer_tensor.size(0) if slots is not None else None,
            config.tile_m,
            config.tile_n,
            config.cluster_m,
            residual is not None,
            fmt=bank.weight_format,
            with_bias=bias is not None,
            activation_format=bank.activation_format,
        )
        vectors = {}
        if slots is not None:
            vectors["dstrow"] = slots
        if outer is not None:
            vectors["outer"] = outer
        if bias is not None:
            vectors["bias"] = bias
        weight = bank.forward_operand
        fn(
            q,
            weight.qdata,
            None,
            residual,
            arguments(**vectors, dest=peer_tensor[:m]),
            make_scheduler_args(
                get_max_active_clusters(config.cluster_m), config.max_swizzle_size, None
            ),
            make_varlen_args(cu, None, None),
            s,
            weight.scale,
        )
