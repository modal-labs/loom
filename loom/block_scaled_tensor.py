"""Block-scaled weights with a single logical parameter per projection."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Self

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy
from torch.distributed.tensor import DTensor, Replicate, Shard

from .kernels.blockscaled import convert
from .numerics import DType

if TYPE_CHECKING:
    from .kernels.rounding import RoundingDraws

# Packed values, scales and supported block shapes, default first.
_LAYOUTS = {
    DType.FP8_BLOCK: (torch.float8_e4m3fn, torch.float32, ((128, 128),)),
    DType.MXFP4: (torch.uint8, torch.uint8, ((1, 32),)),
    DType.MXFP8: (torch.float8_e4m3fn, torch.uint8, ((1, 32), (32, 32), (32, 1))),
    DType.NVFP4: (torch.uint8, torch.float8_e4m3fn, ((1, 16),)),
}
_DENSE = (torch.bfloat16, torch.float16, torch.float32)
_PARTS = ("blocks", "scales", "expert_scales")
_SUFFIXES = tuple("_" + part for part in _PARTS)
_ATTR_SUFFIXES = (*_SUFFIXES, "_scale_inv")
aten = torch.ops.aten
c10d = torch.ops._c10d_functional


def resolve_block_shape(
    format: DType, block_shape: tuple[int, int] | None
) -> tuple[int, int]:
    """Choose a supported logical block size for a packed format."""
    if format not in _LAYOUTS:
        raise ValueError(f"expected a block-scaled format, got {format}")
    shapes = _LAYOUTS[format][2]
    if block_shape is None:
        return shapes[0]
    if block_shape not in shapes or any(type(n) is not int for n in block_shape):
        raise ValueError(f"{format} supports block shapes {shapes}, got {block_shape}")
    return block_shape


def _values_shape(
    fmt: DType, shape: tuple[int, ...], grid: tuple[int, ...]
) -> tuple[int, ...]:
    if fmt == DType.MXFP4:
        return (*grid, 16)
    if fmt == DType.NVFP4:
        return (*shape[:-1], shape[-1] // 2)
    return shape


def _infer_layout(
    fmt: DType, blocks: Tensor, scales: Tensor
) -> tuple[tuple[int, ...], tuple[int, int]]:
    """Recover logical dimensions and block shape from the physical components."""
    if fmt not in _LAYOUTS:
        raise ValueError(f"expected a block-scaled format, got {fmt}")
    if scales.ndim not in (2, 3):
        raise ValueError("expected a matrix or bank of scale grids")
    *batch, rows, cols = scales.shape
    # An empty dimension may admit several layouts. Try the format default first.
    for h, w in _LAYOUTS[fmt][2]:
        shape = (*batch, rows * h, cols * w)
        if blocks.shape == _values_shape(fmt, shape, scales.shape):
            return shape, (h, w)
    raise ValueError(f"{fmt} scale grid does not match a supported block shape")


def empty_packed(
    shape: tuple[int, ...],
    device: torch.device | str | None,
    format: DType,
    block_shape: tuple[int, int] | None,
    *,
    zero: bool = False,
    with_outer: bool = True,
) -> BlockScaledTensor:
    """Allocate compact components for a logical matrix or bank."""
    h, w = resolve_block_shape(format, block_shape)
    if len(shape) not in (2, 3) or min(shape) < 0:
        raise ValueError("expected a matrix or bank of matrices")
    if shape[-2] % h or shape[-1] % w:
        raise ValueError(f"{format} shape must be divisible by {h} x {w}")
    values_dtype, scale_dtype, _ = _LAYOUTS[format]
    grid = (*shape[:-2], shape[-2] // h, shape[-1] // w)
    values = _values_shape(format, shape, grid)
    # An empty NVFP4 matrix still has an outer scale, with no kernel to fill it.
    alloc = torch.zeros if zero or not all(shape) else torch.empty
    return BlockScaledTensor(
        alloc(values, dtype=values_dtype, device=device),
        alloc(grid, dtype=scale_dtype, device=device),
        alloc(shape[:-2], dtype=torch.float32, device=device)
        if format == DType.NVFP4 and with_outer
        else None,
        format=format,
    )


def _encode(
    x: Tensor,
    format: DType | str,
    block_shape: tuple[int, int] | None,
    rounding: RoundingDraws | None,
    *,
    transpose: bool = False,
) -> BlockScaledTensor:
    shape = tuple(x.shape)
    if transpose:
        shape = (*shape[:-2], *reversed(shape[-2:]))
    out = empty_packed(shape, x.device, DType(format), block_shape)
    return convert(x, out, transpose=transpose, rounding=rounding)


class BlockScaledTensor(Tensor):
    """A frozen [N, K] matrix or [E, N, K] bank. Kernels consume the parts directly.

    FP8_BLOCK retains E4M3 weights and one FP32 scale per 128x128 tile.
    MXFP4 retains the checkpoint's [..., K/32, 16] bytes. MXFP8 and NVFP4
    store [..., K] E4M3 values and [..., K/2] packed bytes respectively.
    MXFP8 scale grids identify 1x32, 32x32 or 32x1 blocks. NVFP4 may also
    have an FP32 outer scale per matrix. The logical torch dtype
    is BF16. The storage format is a Loom DType in `.format`.

    Conversions use complete blocks. MXFP8 defaults to 1x32, MXFP4 uses
    1x32 and NVFP4 uses 1x16. Pass RoundingDraws for stochastic rounding.
    The default is round-to-nearest, ties-to-even.
    """

    format: DType
    blocks: Tensor
    scales: Tensor
    expert_scales: Tensor | None

    if TYPE_CHECKING:
        # TensorBase's overloaded constructor only describes ordinary dense tensors.
        def __init__(
            self,
            blocks: Tensor,
            scales: Tensor,
            expert_scales: Tensor | None = None,
            *,
            format: DType | str,
            _flat: bool = False,
        ) -> None: ...

    @staticmethod
    def __new__(
        cls: type[Self],
        blocks: Tensor,
        scales: Tensor,
        expert_scales: Tensor | None = None,
        *,
        format: DType | str,
        _flat: bool = False,
    ) -> Self:
        fmt = DType(format)
        shape, (height, width) = _infer_layout(fmt, blocks, scales)
        values_dtype, scale_dtype, _ = _LAYOUTS[fmt]
        if blocks.dtype != values_dtype or scales.dtype != scale_dtype:
            raise ValueError(
                f"{fmt} expects {values_dtype} blocks and {scale_dtype} scales"
            )
        if expert_scales is not None:
            if fmt != DType.NVFP4:
                raise ValueError(f"{fmt} only uses block scales")
            if (
                expert_scales.dtype != torch.float32
                or expert_scales.shape != shape[:-2]
            ):
                raise ValueError("expected one FP32 outer scale per matrix")
        for t in (blocks, scales, expert_scales):
            if t is not None and (
                t.device != blocks.device
                or t.requires_grad
                or (t.ndim > 0 and t.stride(-1) != 1)
            ):
                raise ValueError("expected frozen, row-contiguous parts on one device")
        stride = (
            *(s * height * width for s in scales.stride()[:-2]),
            scales.stride(-2) * width,
            1,
        )
        if _flat:
            shape, stride = (scales.numel() * height * width,), (1,)
        self = Tensor._make_wrapper_subclass(
            cls,
            shape,
            strides=stride if all(shape) else None,
            dtype=torch.bfloat16,
            device=blocks.device,
        )
        self.format = fmt
        self.blocks, self.scales, self.expert_scales = blocks, scales, expert_scales
        return self

    @property
    def block_shape(self) -> tuple[int, int]:
        """Logical rows and columns covered by each scale."""
        return _infer_layout(self.format, self.blocks, self.scales)[1]

    @classmethod
    def quantize(
        cls,
        x: Tensor,
        format: DType | str,
        *,
        block_shape: tuple[int, int] | None = None,
        rounding: RoundingDraws | None = None,
    ) -> BlockScaledTensor:
        """Encode a matrix or bank into compact block-scaled storage."""
        if isinstance(x, BlockScaledTensor):
            raise TypeError("use packed_cast to convert a block-scaled tensor")
        if x.dtype not in _DENSE:
            raise ValueError("expected a BF16, FP16 or FP32 input")
        return _encode(x, format, block_shape, rounding)

    def dequantize(self, *, dtype: torch.dtype | None = None) -> Tensor:
        """Decode to a plain tensor in the logical dtype (BF16) by default."""
        if self.ndim not in (2, 3) or (dtype is not None and dtype not in _DENSE):
            raise ValueError(
                "expected a matrix or bank and a BF16, FP16 or FP32 output"
            )
        return convert(
            self, torch.empty(self.shape, device=self.device, dtype=dtype or self.dtype)
        )

    def packed_cast(
        self,
        format: DType | str,
        *,
        block_shape: tuple[int, int] | None = None,
        rounding: RoundingDraws | None = None,
    ) -> BlockScaledTensor:
        """Convert the packed values in their current orientation."""
        return _encode(self, format, block_shape, rounding)

    def packed_cast_adjoint(
        self,
        format: DType | str,
        *,
        block_shape: tuple[int, int] | None = None,
        rounding: RoundingDraws | None = None,
    ) -> BlockScaledTensor:
        """Convert the transpose of each packed matrix."""
        return _encode(self, format, block_shape, rounding, transpose=True)

    @staticmethod
    def expert_weight(
        format: DType,
        experts: int,
        rows: int,
        cols: int,
        *,
        device: torch.device | str | None = None,
        zero: bool = False,
        block_shape: tuple[int, int] | None = None,
    ) -> nn.Parameter:
        """Allocate one frozen checkpoint projection using its logical dimensions."""
        weight = empty_packed(
            (experts, rows, cols), device, format, block_shape, zero=zero
        )
        return nn.Parameter(weight, requires_grad=False)

    @property
    def parts(self) -> tuple[Tensor, ...]:
        if self.expert_scales is None:
            return self.blocks, self.scales
        return self.blocks, self.scales, self.expert_scales

    @property
    def storage_bytes(self) -> int:
        return sum(t.nbytes for t in self.parts)

    def _scale_count(self, size: int, dim: int) -> int:
        block = self.block_shape[dim - self.ndim]
        if size % block:
            unit = "columns" if dim == self.ndim - 1 else "rows"
            raise ValueError(f"{self.format} shards must align to {block} {unit}")
        return size // block

    def _slice_scales(
        self, dim: int, start: int | None = None, stop: int | None = None, step: int = 1
    ) -> Tensor:
        # ATen omits trailing defaults. A single bound is the start, even
        # though Python's one-argument slice() treats it as the stop.
        if step != 1:
            raise ValueError("blocks require contiguous slices")
        start, stop, _ = slice(start, stop).indices(self.size(dim))
        return self.scales.narrow(
            dim,
            self._scale_count(start, dim),
            self._scale_count(max(0, stop - start), dim),
        )

    def _checkpoint_suffixes(self) -> tuple[str, ...]:
        if self.format == DType.FP8_BLOCK:
            # Qwen and DeepSeek use the ordinary weight name for E4M3 values.
            return ("", "_scale_inv")
        return _SUFFIXES[: len(self.parts)]

    def __repr__(self, *, tensor_contents: str | None = None) -> str:
        return f"BlockScaledTensor({tuple(self.shape)}, format={self.format}, device={self.device})"

    # PyTorch accepts requires_grad= at runtime, but its stub names it mode.
    def requires_grad_(self, requires_grad: bool = True) -> Self:  # ty: ignore[lost-keyword-for-regular-parameter]
        if requires_grad:
            raise ValueError("packed weights require requires_grad=False")
        super().requires_grad_(False)
        return self

    def __tensor_flatten__(self) -> tuple[list[str], DType]:
        return list(_PARTS[: len(self.parts)]), self.format

    @classmethod
    def __tensor_unflatten__(
        cls,
        inner: dict[str, Tensor],
        fmt: DType,
        outer_size: torch.Size,
        outer_stride: tuple[int, ...],
    ) -> Self:
        return cls(
            **inner, format=fmt, _flat=outer_size is not None and len(outer_size) == 1
        )

    # PyTorch calls this classmethod in place of Tensor's disabled dispatch sentinel.
    @classmethod
    def __torch_dispatch__(  # ty: ignore[incompatible-method-override]
        cls,
        func: torch._ops.OpOverload,
        types: tuple[type, ...],
        args: tuple[Any, ...],
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        x, *rest = args
        kwargs = kwargs or {}
        if func in (
            aten.detach.default,
            aten.alias.default,
            aten.clone.default,
            aten._to_copy.default,
            aten.empty_like.default,
        ):
            if kwargs.get("dtype", x.dtype) != x.dtype:
                raise TypeError(
                    "casting a block-scaled weight requires explicit conversion"
                )
            options = {k: v for k, v in kwargs.items() if k != "dtype"}
            return cls(
                *(func(t, **options) for t in x.parts),
                format=x.format,
                _flat=x.ndim == 1,
            )
        if func == aten.copy_.default:
            y = rest[0]
            if (
                not isinstance(x, cls)
                or not isinstance(y, cls)
                or x.format != y.format
                or x.shape != y.shape
                or [t.shape for t in x.parts] != [t.shape for t in y.parts]
            ):
                raise ValueError(
                    "copy_ requires matching block-scaled shapes and formats"
                )
            for dest, src in zip(x.parts, y.parts, strict=True):
                func(dest, src, *rest[1:], **kwargs)
            return x
        if func in (aten.split.Tensor, aten.split_with_sizes.default):
            dim = (rest[1] if len(rest) > 1 else 0) % x.ndim
            if dim == x.ndim - 1 and not isinstance(x, MXFP8Parameter):
                raise ValueError("shard block-scaled weights across matrices or rows")
            # Let ATen validate the sections, then reuse the aligned slice path.
            shards = []
            start = 0
            for block in func(x.blocks, rest[0], dim):
                stop = start + block.size(dim)
                shards.append(aten.slice.Tensor(x, dim, start, stop))
                start = stop
            return shards
        if func in (aten.slice.Tensor, aten.select.int):
            dim = (rest[0] if rest else 0) % x.ndim
            if dim == x.ndim - 1 and not isinstance(x, MXFP8Parameter):
                raise ValueError("shard block-scaled weights across matrices or rows")
            if func == aten.select.int and (dim != 0 or x.ndim != 3):
                raise ValueError("select an entire block-scaled matrix")
            outer = x.expert_scales
            if outer is not None and dim < outer.ndim:
                outer = func(outer, dim, *rest[1:])
            if dim >= x.ndim - 2 and x.block_shape[dim - x.ndim] > 1:
                scales = x._slice_scales(dim, *rest[1:])
            else:
                scales = func(x.scales, dim, *rest[1:])
            return cls(
                func(x.blocks, dim, *rest[1:]),
                scales,
                outer,
                format=x.format,
            )
        if func == aten.new_empty.default and tuple(rest[0]) == (0,):
            # FSDP also builds empty dim-0 metadata when E < world size.
            return cls(
                *(t[:0] if t.ndim else t for t in x.parts), format=x.format, _flat=True
            )
        if func == aten.new_zeros.default:
            shape = tuple(rest[0])
            if len(shape) != x.ndim or x.ndim == 1 or shape[-1] != x.size(-1):
                raise ValueError("expected the same block-scaled input width")
            return empty_packed(
                shape,
                x.device,
                x.format,
                x.block_shape,
                zero=True,
                with_outer=x.expert_scales is not None,
            )
        # DTensor.full_tensor() gathers on dim 0, then reorders row shards.
        if func == c10d._wrap_tensor_autograd.default:
            return c10d.wait_tensor.default(x)
        if func in (c10d.all_gather_into_tensor.default, c10d.wait_tensor.default):
            return cls(
                *(
                    func(t.view(torch.uint8), *rest).view(t.dtype) if t.ndim else t
                    for t in x.parts
                ),
                format=x.format,
            )
        if func == aten.cat.default:
            dim = (rest[0] if rest else 0) % x[0].ndim
            if (
                dim == x[0].ndim - 1
                or any(not isinstance(t, cls) or t.format != x[0].format for t in x)
                or len({t.block_shape for t in x if t.size(dim)}) > 1
            ):
                raise ValueError("concatenate matching block-scaled matrices or rows")
            parts = []
            for values in zip(*(t.parts for t in x), strict=True):
                first = values[0]
                if dim >= first.ndim:
                    if any(not torch.equal(first, t) for t in values[1:]):
                        raise ValueError("row shards require identical outer scales")
                    parts.append(first)
                else:
                    parts.append(
                        torch.cat([t.view(torch.uint8) for t in values], dim).view(
                            first.dtype
                        )
                    )
            return cls(*parts, format=x[0].format)
        if func in (aten.view.default, aten.as_strided.default):
            # FSDP retains a flat storage alias and restores the original view.
            shape = tuple(rest[0])
            flat = shape in ((-1,), (x.numel(),))
            # DTensor.from_local aliases non-contiguous expert row shards in place.
            if shape == x.shape or (x.is_contiguous() and (flat or x.ndim == 1)):
                result = cls(*x.parts, format=x.format, _flat=flat)
                if (flat or shape == result.shape) and (
                    func == aten.view.default
                    or (
                        tuple(rest[1]) == result.stride()
                        and (len(rest) < 3 or rest[2] == 0)
                    )
                ):
                    return result
            if (
                func == aten.view.default
                and x.ndim == 3
                and shape == (1, x.size(0) * x.size(1), x.size(2))
            ):
                outer = x.expert_scales
                if outer is not None:
                    if (
                        not outer.is_meta
                        and outer.numel()
                        and not torch.equal(outer, outer[:1].expand_as(outer))
                    ):
                        raise ValueError("row shards require identical outer scales")
                    outer = outer[:1] if outer.numel() else outer.new_zeros(1)
                return cls(
                    x.blocks.view(1, shape[1], *x.blocks.shape[2:]),
                    x.scales.view(1, x._scale_count(shape[1], 1), x.scales.size(-1)),
                    outer,
                    format=x.format,
                )
        raise NotImplementedError(f"BlockScaledTensor does not implement {func}")

    def fsdp_pre_all_gather(
        self,
        mesh: DeviceMesh,
        outer_size: torch.Size,
        outer_stride: tuple[int, ...],
        module: nn.Module,
        mp_policy: MixedPrecisionPolicy,
    ) -> tuple[tuple[Tensor, ...], int]:
        rows = self.ndim == 3 and (
            outer_size[1] != self.size(1)
            or (self.size(1) == 0 and outer_size[0] == self.size(0))
        )
        dim = int(rows)
        if outer_size[dim] != self.size(dim) * mesh.size():
            raise ValueError("block-scaled FSDP requires evenly sized shards")
        # Row-sharded matrices already have their complete outer scales.
        parts = self.parts if self.ndim == 3 and not rows else self.parts[:2]
        # For empty expert banks the gathered leading dimension cannot tell us
        # how many row shards to interleave.
        return parts, mesh.size() if rows else 0

    def fsdp_post_all_gather(
        self,
        outputs: tuple[Tensor, ...],
        row_shards: int,
        param_dtype: torch.dtype,
        *,
        out: Self | None = None,
    ) -> tuple[Self, list[Tensor]] | None:
        if not row_shards or self.size(0) == 1:
            # These views share the all-gather buffers reused by FSDP.
            if out is not None:
                return None
            if row_shards:
                outputs = tuple(t.flatten(0, 1).unsqueeze(0) for t in outputs)
            outer = outputs[2] if len(outputs) == 3 else self.expert_scales
            return type(self)(*outputs[:2], outer, format=self.format), []

        # A rank-major gather of [E, N/world, ...] must interleave ranks inside E.
        experts = self.size(0)
        if out is None:
            parts = [
                t.new_empty((experts, row_shards * t.size(1), *t.shape[2:]))
                for t in outputs
            ]
        else:
            parts = [out.blocks, out.scales]
        # Backward rehydrates the same frozen bytes saved by forward. Mirror
        # FSDP's own copy-out so autograd sees no mutation of those values.
        with torch.autograd._unsafe_preserve_version_counter(tuple(parts)):
            for src, dest in zip(outputs, parts, strict=True):
                dest.unflatten(1, (row_shards, -1)).copy_(
                    src.unflatten(0, (row_shards, experts)).transpose(0, 1)
                )
        if out is None:
            return type(self)(*parts, self.expert_scales, format=self.format), parts
        return None


class MXFP8Parameter(BlockScaledTensor):
    """Trainable 32×32 codes. Autograd sees a BF16 leaf with dense FP32 gradients."""

    tile_shape = (32, 32)

    def requires_grad_(self, requires_grad: bool = True) -> Self:
        Tensor.requires_grad_(self, requires_grad)
        if requires_grad:
            self.grad_dtype = torch.float32
        return self

    @classmethod
    def __torch_dispatch__(
        cls,
        func: torch._ops.OpOverload,
        types: tuple[type, ...],
        args: tuple[Any, ...],
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        if func == aten.copy_.default:
            target, source = args[:2]
            if isinstance(target, cls) and not isinstance(source, BlockScaledTensor):
                source = source.to(target.device, non_blocking=True)
                if target.is_contiguous():
                    return convert(source, target)
                # A ZeRO-1 row shard can have gaps between experts.
                packed = cls.pack(source)
                return target.copy_(packed)
        if func == aten.is_set_to.default:
            x, y = args
            return (
                isinstance(x, cls)
                and isinstance(y, cls)
                and all(a.is_set_to(b) for a, b in zip(x.parts, y.parts, strict=True))
            )
        return super().__torch_dispatch__(func, types, args, kwargs)

    @classmethod
    def pack(cls, weight: Tensor) -> Self:
        packed = cls.quantize(weight, DType.MXFP8, block_shape=cls.tile_shape)
        return cls(packed.blocks, packed.scales, format=DType.MXFP8)

    def gemm_scales(self, *, transpose: bool = False) -> Tensor:
        """Expand one shared scale per tile into CUTLASS's 32×4×4 layout."""
        scales = self.scales.mT if transpose else self.scales
        n, k = scales.shape[-2:]
        if n % 4 or k % 4:
            scales = torch.nn.functional.pad(scales, (0, -k % 4, 0, -n % 4))
        grid = scales.reshape(-1, (n + 3) // 4, 4, (k + 3) // 4, 4).transpose(2, 3)
        return grid.unsqueeze(3).expand(-1, -1, -1, 32, -1, -1).contiguous()


def broadcast_block_scaled(module: nn.Module) -> set[str]:
    """Copy rank 0's packed parameters and name those an ordinary broadcast must skip."""
    skipped: set[str] = set(getattr(module, "host_parameter_names", ()))
    for name, weight in module.named_parameters():
        if not isinstance(weight, BlockScaledTensor) or name in skipped:
            continue
        # Packed parts cannot be flattened with logical BF16 tensors.
        for part in weight.parts:
            data = part.contiguous()
            dist.broadcast(data.view(-1).view(torch.uint8), src=0)
            if data is not part:
                part.copy_(data)
        skipped.add(name)
    return skipped


def prepare_block_scaled_fsdp(module: nn.Module) -> None:
    """Call once after fully_shard for expert banks using Shard(1).

    FSDP's nonzero-dimension copy-out reshapes every gathered component
    to the *logical* weight size. Request rank-major copy-out for these frozen
    parameters only. Their DTensor placements remain Shard(1) and the tensor's
    post-gather hook restores row order using each physical component's shape.
    """
    assert isinstance(module, FSDPModule)
    for group in module._get_fsdp_state()._fsdp_param_groups:
        for param in group.fsdp_params:
            local = _local(param.sharded_param)
            if isinstance(local, BlockScaledTensor) and param.fsdp_placement.dim == 1:
                if param.sharded_param.requires_grad:
                    raise ValueError("block-scaled FSDP requires frozen weights")
                param.fsdp_placement = Shard(0)


def _local(t: Tensor) -> Tensor:
    return t.to_local() if isinstance(t, DTensor) else t


def _checkpoint_parts(weight: Tensor) -> dict[str, Tensor]:
    local = _local(weight)
    if not isinstance(local, BlockScaledTensor) or isinstance(local, MXFP8Parameter):
        # Trainable weights checkpoint the canonical FP32 master, not its codes.
        return {}
    parts = dict(zip(local._checkpoint_suffixes(), local.parts, strict=True))
    if isinstance(weight, DTensor):
        for name, value in parts.items():
            # An outer scale belongs to a whole matrix, including every row shard.
            placements = [
                Replicate()
                if name == "_expert_scales" and p.is_shard(weight.ndim - 2)
                else p
                for p in weight.placements
            ]
            parts[name] = DTensor.from_local(
                value, weight.device_mesh, placements, run_check=False
            )
    return parts


class BlockScaledModule(nn.Module):
    """Base for an existing weight owner. No child modules or duplicate buffers.

    Register weights as ordinary frozen nn.Parameters. The checkpoint keys are
    also readable attributes so distributed checkpoint can resolve nested names.
    """

    def __getattr__(self, name: str) -> Any:
        if name.endswith(_ATTR_SUFFIXES):
            for suffix in _ATTR_SUFFIXES:
                base = name.removesuffix(suffix)
                if base != name and (p := self._parameters.get(base)) is not None:
                    if suffix in (parts := _checkpoint_parts(p)):
                        return parts[suffix]
        return super().__getattr__(name)

    def _save_to_state_dict(
        self, destination: dict[str, Tensor], prefix: str, keep_vars: bool
    ) -> None:
        super()._save_to_state_dict(destination, prefix, keep_vars)
        for name, param in self.named_parameters(recurse=False, remove_duplicate=False):
            key = prefix + name
            if parts := _checkpoint_parts(destination[key]):
                del destination[key]
                destination.update({key + suffix: v for suffix, v in parts.items()})

    def _load_from_state_dict(
        self, state_dict: dict[str, Tensor], prefix: str, *args: Any, **kwargs: Any
    ) -> None:
        for name, param in self.named_parameters(recurse=False, remove_duplicate=False):
            local = _local(param)
            if not isinstance(local, BlockScaledTensor):
                continue
            key = prefix + name
            keys = [key + suffix for suffix in local._checkpoint_suffixes()]
            if not any(k in state_dict for k in keys):
                continue
            if (key in state_dict and key not in keys) or not all(
                k in state_dict for k in keys
            ):
                raise ValueError(f"expected exactly the packed components {keys}")
            parts = [state_dict.pop(k) for k in keys]
            if any(isinstance(t, DTensor) != isinstance(param, DTensor) for t in parts):
                raise ValueError(f"checkpoint sharding differs for {key}")
            value = BlockScaledTensor(*map(_local, parts), format=local.format)
            if value.block_shape != local.block_shape:
                raise ValueError(f"checkpoint block shape differs for {key}")
            if isinstance(param, DTensor):
                expected = _checkpoint_parts(param)
                for src, dest in zip(parts, expected.values(), strict=True):
                    if (
                        not isinstance(src, DTensor)
                        or not isinstance(dest, DTensor)
                        or src.placements != dest.placements
                        or src.device_mesh != dest.device_mesh
                    ):
                        raise ValueError(f"checkpoint sharding differs for {key}")
                value = DTensor.from_local(
                    value, param.device_mesh, param.placements, run_check=False
                )
            state_dict[key] = value
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
