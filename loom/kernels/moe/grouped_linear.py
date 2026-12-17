"""Expert-sorted linear projections and their weight and input gradients."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor
from torch.nn import functional as F

from ...tracing import adapter_range
from ..autograd import Function, FunctionCtx

if TYPE_CHECKING:
    from .owner_gradients import OwnerGradients


def split_mm(rows: Tensor, bank: Tensor, *, offs: Tensor) -> Tensor:
    """Reference grouped multiplication, including zero-row experts."""
    parts = rows.tensor_split(offs[:-1].tolist())
    return torch.cat([part @ matrix for part, matrix in zip(parts, bank, strict=True)])


class _GroupedCtx(FunctionCtx[Tensor | None, Tensor, Tensor]):
    pass


class _GroupedLinear(Function):
    @staticmethod
    def forward(
        ctx: _GroupedCtx,
        x: Tensor,
        weights: Tensor,
        ends: Tensor,
    ) -> Tensor:
        ctx.save_for_backward(x if ctx.needs_input_grad[1] else None, weights, ends)
        return F.grouped_mm(x, weights.transpose(1, 2), offs=ends)

    @staticmethod
    def backward(
        ctx: _GroupedCtx, grad: Tensor
    ) -> tuple[Tensor | None, Tensor | None, None]:
        # A sliced/interleaved caller can supply a non-GEMM-compatible stride.
        x, weights, ends = ctx.saved_tensors
        grad = grad.contiguous()
        with adapter_range("expert_grouped_backward"):
            dx = (
                F.grouped_mm(grad, weights, offs=ends)
                if ctx.needs_input_grad[0]
                else None
            )
            dw = F.grouped_mm(grad.T, x, offs=ends) if x is not None else None
        return dx, dw, None


def grouped_linear(
    x: Tensor, weights: Tensor, ends: Tensor, *, use_cute: bool = False
) -> Tensor:
    """Apply [expert, out, in] to sorted rows; never gather a matrix per row."""
    w = weights.to(x.dtype)
    if (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and hasattr(F, "grouped_mm")
        and torch.cuda.get_device_capability(x.device)[0] >= 9
    ):
        # Grouped BF16 GEMMs require 16-byte aligned strides. Pad odd ranks
        # inside the operation; the registered parameters retain their real rank.
        outputs = w.size(1)
        pad_in, pad_out = (-w.size(2)) % 8, (-outputs) % 8
        if pad_in or pad_out:
            w = F.pad(w, (0, pad_in, 0, pad_out))
        if pad_in:
            x = F.pad(x, (0, pad_in))
        if use_cute:
            from .cute_mlp import _FactorProjection

            return _FactorProjection.apply(
                x.contiguous(), w.contiguous(), F.pad(ends, (1, 0))
            )[:, :outputs]
        return _GroupedLinear.apply(x.contiguous(), w.contiguous(), ends)[:, :outputs]
    return split_mm(x, w.transpose(1, 2), offs=ends)


@dataclass(frozen=True, slots=True)
class DocumentFactors:
    """Map document groups to the adapter bank used for the packed projection.

    Slots are in adapter order. Edges follow ExpertLoRA's gate A/B, up A/B,
    down A/B order. Each is an autograd destination shaped like a bank with
    one entry per document. Forward never reads its storage.
    """

    slots: Tensor
    edges: tuple[Tensor, ...]
    owner: OwnerGradients | None = None

    def offsets(self, ends: Tensor, adapters: int) -> Tensor:
        """Coalesce adjacent documents using the same matrix, per expert."""
        targets = torch.arange(
            1, adapters + 1, device=self.slots.device, dtype=self.slots.dtype
        )
        boundaries = torch.searchsorted(self.slots, targets)
        cu = F.pad(ends, (1, 0))
        starts = torch.arange(0, ends.numel(), self.slots.numel(), device=ends.device)
        return F.pad(
            cu.index_select(0, (starts[:, None] + boundaries).flatten()), (1, 0)
        )

    def gradient(self, index: int) -> FactorGradient:
        return FactorGradient(
            index, self.edges[index].shape, None if index == 0 else self.owner
        )


@dataclass(frozen=True, slots=True)
class FactorGradient:
    """The backward only needs the logical matrix shape and, for EP, its owner."""

    index: int
    shape: torch.Size
    owner: OwnerGradients | None

    def project(
        self, grad: Tensor, x: Tensor, document_cu: Tensor | None = None
    ) -> Tensor:
        """Reduce over one document at a time, independent of physical packing."""
        if self.owner is not None:
            dw = self.owner.project(grad, x, shared=self.index == 5)
        else:
            assert document_cu is not None
            if x.is_cuda:
                from ..quack import gemm

                dw = gemm(grad.T, x, cu_seqlens_k=document_cu, tuned=False)
            else:
                cuts = document_cu[1:-1].tolist()
                dw = torch.stack(
                    [
                        g.T @ a
                        for g, a in zip(
                            grad.tensor_split(cuts), x.tensor_split(cuts), strict=True
                        )
                    ]
                )
        m, n = self.shape[-2:]
        if self.index == 0:
            # Gate and up share the source GEMM, including for odd ranks.
            return dw[:, : 2 * m, :n]
        dw = dw[..., :m, :n].unflatten(0, (-1, self.shape[0]))
        if self.index == 5:
            # The down B matrix is shared across the same set of home experts
            # even when the placement planner sends some routes to guests.
            return dw.sum(0, dtype=torch.float32)
        return dw.transpose(0, 1)


def _project_rows(x: Tensor, bank: Tensor, cu: Tensor) -> Tensor:
    if x.is_cuda:
        from ..quack import gemm

        return gemm(x, bank, cu_seqlens_m=cu, tuned=False)
    return split_mm(x, bank, offs=cu[1:])


class _DocumentCtx(FunctionCtx[Tensor, Tensor, Tensor, Tensor | None]):
    gradient: FactorGradient


class _DocumentProjection(Function):
    """Use adapter offsets for forward/dX, document offsets for dW."""

    @staticmethod
    def forward(
        ctx: _DocumentCtx,
        x: Tensor,
        bank: Tensor,
        cu: Tensor,
        document_cu: Tensor | None,
        gradient: FactorGradient,
        *edges: Tensor,
    ) -> Tensor:
        ctx.gradient = gradient
        ctx.save_for_backward(x, bank, cu, document_cu)
        return _project_rows(x, bank.mT, cu)

    @staticmethod
    def backward(ctx: _DocumentCtx, grad: Tensor) -> tuple[Tensor | None, ...]:
        x, bank, cu, document_cu = ctx.saved_tensors
        grad = grad.contiguous()
        dx = _project_rows(grad, bank, cu) if ctx.needs_input_grad[0] else None
        dw = ctx.gradient.project(grad, x, document_cu)
        edges = dw.chunk(2, dim=1) if ctx.gradient.index == 0 else (dw,)
        return dx, None, None, None, None, *edges


def document_linear(
    rows: Tensor,
    weight: Tensor,
    cu: Tensor,
    documents: DocumentFactors,
    index: int,
    document_cu: Tensor | None = None,
) -> Tensor:
    """Project one mixed factor bank without expanding weights by document."""
    bank = weight.to(rows.dtype)
    outputs = bank.size(1)
    if rows.is_cuda:
        pad_in, pad_out = (-bank.size(2)) % 8, (-outputs) % 8
        if pad_in or pad_out:
            bank = F.pad(bank, (0, pad_in, 0, pad_out))
        if pad_in:
            rows = F.pad(rows, (0, pad_in))
    edges = (
        (documents.edges[0], documents.edges[2])
        if index == 0
        else (documents.edges[index],)
    )
    return _DocumentProjection.apply(
        rows.contiguous(),
        bank.detach().contiguous(),
        cu,
        document_cu,
        documents.gradient(index),
        *edges,
    )[:, :outputs]
