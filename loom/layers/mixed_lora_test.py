"""Grouped expert projections with repeated adapters and empty document groups."""

from __future__ import annotations

import pytest
import torch
from torch import Tensor

from loom.kernels.moe.grouped_linear import DocumentFactors
from loom.numerics import DType

from .mixed_lora import mixed_mlp, project_by_adapter


def test_document_groups_with_absent_slots() -> None:
    documents = DocumentFactors(torch.tensor([1, 1, 2, 4]), ())
    ends = torch.tensor([2, 8, 8, 10, 14, 14, 17, 20], dtype=torch.int32)
    cu = documents.offsets(ends, 5)
    assert cu.tolist() == [0, 0, 8, 8, 8, 10, 10, 14, 17, 17, 20]


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu(sm_min=90))]
)
def test_document_factor_gradients(device: str) -> None:
    """One weight bank per slot, even with empty remote documents or graph padding."""
    torch.manual_seed(1773)
    e, h, i, r = 4, 128, 128, 7
    cuda = device == "cuda"
    dtype = torch.bfloat16 if cuda else torch.float32

    def matrix(*shape: int) -> Tensor:
        return torch.randn(*shape, device=device) * 0.07

    params = tuple(
        matrix(3, *shape)
        for shape in ((r, h), (e, i, r), (r, h), (e, i, r), (e, r, i), (h, r))
    )
    gate, down = matrix(e, 2 * i, h).to(dtype), matrix(e, h, i).to(dtype)
    lengths = torch.tensor([41, 0, 113, 69, 0], device=device)
    slots = torch.tensor([0, 0, 2, 2, 2], device=device)
    n = 223
    docs = torch.repeat_interleave(
        torch.arange(len(slots), device=device), lengths, output_size=n
    )
    ids = torch.randint(e, (n,), device=device)
    rows = matrix(n, h).to(dtype)
    dy = matrix(n, h).to(dtype)

    def run(indices: slice, active: Tensor) -> tuple[Tensor, ...]:
        x = rows[indices].requires_grad_()
        d = docs[indices] if active.numel() > 1 else torch.zeros_like(docs[indices])
        if not cuda and active.numel() == 1:
            # Check each document adjoint against ordinary autograd on CPU.
            factors = edges = tuple(w[active].requires_grad_() for w in params)
            documents = None
        else:
            factors = params
            edges = tuple(
                w.new_empty(()).expand(active.numel(), *w.shape[1:]).requires_grad_()
                for w in params
            )
            documents = DocumentFactors(active, edges)
        low = project_by_adapter(
            x, torch.cat((factors[0], factors[2]), dim=1), d, documents
        )
        keys, order = (ids[indices] * active.numel() + d).sort(stable=True)
        ends = torch.searchsorted(
            keys, torch.arange(1, e * active.numel() + 1, device=device)
        ).int()
        y = mixed_mlp(
            x[order],
            ends[active.numel() - 1 :: active.numel()].contiguous(),
            gate,
            down,
            lora=factors,
            adapter_ends=ends,
            documents=documents,
            shared_reduced=low[order],
            backend="cute" if cuda else "torch",
            activation="swiglu",
            save_preactivation=DType.MXFP8 if cuda else None,
        )
        y = y[order.argsort()]
        return (y, *torch.autograd.grad(y, (x, *edges), dy[indices]))

    y, dx, *dw = run(slice(None), slots)
    for j in (1, 4):
        assert all(g[j].count_nonzero() == 0 for g in dw)
    for j, indices in ((0, slice(0, 41)), (2, slice(41, 154)), (3, slice(154, 223))):
        expected = run(indices, slots[j : j + 1])
        actual = (y[indices], dx[indices], *(g[j : j + 1] for g in dw))
        torch.testing.assert_close(
            actual, expected, atol=0 if cuda else None, rtol=0 if cuda else None
        )
