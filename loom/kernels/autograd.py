"""Typing for PyTorch's per-operation autograd callbacks."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, Unpack

from torch import Tensor
from torch.autograd import Function as TorchFunction

if TYPE_CHECKING:
    # PyTorch binds one backward argument per forward output. Its annotated
    # base.backward(ctx, *grad_outputs) otherwise requires every arity at once.
    class Function:
        apply = TorchFunction.apply

        @staticmethod
        def forward(*args: Any, **kwargs: Any) -> Any: ...

        @staticmethod
        def backward(*args: Any, **kwargs: Any) -> Any: ...
else:
    Function = TorchFunction


class FunctionCtx[*Saved = Unpack[tuple[Tensor, ...]]](Protocol):
    """State supplied by the autograd node, including optional saved tensors."""

    saved_tensors: tuple[*Saved]
    needs_input_grad: tuple[bool, ...]

    def save_for_backward(self, *tensors: *Saved) -> None: ...
    def maybe_clear_saved_tensors(self) -> None: ...
    def mark_dirty(self, *tensors: Tensor) -> None: ...
    def mark_non_differentiable(self, *tensors: Tensor) -> None: ...
    def set_materialize_grads(self, value: bool) -> None: ...
