from __future__ import annotations

from contextlib import nullcontext

import pytest
import torch
from torch import Tensor, nn

from loom.activation_offload import offload_layer_inputs, save_layer_input
from loom.train import ActivationCheckpointing

from .base import run_layer


@pytest.mark.gpu
def test_layer_offload_keeps_shared_residual_inputs_on_device() -> None:
    class Layer(nn.Module):
        def forward(self, x: Tensor, other: Tensor, keep: bool) -> Tensor:
            inputs = save_layer_input(x, keep_input=keep)
            with inputs:
                y = x.sin() + other.square()
            with inputs:
                return y + x.view(-1).cos().view_as(x)

    x = torch.randn(128, 256, device="cuda", requires_grad=True)
    other = torch.randn_like(x, requires_grad=True)
    layer = Layer()

    def run(policy: ActivationCheckpointing, offload: bool) -> tuple[Tensor, ...]:
        before = torch.cuda.memory.host_memory_stats()["active_requests.allocated"]
        with (
            offload_layer_inputs(whole_layer=policy.whole_layer)
            if offload
            else nullcontext()
        ):
            y = run_layer(policy, layer, x, other, False)
            boundary = run_layer(policy, layer, y, other, False)
            out = (
                run_layer(policy, layer, boundary, other, True, keep_input=True)
                + boundary
            )
        after = torch.cuda.memory.host_memory_stats()["active_requests.allocated"]
        # One copy per non-shared input regardless of aliases and other saves.
        assert after - before == (2 if offload else 0)
        return out, *torch.autograd.grad(out.sum(), (x, other))

    for policy in (ActivationCheckpointing.LAYER, ActivationCheckpointing.PREACT_MXFP8):
        torch.testing.assert_close(
            run(policy, True), run(policy, False), rtol=0, atol=0
        )
