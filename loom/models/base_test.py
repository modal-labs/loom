from __future__ import annotations

import pytest
import torch

from loom.train import ActivationCheckpointing

from .base import run_layer


@pytest.mark.gpu(sm_min=90)
def test_layer_offload_keeps_shared_residual_inputs_on_device() -> None:
    x = torch.randn(128, 256, device="cuda", requires_grad=True)
    layer = torch.nn.SiLU()

    def run(policy: ActivationCheckpointing) -> tuple[torch.Tensor, torch.Tensor, int]:
        before = torch.cuda.memory.host_memory_stats()["active_requests.allocated"]
        boundary = run_layer(policy, layer, x)
        out = run_layer(policy, layer, boundary, keep_input=True) + boundary
        saved = (
            torch.cuda.memory.host_memory_stats()["active_requests.allocated"] - before
        )
        (dx,) = torch.autograd.grad(out.sum(), x)
        return out, dx, saved

    reference, grad, resident = run(ActivationCheckpointing.LAYER)
    actual, dx, offloaded = run(ActivationCheckpointing.LAYER_OFFLOAD)
    assert resident == 0 and offloaded == 1
    torch.testing.assert_close((actual, dx), (reference, grad), rtol=0, atol=0)
