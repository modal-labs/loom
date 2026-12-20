from __future__ import annotations

import pytest
import torch

from loom.activation_offload import _Input, layer_offload_scope
from loom.train import ActivationCheckpointing

from .base import run_layer


@pytest.mark.gpu
def test_layer_offload_prefetches_across_shared_residuals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x = torch.randn(4, 32, 256, device="cuda", requires_grad=True).transpose(0, 1)
    layer = torch.nn.Linear(256, 256, device="cuda")
    prefetched = []
    load = _Input.load

    def record(saved: _Input) -> torch.Tensor:
        prefetched.append(saved.restored is not None)
        return load(saved)

    monkeypatch.setattr(_Input, "load", record)

    def run(policy: ActivationCheckpointing) -> tuple[torch.Tensor, torch.Tensor, int]:
        before = torch.cuda.memory.host_memory_stats()["active_requests.allocated"]
        with layer_offload_scope():
            boundary = run_layer(policy, layer, x)
            hidden = run_layer(policy, layer, boundary, keep_input=True) + boundary
            out = run_layer(policy, layer, hidden)
        saved = (
            torch.cuda.memory.host_memory_stats()["active_requests.allocated"] - before
        )
        (dx,) = torch.autograd.grad(out.sum(), x, retain_graph=True)
        (again,) = torch.autograd.grad(out.sum(), x)
        assert torch.equal(dx, again)
        return out, dx, saved

    reference, grad, resident = run(ActivationCheckpointing.LAYER)
    actual, dx, offloaded = run(ActivationCheckpointing.LAYER_OFFLOAD)
    assert resident == 0 and offloaded == 2
    assert prefetched == [False, True] * 2
    torch.testing.assert_close((actual, dx), (reference, grad), rtol=0, atol=0)
