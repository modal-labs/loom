from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from loom.kernels.persistent_moe import prepare
from loom.layers.moe_config import MoEActivation


def test_persistent_rejects_unsupported_gpt_oss() -> None:
    with pytest.raises(ValueError, match="clipped_swiglu"):
        prepare(
            Mock(spec=dist.ProcessGroup),
            "cpu",
            max_tokens_per_rank=512,
            num_local_experts=2,
            hidden=256,
            intermediate=256,
            topk=2,
            activation=MoEActivation.CLIPPED_SWIGLU,
        )


@pytest.mark.gpu(sm=(100, 103))
@pytest.mark.skipif(not dist.is_nccl_available(), reason="requires NCCL")
@pytest.mark.parametrize(
    "activation", [MoEActivation.SWIGLU, MoEActivation.SOFTCAPPED_SWIGLU]
)
def test_persistent_activation_and_all_gradients(
    activation: str, tmp_path: Path
) -> None:
    pytest.importorskip("cudnn.moe_ep.cutemok")
    device = torch.device("cuda", torch.cuda.current_device())
    dist.init_process_group(
        "nccl",
        device_id=device,
        init_method=f"file://{tmp_path}/store",
        rank=0,
        world_size=1,
    )
    try:
        t, h, i, e, k = 512, 256, 256, 2, 2
        caps = (4.0, 25.0) if activation is MoEActivation.SOFTCAPPED_SWIGLU else None
        assert dist.group.WORLD is not None
        plan = prepare(
            dist.group.WORLD,
            device,
            max_tokens_per_rank=t,
            num_local_experts=e,
            hidden=h,
            intermediate=i,
            topk=k,
            activation=activation,
        )
        torch.manual_seed(19)

        def sample(shape: Sequence[int], scale: float = 1.0) -> torch.Tensor:
            return (
                torch.randn(shape, device=device, dtype=torch.bfloat16) * scale
            ).requires_grad_()

        x = sample((t, h))
        gu = sample((e, 2 * i, h), h**-0.5)
        down = sample((e, h, i), i**-0.5)
        scores = torch.rand((t, k), device=device, requires_grad=True)
        ids = torch.rand((t, e), device=device).argsort(1)
        dy = torch.randn_like(x)
        outputs = []
        for expert in range(e):
            gg, uu = (x @ gu[expert].T).reshape(t, i, 2).float().unbind(-1)
            if caps is None:
                zz = F.silu(gg) * uu
            else:
                gate = caps[0] * torch.tanh(gg / caps[0]) * torch.sigmoid(gg)
                zz = gate * (caps[1] * torch.tanh(uu / caps[1]))
            outputs.append(zz.bfloat16() @ down[expert].T)
        by_id = torch.stack(outputs, dim=1)
        ordered = by_id.gather(1, ids[..., None].expand(t, k, h))
        ref = (ordered.float() * scores[..., None]).sum(1).bfloat16()
        from loom.layers.moe import routed_moe

        got = routed_moe(
            x,
            ids,
            scores,
            gu,
            down,
            persistent_plan=plan,
            activation=plan.activation,
            group=plan.group,
            backend="persistent",
        )
        leaves = (x, scores, gu, down)
        for a, b in zip(
            (got, *torch.autograd.grad(got, leaves, dy)),
            (ref, *torch.autograd.grad(ref, leaves, dy)),
            strict=True,
        ):
            err = (a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-8)
            assert err < 0.025, err
        torch.cuda.synchronize()
    finally:
        dist.destroy_process_group()
