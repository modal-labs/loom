from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import Tensor
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from loom.engine import (
    Microbatch,
    PackedDocuments,
    _deterministic_training,
    prepare_microbatch,
)
from loom.parallelism import ContiguousShard

from .context import TokenLayout
from .kda import KDA
from .linear import LoRALinear


def _reference(m: KDA, x: Tensor) -> Tensor:
    """Independent FP32 recurrence on one whole document."""
    from fla.ops.kda.naive import naive_recurrent_kda

    shape = (*x.shape[:2], m.heads, m.dim)
    q, k, v = (
        F.silu(conv(F.pad(proj(x).transpose(1, 2), (3, 0))).transpose(1, 2)).view(shape)
        for conv, proj in (
            (m.q_conv1d, m.q_proj),
            (m.k_conv1d, m.k_proj),
            (m.v_conv1d, m.v_proj),
        )
    )
    decay = (m.f_b_proj(m.f_a_proj(x)) + m.dt_bias).view(shape)
    log_gate = -5 * torch.sigmoid(m.A_log[: m.heads, None].exp() * decay)
    out, _ = naive_recurrent_kda(
        F.normalize(q, dim=-1),
        F.normalize(k, dim=-1),
        v,
        log_gate,
        m.b_proj(x).sigmoid(),
    )
    z = m.g_proj(x) if hasattr(m, "g_proj") else m.g_b_proj(m.g_a_proj(x))
    return m.o_proj(m.o_norm(out).flatten(-2) * z.sigmoid())


def _compare(
    rank: int, group: dist.ProcessGroup, full_gate: bool, *, train_base: bool = False
) -> None:
    torch.manual_seed(17)
    config = SimpleNamespace(
        hidden_size=128,
        rms_norm_eps=1e-5,
        linear_attn_config=dict(
            num_heads=2,
            head_dim=128,
            short_conv_kernel_size=4,
            use_full_rank_gate=full_gate,
            gate_lower_bound=-5.0,
        ),
    )
    layer = KDA(config, decay_size=128 if full_gate else None)
    layer.requires_grad_(False)
    for module in layer.children():
        if isinstance(module, torch.nn.Linear) or not full_gate:
            module.bfloat16()
    # Give the state a long enough memory to expose boundary errors.
    layer.dt_bias.fill_(-4)
    layer.A_log[2:].fill_(float("nan"))
    if train_base:
        layer.requires_grad_(True)
    else:
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            adapter = LoRALinear(getattr(layer, name), rank=8)
            torch.nn.init.normal_(adapter.lora_B.weight, std=0.05)
            setattr(layer, name, adapter)

    docs, widths = (65, 2, 128), (98, 97)
    x = torch.randn(1, sum(docs), 128, dtype=torch.bfloat16).float().requires_grad_()
    dy = torch.randn_like(x).bfloat16()
    ref = deepcopy(layer).float()
    expected = torch.cat([_reference(ref, row) for row in x.split(docs, 1)], 1)
    expected.backward(dy.float())

    device = torch.device("cuda", rank)
    layer.to(device)
    packed = PackedDocuments.from_lengths(docs, device)
    start = sum(widths[:rank])
    owned = slice(start, start + widths[rank])
    cp = ContiguousShard(
        group, packed.position_ids[:, owned], start, sum(widths), widths
    )
    layout = TokenLayout(packed, cp)
    local = x[:, owned].detach().to(device, torch.bfloat16).requires_grad_()
    params = [p for p in layer.parameters() if p.requires_grad]

    def run() -> tuple[Tensor, ...]:
        out = layer(local, layout)
        grads = torch.autograd.grad(out, (local, *params), dy[:, owned].to(device))
        return (out, *grads)

    with _deterministic_training():
        out, *grads = run()
        layer.recompute_gate = True
        torch.testing.assert_close(run(), (out, *grads), rtol=0, atol=0)
    assert x.grad is not None
    pairs = {"out": (out, expected[:, owned]), "dx": (grads[0], x.grad[:, owned])}
    for grad, (name, param) in zip(
        grads[1:],
        ((n, p) for n, p in ref.named_parameters() if p.requires_grad),
        strict=True,
    ):
        dist.all_reduce(grad, group=group)
        assert param.grad is not None
        pairs[name] = grad, param.grad
    for name, (got, want) in pairs.items():
        err = (got.detach().float().cpu() - want).norm() / want.norm()
        assert err < 0.045, f"{name} relative L2 {err.item()}"

    if not full_gate:
        _check_zigzag(layer, group, device)


def _check_zigzag(layer: KDA, group: dist.ProcessGroup, device: torch.device) -> None:
    # Exercise the packed zigzag layout used by the trainer.
    docs = (68, 132)
    packed = PackedDocuments.from_lengths(docs, device)
    ids = torch.arange(sum(docs), device=device)[None]
    local = prepare_microbatch(Microbatch(ids, packed=packed), group)
    layout, owned = local["layout"], local["input_ids"][0]
    torch.manual_seed(57)
    x = torch.randn(
        1, sum(docs), 128, device=device, dtype=torch.bfloat16, requires_grad=True
    )
    dy = torch.randn_like(x)
    params = tuple(p for p in layer.parameters() if p.requires_grad)
    shard = x.detach()[:, owned].requires_grad_()
    with _deterministic_training():
        ref = layer(x, TokenLayout(packed))
        dx, *dw = torch.autograd.grad(ref, (x, *params), dy)
        out = checkpoint(layer, shard, layout, states=[], use_reentrant=False)
        local_dx, *local_dw = torch.autograd.grad(out, (shard, *params), dy[:, owned])
        for grad in local_dw:
            dist.all_reduce(grad, group=group)
    for actual, expected in zip(
        (out, local_dx, *local_dw), (ref[:, owned], dx[:, owned], *dw), strict=True
    ):
        assert (
            actual.float() - expected.float()
        ).norm() < 0.03 * expected.float().norm()


def _worker(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=2, init_method=rendezvous)
    try:
        assert dist.group.WORLD is not None
        for full_gate in (False, True):
            _compare(rank, dist.group.WORLD, full_gate)
        _compare(rank, dist.group.WORLD, full_gate=False, train_base=True)
    finally:
        dist.destroy_process_group()


@pytest.mark.gpu(count=2, dedicated=True, sm_min=90)
def test_packed_kda_uneven_context_parallel(tmp_path: Path) -> None:
    mp.spawn(_worker, args=((tmp_path / "nccl").as_uri(),), nprocs=2)
