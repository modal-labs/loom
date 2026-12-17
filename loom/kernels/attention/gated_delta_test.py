"""Compare context-parallel GDN with causal FlashQLA decoding."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import Tensor

from .gated_delta import direct_delta_rule, gated_delta_rule
from .gated_norm import GatedDeltaL2Norm


@pytest.mark.gpu(sm=(100, 103))
def test_qk_normalization() -> None:
    torch.manual_seed(251)
    x = torch.randn(1, 987, 2, 128, device="cuda", dtype=torch.bfloat16)
    x[:, 0].zero_()
    dy = torch.randn_like(x)
    x.requires_grad_()
    y = GatedDeltaL2Norm.apply(x)
    (dx,) = torch.autograd.grad(y, x, dy)

    inv = torch.rsqrt(x.float().square().sum(-1, keepdim=True) + 1e-6)
    dot = (dy.float() * y.float()).sum(-1, keepdim=True)
    torch.testing.assert_close(y.float(), x.float() * inv, rtol=0.008, atol=1e-7)
    torch.testing.assert_close(
        dx.float(), (dy.float() - y.float() * dot) * inv, rtol=0.008, atol=1e-6
    )
    for start, end in ((0, 1), (13, 256), (256, 987)):
        part = x[:, start:end]
        out = GatedDeltaL2Norm.apply(part)
        (grad,) = torch.autograd.grad(out, part, dy[:, start:end])
        torch.testing.assert_close(out, y[:, start:end], rtol=0, atol=0)
        torch.testing.assert_close(grad, dx[:, start:end], rtol=0, atol=0)


def _inputs(tokens: int) -> tuple[Tensor, ...]:
    torch.manual_seed(371)

    def rows(*shape: int) -> Tensor:
        return torch.randn(1, tokens, *shape, device="cuda", dtype=torch.bfloat16)

    q, k, v = rows(2, 128), rows(2, 128), rows(8, 128)
    a, b = rows(8), rows(8)
    decay = torch.linspace(-7, -4, 8, device="cuda")
    bias = torch.zeros(8, device="cuda", dtype=torch.bfloat16)
    return q, k, v, a, b, decay, bias


@torch.no_grad()
def _decode(inputs: tuple[Tensor, ...], tokens: int) -> Tensor:
    """Emit one token at a time, replaying only the unfinished chunk."""
    from fla.ops.common.gate import fused_beta_sigmoid
    from fla.ops.gated_delta_rule.gate import fused_gdn_gate
    from flash_qla import chunk_gated_delta_rule
    from flash_qla.ops.gated_delta_rule.chunk import CHUNK_SIZE

    q, k, v, a, b, decay, bias = inputs
    # Store only the FP32 state at the last completed chunk. A partial
    # state would begin a new reduction at the next token, changing rounding.
    anchor, state = 0, None
    emitted = []
    assert CHUNK_SIZE == 64
    lengths = torch.arange(1, CHUNK_SIZE + 1, device=q.device, dtype=torch.int32)
    offsets = torch.stack((torch.zeros_like(lengths), lengths), dim=1)
    for end in range(1, tokens + 1):
        prefix = slice(anchor, end)
        keys = GatedDeltaL2Norm.apply(k[:, prefix])
        g = fused_gdn_gate(a[:, prefix], decay, bias)
        beta = fused_beta_sigmoid(b[:, prefix])
        output, next_state = chunk_gated_delta_rule(
            GatedDeltaL2Norm.apply(q[:, prefix]),
            keys,
            v[:, prefix],
            g=g,
            beta=beta,
            initial_state=state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=False,
            cu_seqlens=offsets[end - anchor - 1],
            auto_cp=False,
        )
        emitted.append(output[:, -1:].clone())
        if end % CHUNK_SIZE == 0:
            assert next_state is not None and next_state.dtype == torch.float32
            state = next_state
            anchor = end
    return torch.cat(emitted, dim=1)


def _assert_bits(actual: Tensor, expected: Tensor) -> None:
    assert actual.dtype == expected.dtype == torch.bfloat16
    torch.testing.assert_close(
        actual.view(torch.int16), expected.view(torch.int16), atol=0, rtol=0
    )


def _check_long_backward(group: dist.ProcessGroup) -> None:
    """Cross several reverse windows, including a partial final chunk."""
    tokens = 8304
    inputs = _inputs(tokens)
    for x in inputs:
        dist.broadcast(x, 0)
    full = tuple(x.requires_grad_() for x in inputs[:5])
    decay, bias = inputs[5:]
    cu = torch.tensor([0, tokens], dtype=torch.int32, device="cpu")
    expected = gated_delta_rule(
        *full, decay, bias, cu.cuda(), cu, None, batch_invariant=True
    )
    dy = torch.randn_like(expected)
    dist.broadcast(dy, 0)
    gradients = torch.autograd.grad(expected, full, dy)
    width = tokens // group.size()
    start = group.rank() * width
    part = slice(start, start + width)
    local = tuple(x[:, part].detach().requires_grad_() for x in full)
    output = direct_delta_rule(*local, log_decay=decay, dt_bias=bias, group=group)
    _assert_bits(output, expected[:, part])
    actual = torch.autograd.grad(output, local, dy[:, part])
    for grad, reference in zip(actual, gradients, strict=True):
        target = reference[:, part].float()
        error = (grad.float() - target).norm()
        assert error <= 0.015 * target.norm()


@pytest.mark.gpu(sm=(100, 103))
def test_streaming_gdn_replays_unfinished_chunk() -> None:
    from flash_qla.ops.gated_delta_rule.chunk import CHUNK_SIZE

    tokens = 3 * CHUNK_SIZE + 14
    inputs = _inputs(tokens)
    q, k, v, a, b, decay, bias = inputs
    cu = torch.tensor([0, tokens], dtype=torch.int32, device="cpu")
    expected = gated_delta_rule(
        q.requires_grad_(),
        k,
        v,
        a,
        b,
        decay,
        bias,
        cu.cuda(),
        cu,
        None,
        batch_invariant=True,
    )
    _assert_bits(expected, _decode(inputs, tokens))


def _compare_cp(rank: int, rendezvous: str) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=4, init_method=rendezvous)
    try:
        # Give the trainer 16 complete chunks, including 24 random padding
        # tokens. The decoder sees only 15 complete chunks and 40 more tokens.
        tokens = 1000
        inputs = _inputs(1024)
        for x in inputs:
            dist.broadcast(x, 0)
        q, k, v, a, b, decay, bias = inputs
        reference = (
            _decode(inputs, tokens) if rank == 0 else torch.empty_like(v[:, :tokens])
        )
        dist.broadcast(reference, 0)

        # Send loss only from the final chunk so early ranks must receive
        # the terminal state gradient. Use the unsplit scan as an oracle.
        full = tuple(x[:, :tokens].contiguous().requires_grad_() for x in inputs[:5])
        cu = torch.tensor([0, tokens], dtype=torch.int32, device="cpu")
        unsharded = gated_delta_rule(
            *full, decay, bias, cu.cuda(), cu, None, batch_invariant=True
        )
        dy = torch.zeros_like(unsharded)
        dy[:, -40:] = 1
        gradients = torch.autograd.grad(unsharded, full, dy)
        pair, _ = dist.new_subgroups(group_size=2)
        for group in (dist.group.WORLD, pair):
            assert group is not None
            width = q.size(1) // group.size()
            start = group.rank() * width
            part = slice(start, start + width)
            output = direct_delta_rule(
                q[:, part].requires_grad_(),
                k[:, part],
                v[:, part],
                a[:, part],
                b[:, part],
                decay,
                bias,
                group,
            )
            expected = reference[:, part]
            _assert_bits(output[:, : expected.size(1)], expected)

            # With physical length 1,000 the original cuts at 250 or 500
            # are inside chunks. The layer must move and restore those rows.
            width = tokens // group.size()
            start = group.rank() * width
            part = slice(start, start + width)
            local = tuple(x[:, part].detach().requires_grad_() for x in full)
            output = direct_delta_rule(
                *local, log_decay=decay, dt_bias=bias, group=group
            )
            _assert_bits(output, reference[:, part])
            actual = torch.autograd.grad(output, local, dy[:, part])
            for grad, expected in zip(actual, gradients, strict=True):
                target = expected[:, part].float()
                error = (grad.float() - target).norm()
                assert error <= 0.015 * target.norm()
            _check_long_backward(group)
    finally:
        dist.destroy_process_group()


@pytest.mark.gpu(sm=(100, 103), count=4, dedicated=True)
def test_streaming_gdn_with_direct_state_handoff(tmp_path: Path) -> None:
    mp.spawn(_compare_cp, args=((tmp_path / "nccl").as_uri(),), nprocs=4)
