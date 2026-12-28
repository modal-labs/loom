"""Compare native F/dX/dW against independently rounded MXFP8 operands."""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist
from torch.nn import functional as F

pytestmark = pytest.mark.gpu(sm=(100, 103))


def rounded(x: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """Dense FP32 oracle with per-block E8M0 scales and nearest-even E4M3."""
    m, k = x.shape
    if not m:
        return x.float()
    padded = F.pad(x.float(), (0, -k % cols, 0, -m % rows))
    blocks = padded.reshape(padded.size(0) // rows, rows, padded.size(1) // cols, cols)
    amax = blocks.abs().amax((1, 3), keepdim=True)
    mantissa, exponent = torch.frexp(amax)
    e = (exponent - 9 + (mantissa > 448 / 512)).clamp(-126, 127)
    scale = torch.where(amax > 0, torch.exp2(e.float()), 1)
    return (
        (blocks / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale
    ).reshape_as(padded)[:m, :k]


@pytest.mark.parametrize(
    "requires_x,requires_w,dtype,wide",
    [
        (True, True, torch.float32, False),
        (True, True, torch.bfloat16, False),
        (True, True, torch.bfloat16, True),
        (False, True, torch.float32, False),
        (True, False, torch.float32, False),
    ],
)
def test_projection_matches_quantized_operands(
    requires_x: bool, requires_w: bool, dtype: torch.dtype, wide: bool
) -> None:
    from loom.kernels.moe.weights.mxfp8_training import MXFP8TrainingWeight

    pytest.importorskip("quack")
    torch.manual_seed(18)
    n, k = 160, 96
    counts = [0, 1, 31, 32, 33, 97, 0]
    cu = torch.tensor([0, *counts], dtype=torch.int32, device="cuda").cumsum(
        0, dtype=torch.int32
    )
    # Include high- and low-amplitude neighbors across expert boundaries.
    x = torch.randn(sum(counts), k, device="cuda", dtype=torch.bfloat16)
    x[::7] *= 16
    x.requires_grad_(requires_x)
    w = (
        torch.randn(len(counts), k, n, device="cuda", dtype=dtype)
        .mT.detach()
        .requires_grad_(requires_w)
    )
    if wide:
        w.grad_dtype = torch.float32
    dy = torch.randn(sum(counts), n, device="cuda", dtype=torch.bfloat16)
    bank = MXFP8TrainingWeight(w)
    y = bank.project(x, cu)
    leaves = [t for t in (x, w) if t.requires_grad]
    actual = torch.autograd.grad(y, leaves, dy)

    # Split inside expert groups. Vertical casts for dW still use the global boundaries.
    from loom.kernels.moe.peer.pipeline import stage_waves

    waves = stage_waves(cu, len(x), 73, torch.cuda.Stream(), lambda *_: None)
    split = bank.project(x, cu, waves=waves)
    assert torch.equal(split, y)
    for grad, ref in zip(torch.autograd.grad(split, leaves, dy), actual, strict=True):
        assert torch.equal(grad, ref)
    refs = []
    refy = []
    refdx = []
    refdw = []
    # The reference multiplies dequantized E4M3 values. Their three fraction
    # bits remain exactly representable even if the FP32 GEMM uses TF32.
    for xe, ge, we in zip(
        x.detach().split(counts), dy.split(counts), w.detach(), strict=True
    ):
        qw = rounded(we, 32, 32)
        refy.append((rounded(xe, 1, 32) @ qw.T).bfloat16())
        refdx.append((rounded(ge, 1, 32) @ qw).bfloat16())
        refdw.append(rounded(ge, 32, 1).T @ rounded(xe, 32, 1))
    wanted = torch.cat(refy)
    if requires_x:
        refs.append(torch.cat(refdx))
    if requires_w:
        refs.append(torch.stack(refdw).to(w.grad_dtype))
    for got, want in zip([y, *actual], [wanted, *refs], strict=True):
        assert got.dtype == want.dtype
        delta = (got.float() - want.float()).norm() / want.float().norm()
        assert delta < (1e-3 if got.dtype == torch.bfloat16 else 3e-5), delta.item()
    if requires_w:
        assert (
            actual[-1][0].count_nonzero() == 0 and actual[-1][-1].count_nonzero() == 0
        )


def test_stochastic_gradient_casts_replay_independently() -> None:
    from loom.kernels.moe.weights.mxfp8_training import MXFP8TrainingWeight
    from loom.kernels.rounding import RoundingKey

    # Identity weights and inputs expose the two dY casts directly in dX and dW.
    x = torch.eye(128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = x.detach().repeat(2, 1, 1).requires_grad_()
    cu = torch.tensor([0, 0, len(x)], device=x.device, dtype=torch.int32)
    # At scale two, 456 rounds stochastically to 448 or 480.
    dy = torch.full_like(x, 456.0)

    def gradients(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
        y = MXFP8TrainingWeight(w, grad_key=RoundingKey(seed, x.device)).project(x, cu)
        dx, dw = torch.autograd.grad(y, (x, w), dy)
        assert dw[0].count_nonzero() == 0
        return dx, dw[1].T

    first = gradients(43)
    assert not torch.equal(*first)
    for a, b, replay in zip(first, gradients(44), gradients(43), strict=True):
        assert torch.equal(a, replay) and not torch.equal(a, b)
        assert torch.all((a == 448) | (a == 480))
        assert (a == 480).float().mean().item() == pytest.approx(0.25, abs=0.015)


def test_bucket_padding_preserves_live_casts(monkeypatch: pytest.MonkeyPatch) -> None:
    from loom.kernels.moe.weights import mxfp8_training
    from loom.kernels.rounding import RoundingKey

    pytest.importorskip("quack")
    torch.manual_seed(142)
    # The final expert shares its last vertical scale with spare rows. A
    # nonzero bias there would otherwise change dW even with zero padding dY.
    n, capacity = 78, 1024
    x = torch.randn(capacity, 128, device="cuda", dtype=torch.bfloat16)
    x[n:] = 4096
    x.requires_grad_()
    dy = torch.randn(capacity, 96, device=x.device, dtype=x.dtype)
    dy[n:] = 0
    w = torch.randn(3, 96, 128, device=x.device, requires_grad=True)
    bank = mxfp8_training.MXFP8TrainingWeight(w, grad_key=RoundingKey(123, x.device))

    def project(rows: int) -> tuple[torch.Tensor, ...]:
        cu = torch.tensor([0, 33, 33, rows], device=x.device, dtype=torch.int32)
        inputs = x[:rows]
        y = bank.project(inputs, cu)
        dx, dw = torch.autograd.grad(y, (inputs, w), dy[:rows])
        return y[:n], dx[:n], dw

    expected = project(n)
    live = torch.tensor(n, device=x.device)
    monkeypatch.setattr(mxfp8_training, "live_moe_rows", lambda: live)
    for actual, ref in zip(project(capacity), expected, strict=True):
        assert torch.equal(actual.view(torch.uint8), ref.view(torch.uint8))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_empty_master_gradient_and_updates(dtype: torch.dtype) -> None:
    from loom.kernels.moe.weights.mxfp8_training import MXFP8TrainingWeight

    pytest.importorskip("quack")
    w = torch.ones(2, 64, 64, device="cuda", dtype=dtype, requires_grad=True)
    bank = MXFP8TrainingWeight(w)
    x = torch.empty(0, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    cu = torch.zeros(3, device=x.device, dtype=torch.int32)
    y = bank.project(x, cu)
    gx, gw = torch.autograd.grad(y.sum(), (x, w))
    assert gx.shape == x.shape and gw.shape == w.shape and gw.dtype == w.dtype
    assert gw.count_nonzero() == 0
    # Reuse the descriptor over an optimizer mutation of its master.
    x = torch.ones(12, 64, device=w.device, dtype=torch.bfloat16)
    cu = torch.tensor([0, 0, 12], device=w.device, dtype=torch.int32)
    y = bank.project(x, cu)
    with torch.no_grad():
        w.mul_(2)
    torch.testing.assert_close(bank.project(x, cu), 2 * y, rtol=0, atol=0)


# Undo the 128x4 scale-atom swizzle, checking each expanded row.
def _unpack_scales(sf: torch.Tensor, height: int, width: int) -> torch.Tensor:
    return sf.permute(0, 3, 2, 1, 4).reshape(sf.size(0) * 128, sf.size(1) * 4)[
        :height, : width // 32
    ]


def test_packed_tokens_match_grouped_cast() -> None:
    from loom.kernels.blockscaled.mxfp8 import activation_parts
    from loom.kernels.moe.peer.dispatch import pack_source_rows
    from loom.numerics import DType

    # Include every BF16 encoding, including infinities and NaNs.
    x = torch.arange(65536, device="cuda").short().view(torch.bfloat16).view(512, 128)
    m, k = x.shape
    cu = torch.tensor([0, m], dtype=torch.int32, device=x.device)
    q, sf, _, _ = activation_parts(x, cu, True, False)
    assert q is not None and sf is not None
    packed = pack_source_rows(x, DType.MXFP8, mxfp8_training=True)
    assert torch.equal(packed[:, :k], q.view(torch.uint8))
    assert torch.equal(packed[:, k : k + k // 32], _unpack_scales(sf[0], m, k))


def test_weight_reuses_codes_and_tile_scale_in_both_orientations() -> None:
    from loom.block_scaled_tensor import BlockScaledTensor
    from loom.kernels.blockscaled import MXFP8Buffers, convert
    from loom.kernels.moe.weights.mxfp8_training import _weight_operand
    from loom.numerics import DType

    torch.manual_seed(94)
    w = torch.randn(2, 128, 192, device="cuda")
    w[0, 0, 0], w[0, 0, 32] = 448, -449  # Last finite code and next scale.
    q, s, st = convert(w, MXFP8Buffers.empty(w.shape, w.device, adjoint=True))
    assert st is not None
    recast, scales, _ = convert(w.mT, MXFP8Buffers.empty(w.mT.shape, w.mT.device))
    assert torch.equal(recast.view(torch.uint8), q.view(torch.uint8).mT)
    assert torch.equal(scales, st)
    compact = BlockScaledTensor.quantize(w, DType.MXFP8, block_shape=(32, 32))
    for transpose in (False, True):
        packed = _weight_operand(compact, None, transpose=transpose)
        assert packed.qdata.is_set_to(
            compact.blocks if transpose else compact.blocks.mT
        )
        assert torch.equal(packed.scale.view(torch.uint8), st if transpose else s)
    assert torch.equal(q.view(torch.uint8), compact.blocks.view(torch.uint8))
    n, k = w.shape[1:]

    for e in range(2):
        f = _unpack_scales(s[e], n, k)
        t = _unpack_scales(st[e], k, n)
        assert torch.equal(compact.scales[e], f[::32])
        decoded = q[e].float() * f.view(torch.float8_e8m0fnu).float().repeat_interleave(
            32, dim=1
        )
        torch.testing.assert_close(decoded, rounded(w[e], 32, 32), rtol=0, atol=0)
        assert torch.equal(f, f[::32].repeat_interleave(32, dim=0))
        assert torch.equal(t, f[::32].T.repeat_interleave(32, dim=0))


def test_frozen_projection_saves_only_master_and_offsets() -> None:
    from loom.kernels.moe.weights.mxfp8_training import MXFP8TrainingWeight

    pytest.importorskip("quack")
    x = torch.randn(17, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    cu = torch.tensor([0, 3, 17], device=x.device, dtype=torch.int32)
    w = torch.randn(2, 96, 128, device=x.device)
    saved = []

    def pack(tensor: torch.Tensor) -> torch.Tensor:
        saved.append(tensor)
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        MXFP8TrainingWeight(w).project(x, cu).sum().backward()
    assert x.grad is not None and w.grad is None
    assert len(saved) == 2
    assert saved[0].is_set_to(cu) and saved[1].is_set_to(w)


def test_public_routed_layer_master_grads() -> None:
    from loom.kernels.moe.weights.mxfp8_training import MXFP8TrainingWeight

    pytest.importorskip("quack")
    from loom.layers import build_moe_plan, run_moe

    torch.manual_seed(29)
    e, n, k, r = 3, 128, 96, 8

    def rand(*shape: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return (torch.randn(*shape, device="cuda", dtype=dtype) * 0.1).requires_grad_()

    gate, down = (
        MXFP8TrainingWeight(rand(e, 2 * n, k)),
        MXFP8TrainingWeight(rand(e, k, n)),
    )
    lora = tuple(
        rand(*s) for s in [(r, k), (e, n, r), (r, k), (e, n, r), (e, r, n), (k, r)]
    )
    x = rand(71, k, dtype=torch.bfloat16)
    ids = torch.tensor([[0, 2], [2, 0]], device=x.device).repeat(36, 1)[:71]
    scores = rand(71, 2)
    plan = build_moe_plan(x.device, backend="cute")
    with pytest.raises(ValueError, match="expert LoRA requires frozen"):
        run_moe(plan, x, ids, scores, gate, down, lora=lora)
    y = run_moe(plan, x, ids, scores, gate, down)
    grads = torch.autograd.grad(
        y, (x, scores, gate.master, down.master), torch.randn_like(y)
    )
    for g in grads:
        assert g.isfinite().all() and g.count_nonzero() > 0
    assert all(g.dtype == torch.float32 for g in grads[1:])
    assert grads[2][1].count_nonzero() == 0 and grads[3][1].count_nonzero() == 0


def _peer_worker(rank: int, store: str) -> None:
    from ...rounding import RoundingKey
    from ..peer.replicas import ReplicaPool, replicate_experts
    from .mxfp8_training import MXFP8TrainingWeight

    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl", init_method=f"file://{store}", rank=rank, world_size=2, device_id=dev
    )
    group = dist.group.WORLD
    assert group is not None
    pool = ReplicaPool(group)
    torch.manual_seed(531 + rank)
    e, n, k, m = 2, 160, 96, 65

    def pack(t: torch.Tensor) -> torch.Tensor:
        # No doubled master, quantized transpose or scale grid on the tape.
        assert t.ndim < 3 or t.size(0) != 2 * e, t.shape
        return t.detach()

    try:
        pending = []
        for owner, dtype in enumerate((torch.float32, torch.bfloat16)):
            # Route every row to one expert and split its work across both ranks.
            ids = torch.full((2, e), -1, device=dev)
            ids[1 - owner, owner] = owner * e + owner
            slot = owner if rank == owner else e + owner
            cu = torch.zeros(2 * e + 1, dtype=torch.int32, device=dev)
            cu[slot + 1 :] = m
            w = torch.randn(e, k, n, device=dev, dtype=dtype).mT.requires_grad_()
            x = torch.randn(m, k, device=dev, dtype=torch.bfloat16, requires_grad=True)
            key = RoundingKey(42 + owner, dev)
            bank = MXFP8TrainingWeight(w, grad_key=key)
            with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
                gate, *_ = replicate_experts(ids, pool, bank, bank, None, None, None)
                assert isinstance(gate, MXFP8TrainingWeight)
                y = gate.project(x, cu)
            # An ordinary local projection of the hot expert on each rank.
            hot = w[owner].detach().contiguous()
            dist.broadcast(hot, owner)
            ref_w = w.new_zeros(2 * e, n, k)
            ref_w[slot].copy_(hot)
            ref_w.requires_grad_()
            ref = MXFP8TrainingWeight(ref_w, grad_key=key).project(x, cu)
            pending.append((x, w, y, ref, ref_w, owner, slot))

        # Backpropagate in forward order. The second forward and the first
        # gradient exchange have each overwritten the preceding weight scratch.
        for x, w, y, ref, ref_w, owner, slot in pending:
            dy = torch.randn_like(y)
            actual = y, *torch.autograd.grad(y, (x, w), dy)
            dx, dw = torch.autograd.grad(ref, (x, ref_w), dy)
            total = dw[slot].float().contiguous()
            dist.all_reduce(total)
            expected = torch.zeros_like(w)
            if rank == owner:
                expected[owner].copy_(total)
            torch.testing.assert_close(actual, (ref, dx, expected), rtol=0, atol=0)
    finally:
        pool.close()
        dist.destroy_process_group()


@pytest.mark.gpu(count=2, dedicated=True, sm=(100, 103))
def test_peer_reloads_mxfp8_weights_for_backward(peer_store: str) -> None:
    pytest.importorskip("quack")
    torch.multiprocessing.spawn(_peer_worker, args=(peer_store,), nprocs=2)


def _checkpoint_worker(rank: int, store: str) -> None:
    from torch import Tensor

    from loom.block_scaled_tensor import BlockScaledTensor
    from loom.kernels.moe.weights.mxfp8_training import MXFP8TrainingWeight
    from loom.kernels.rounding import RoundingKey
    from loom.layers import MoEWorkspace, build_moe_plan, run_moe
    from loom.layers.adapter_routing import ExpertBatch, use_expert_batch
    from loom.numerics import DType

    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl", init_method=f"file://{store}", rank=rank, world_size=2, device_id=dev
    )
    group = dist.group.WORLD
    assert group is not None
    torch.manual_seed(341 + rank)
    key = RoundingKey(173 + rank, dev)
    e, k, h, i, bound = 16, 8, 2048, 512, 8192
    t = bound - rank * 183
    peer = MoEWorkspace(
        tokens_per_rank=16384,
        hidden=h,
        topk=k,
        experts_per_rank=e,
        compute=DType.MXFP8,
        mxfp8_training=True,
    )
    plan = build_moe_plan(dev, group=group, peer=peer, save_preactivation=DType.MXFP8)
    assert plan._peer is not None and plan._peer.checkpoint_routes

    def sample(*shape: int) -> Tensor:
        return (
            torch.randn(shape, device=dev, dtype=torch.bfloat16)
            .mul_(0.03)
            .requires_grad_()
        )

    w1, w2 = sample(e, 2 * i, h), sample(e, h, i)
    w1.grad_dtype = w2.grad_dtype = torch.float32
    x = sample(t, h)
    dy = torch.randn_like(x)
    logits = torch.randn(t, 2 * e, device=dev)
    ids = logits.topk(k).indices.int()
    changed = ids.clone()
    changed[: t // 2] = torch.arange(k, device=dev)
    scores = torch.rand(t, k, device=dev, requires_grad=True)

    def step(choices: Tensor, depth: int = 1) -> tuple[Tensor, ...]:
        banks = (
            MXFP8TrainingWeight(w1, grad_key=key.site("gate")),
            MXFP8TrainingWeight(w2, grad_key=key.site("down")),
        )
        out = x
        for _ in range(depth):
            out = run_moe(plan, out, choices, scores, *banks)
        return out.detach(), *torch.autograd.grad(out, (x, scores, w1, w2), dy)

    def check_same(first: tuple[Tensor, ...], second: tuple[Tensor, ...]) -> None:
        for a, b in zip(first, second, strict=True):
            assert torch.isfinite(b).all()
            assert torch.equal(
                a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
            )

    try:
        with use_expert_batch(ExpertBatch(group, bound, (0,))):
            base = step(ids)
            other = step(changed)
            check_same((base[0][t // 2 :],), (other[0][t // 2 :],))
            check_same(base, step(ids))
            # Three pending layers share scratch. Compare packed transport
            # with the BF16 dispatch after disabling the gate pipeline.
            assert plan._peer.gate_chunk_rows is not None
            assert bound * k > plan._peer.gate_chunk_rows
            chain = step(changed, 3)
            plan._peer.gate_chunk_rows = None
            check_same(chain, step(changed, 3))

            # Read the same codes in both GEMM orientations, including guest experts.
            w1, w2 = (
                BlockScaledTensor.quantize(
                    w.detach(), DType.MXFP8, block_shape=(32, 32)
                ).requires_grad_()
                for w in (w1, w2)
            )
            check_same(chain, step(changed, 3))
    finally:
        plan.close()
        dist.destroy_process_group()


@pytest.mark.gpu(count=2, dedicated=True, sm=(100, 103))
def test_trainable_checkpoint_replay(peer_store: str) -> None:
    pytest.importorskip("quack")
    torch.multiprocessing.spawn(_checkpoint_worker, args=(peer_store,), nprocs=2)
