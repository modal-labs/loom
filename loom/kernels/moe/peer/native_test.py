"""Peer projections and their adjoints against all-to-all on two NVLink GPUs."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import Literal, TypedDict

import pytest
import torch
import torch.distributed as dist
from torch import Tensor

from loom.numerics import DType

NativeFormat = Literal["mxfp4", "nvfp4", "mxfp8"]


class _ActivationOptions(TypedDict, total=False):
    gate_up_bias: Tensor
    down_bias: Tensor


def _sum_shared_grads(grads: list[Tensor], group: dist.ProcessGroup) -> None:
    # Peer routing and the reference can execute shared projections on different ranks.
    for idx in (2, 4, 7):  # replicated gate-A, up-A and down-B after dX and dScores
        grads[idx] = grads[idx].contiguous()
        dist.all_reduce(grads[idx], group=group)


def _check_peer(
    dev: torch.device,
    *,
    align_experts: bool = False,
    mixed: bool = False,
    biased: NativeFormat | None = None,
    mx4_input: DType = DType.MXFP4,
) -> None:
    from loom.kernels.moe._testing import reference_moe
    from loom.kernels.moe.weights.blockscaled import (
        NativeMXFP4Weight,
        NativeMXFP8Weight,
        NativeNVFP4Weight,
    )
    from loom.kernels.moe.weights.inkling_quant import InklingPackedWeight
    from loom.kernels.rounding_rng import SeedGenerator
    from loom.layers import MoEWorkspace, build_moe_plan, run_moe

    rank = dist.get_rank()
    group = dist.group.WORLD
    assert group is not None
    t, k, e, h, i = 131, 2, 3, 256, 128
    r = 5 if biased else 16
    seed_gen = SeedGenerator(5611 + rank, dev)
    activation = "clipped_swiglu" if biased else "softcapped_swiglu"
    reference = build_moe_plan(
        dev,
        backend="cute",
        activation=activation,
        ordered_bf16_sum=bool(biased),
        save_preactivation=DType.MXFP8 if biased else None,
    )
    prepared = build_moe_plan(
        dev,
        group=group,
        activation=activation,
        ordered_bf16_sum=bool(biased),
        save_preactivation=DType.MXFP8 if biased else None,
        peer=MoEWorkspace(
            tokens_per_rank=t,
            topk=k,
            hidden=h,
            experts_per_rank=e,
            # The active mixed adapters can be narrower than the reserved workspace.
            lora_rank=32 if mixed else r,
            compute=DType(biased) if biased else None,
            mxfp8_training=False if biased else None,
            rounding_rng=seed_gen,
            align_experts=align_experts,
        ),
    )
    plan = prepared._peer
    assert plan is not None
    if biased:
        assert plan.route.buffers[0][0].numel() == t * (h + 16)
        assert plan.route.route_buffer.numel() == t * k
    try:
        if biased:
            plan.gate_chunk_rows = 73  # split experts and leave a partial final wave
        torch.manual_seed(4801 + rank)

        def packed_weight(n: int, width: int) -> InklingPackedWeight:
            w = torch.randn(e, n, width, dtype=torch.bfloat16, device=dev) * width**-0.5
            return InklingPackedWeight.quantize(
                w, "mxfp8" if biased == "mxfp8" else "nvfp4"
            )

        def mx_bank(n: int, width: int) -> NativeMXFP4Weight:
            shape = (e, n, width // 32)
            codes = torch.randint(256, (*shape, 16), dtype=torch.uint8, device=dev)
            scales = torch.randint(120, 124, shape, dtype=torch.uint8, device=dev)
            return NativeMXFP4Weight.from_checkpoint(
                codes, scales, activation_format=mx4_input
            )

        if biased == "mxfp4":
            gu, down = mx_bank(2 * i, h), mx_bank(h, i)
        elif biased == "mxfp8":
            gu = NativeMXFP8Weight.prepare(packed_weight(2 * i, h))
            down = NativeMXFP8Weight.prepare(packed_weight(h, i))
        else:
            packed_gu, packed_down = packed_weight(2 * i, h), packed_weight(h, i)
            gu = NativeNVFP4Weight.prepare(packed_gu, adjoint_mode="dynamic-rne")
            down = NativeNVFP4Weight.prepare(packed_down, adjoint_mode="dynamic-rne")
        options: _ActivationOptions = {}
        if biased:
            t -= 21 * rank
            options = dict(
                gate_up_bias=torch.randn(e, 2 * i, device=dev, dtype=torch.bfloat16),
                down_bias=torch.randn(e, h, device=dev, dtype=torch.bfloat16),
            )
        shapes = ((r, h), (e, i, r), (r, h), (e, i, r), (e, r, i), (h, r))
        if mixed:
            shapes = tuple((3, *s) for s in shapes)
        factors = tuple(
            (torch.randn(shape, device=dev) * shape[-1] ** -0.5).requires_grad_()
            for shape in shapes
        )
        for idx in (0, 2, 5):
            dist.broadcast(factors[idx].detach(), src=0, group=group)
        row = torch.arange(t, device=dev)
        # Reuse the same buffers across an even split and an all-hot owner.
        # The second backward must reload the original placement for each bank.
        routes = (
            torch.stack(((row + rank) % e, torch.full_like(row, e + 1)), dim=-1).int(),
            torch.stack((torch.full_like(row, 2), (row + rank) % 2), dim=-1).int(),
        )
        xs = tuple(
            torch.randn(t, h, device=dev, dtype=torch.bfloat16).requires_grad_()
            for _ in routes
        )
        scores = tuple(torch.rand(t, k, device=dev, requires_grad=True) for _ in routes)
        dys = tuple(torch.randn_like(x) for x in xs)
        # Slot 2 stays idle. On the second pass all source rows on rank 1
        # belong to one adapter, while its experts still serve both adapters.
        assignments = (
            (row >= (t + rank) // 2).to(row.dtype),
            (row >= t // 3).to(row.dtype) if rank == 0 else torch.ones_like(row),
        )

        # Exercise a frozen pass and an odd rank in the same padded workspace.
        adapters = (None if biased else factors, factors)

        def run(peer: bool) -> list[Tensor]:
            apply = (
                partial(run_moe, prepared)
                if peer
                else partial(reference_moe, reference, group=group)
            )
            ys = []
            for x, ids, s, assignment, lora in zip(
                xs, routes, scores, assignments, adapters, strict=True
            ):
                if mixed and not peer:
                    # Independent single-adapter all-to-all reference. Each
                    # output depends only on the adapter assigned to that token.
                    separate = [
                        apply(
                            x,
                            ids,
                            s,
                            gu,
                            down,
                            lora=tuple(w[a] for w in factors),
                            **options,
                        )
                        for a in range(2)
                    ]
                    ys.append(
                        torch.where(assignment[:, None] == 0, separate[0], separate[1])
                    )
                else:
                    ys.append(
                        apply(
                            x,
                            ids,
                            s,
                            gu,
                            down,
                            lora=lora,
                            adapter_slots=assignment if mixed else None,
                            **options,
                        )
                    )
            # Both forwards have already reused the same symmetric buffers.
            # Check each input, score and factor gradient before any optimizer step.
            values = [y.detach() for y in ys]
            for j in (1, 0):
                active = adapters[j] or ()
                grads = list(
                    torch.autograd.grad(ys[j], (xs[j], scores[j], *active), dys[j])
                )
                if active:
                    _sum_shared_grads(grads, group)
                values.extend(grads)
            return values

        # The serial reference uses deterministic MXFP8 casts.
        assert plan.stochastic_rounding
        plan.stochastic_rounding = False
        # Compare the owner reference and peer saves. The first biased
        # microbatch has no expert adapter, the second does.
        expected, got = run(False), run(True)
        # Packed inputs keep their native gather. Deduplicating dY must
        # preserve every gradient, including scores and shared LoRA factors.
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr("loom.kernels.moe.peer.nvlink._MIN_STAGE_BYTES", 0)
            for a, b in zip(run(True), got, strict=True):
                assert torch.equal(
                    a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
                )
        if biased:
            assert prepared.save_preactivation == DType.MXFP8
            prepared.save_preactivation = None
        names = ["y0", "y1"]
        for j in (1, 0):
            names.extend((f"dx{j}", f"dScores{j}"))
            if adapters[j]:
                names.extend(
                    f"d{proj}{side}{j}"
                    for proj in ("Gate", "Up", "Down")
                    for side in ("A", "B")
                )

        def compare(values: list[Tensor], refs: list[Tensor]) -> None:
            errors = torch.stack(
                [
                    (actual.float() - ref.float()).norm()
                    / ref.float().norm().clamp_min(1e-12)
                    for actual, ref in zip(values, refs, strict=True)
                ]
            )
            dist.all_reduce(errors, op=dist.ReduceOp.MAX)
            for name, error in zip(names, errors.tolist(), strict=True):
                output = name.startswith(("y", "dScores"))
                if biased and output:
                    assert error == 0, (name, error)
                else:
                    assert error < (1e-3 if output else 1e-2), (name, error)

        compare(got, expected)
        if mixed:
            for name, value in zip(names, got, strict=True):
                if name.startswith(("dGate", "dUp", "dDown")):
                    assert torch.count_nonzero(value[2]) == 0
        assert seed_gen.state_dict()["block_offset"] == 0
        if biased or mixed:
            # The biased cases replay one frozen and one adapted projection.
            # Compare both with identical Philox draws, including dScores.
            plan.stochastic_rounding = True
            start = seed_gen.state_dict()
            baseline = run(True)
            end = seed_gen.state_dict()
            for precision in (DType.BF16, DType.MXFP8):
                prepared.save_preactivation = precision
                if precision == DType.MXFP8:
                    # Isolate down replay from compression in SwiGLU backward.
                    plan.replay_down = False
                    seed_gen.load_state_dict(start)
                    baseline = run(True)
                    plan.replay_down = True
                seed_gen.load_state_dict(start)
                replay = run(True)
                assert seed_gen.state_dict() == end
                for actual, ref in zip(replay, baseline, strict=True):
                    torch.testing.assert_close(actual, ref, rtol=0, atol=0)
            prepared.save_preactivation = None
        if not biased:
            plan.stochastic_rounding = True
            gu = NativeNVFP4Weight.prepare(packed_gu)
            down = NativeNVFP4Weight.prepare(packed_down)
            state = seed_gen.state_dict()
            first = run(True)
            # Each backward rounds both activation gradients and both transposes.
            activation_draws = plan.route.max_rows * (h + 2 * i)
            weight_draws = e * (2 * i * h + h * i)
            assert seed_gen.state_dict()["block_offset"] - state["block_offset"] == (
                len(routes) * (activation_draws + weight_draws) // 16
            )
            second = run(True)
            assert not torch.equal(first[2], second[2])  # input gradients
            for name, a, b in zip(names, first, second, strict=True):
                if name.startswith(("y", "dScores", "dDown")):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
            seed_gen.load_state_dict(state)
            replay = run(True)
            for a, b in zip(first, replay, strict=True):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
    finally:
        prepared.close()


def _check_owner_rounding(dev: torch.device) -> None:
    """A guest must use the owner's freshly gathered, identically rounded adjoint."""
    from ...rounding_rng import SeedGenerator
    from ..weights.blockscaled import NativeNVFP4Weight
    from ..weights.inkling_quant import InklingPackedWeight
    from .replicas import ReplicaPool, replicate_experts

    group = dist.group.WORLD
    assert group is not None and group.size() == 2
    rng = SeedGenerator(0xFEDCBA9876543210 + group.rank(), dev)
    rng.reserve_rounding(16 * (2**32 - 17 + group.rank()))
    # Slot 4 on rank 1 needs rank 0's seed, start block and expert index 1.
    ids = torch.tensor([[-1, -1, -1], [-1, 1, -1]], device=dev)

    def weight() -> NativeNVFP4Weight:
        x = torch.randn(3, 256, 128, device=dev, dtype=torch.bfloat16)
        return NativeNVFP4Weight.prepare(
            InklingPackedWeight.quantize(x, "nvfp4"), rounding_rng=rng
        )

    fresh = weight()
    # Simulate an FSDP reshard. The old forward object is now unusable.
    stale = replace(weight(), reload=lambda: fresh)
    initial = rng.state_dict()
    expected = [(fresh.materialize_adjoint(), rng.state_dict()) for _ in range(2)]
    pool = ReplicaPool(group)
    try:
        rng.load_state_dict(initial)
        gate, down, *_ = replicate_experts(ids, pool, stale, stale, None, None, None)
        assert rng.state_dict() == initial
        for bank, (ref, advanced) in zip((down, gate), expected, strict=True):
            assert isinstance(bank, NativeNVFP4Weight)
            restored = bank.for_backward()()
            assert rng.state_dict() == advanced
            assert restored.shape == (6, 256, 128)
            assert restored.cached_adjoint is None
            actual = restored.materialize_adjoint()
            assert rng.state_dict() == advanced
            for source, result in (
                (ref.qdata.mT, actual.qdata.mT),
                (ref.scale, actual.scale),
            ):
                assert torch.equal(
                    result[:3].view(torch.uint8), source.view(torch.uint8)
                )
                assert torch.count_nonzero(result[-1].view(torch.uint8)) == 0
                home = source[1].view(torch.uint8).clone()
                dist.broadcast(home, src=0)
                assert torch.equal(result[1 + 3 * group.rank()].view(torch.uint8), home)
        assert pool.generation == 0
    finally:
        pool.close()


def _worker(rank: int, store: str) -> None:
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl", init_method=f"file://{store}", rank=rank, world_size=2, device_id=dev
    )
    try:
        # Reuse the same ranks and compiled kernels, with fresh buffers per case.
        _check_owner_rounding(dev)
        _check_peer(dev)
        _check_peer(dev, biased="mxfp8")
        _check_peer(dev, biased="mxfp4")
        _check_peer(dev, biased="mxfp4", mx4_input=DType.MXFP8)
        _check_peer(dev, biased="nvfp4")
        _check_peer(dev, mixed=True, align_experts=True)
    finally:
        dist.destroy_process_group()


@pytest.mark.gpu(count=2, dedicated=True, sm=(100, 103))
def test_blockscaled_peer_reuse_matches_native_all_to_all(peer_store: str) -> None:
    torch.multiprocessing.spawn(_worker, args=(peer_store,), nprocs=2)


def _check_bf16(dev: torch.device) -> None:
    from loom.kernels.moe._testing import reference_moe
    from loom.kernels.moe.peer.native import PeerBank
    from loom.kernels.moe.torch_mlp import ReloadableWeight
    from loom.kernels.moe.weights.fp8_block import FP8BlockWeight
    from loom.kernels.moe.weights.inkling_quant import InklingPackedWeight
    from loom.kernels.moe.weights.mxfp4_decode import decode_weight
    from loom.layers import MoEWorkspace, build_moe_plan, run_moe

    group = dist.group.WORLD
    assert group is not None
    rank = dist.get_rank()
    torch.manual_seed(324 + rank)
    t, k, e, h, i, r = 131 - 17 * rank, 2, 3, 256, 128, 8
    reference = build_moe_plan(dev, backend="torch")
    prepared = build_moe_plan(
        dev,
        group=group,
        peer=MoEWorkspace(
            tokens_per_rank=131, topk=k, hidden=h, experts_per_rank=e, lora_rank=r
        ),
    )
    assert prepared._peer is not None
    prepared._peer.gate_chunk_rows = 73
    row = torch.arange(t, device=dev)
    ids = torch.stack(((row + rank) % e, torch.full_like(row, e + 1)), dim=-1).int()
    # Both routes belong to rank 0, so rank 1 must reload guest weights for dX.
    hot_ids = torch.stack((row % e, (row + 1) % e), dim=-1).int()
    x = torch.randn(t, h, device=dev, dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x)
    scores = torch.rand(t, k, device=dev, requires_grad=True)
    shapes = ((r, h), (e, i, r), (r, h), (e, i, r), (e, r, i), (h, r))
    factors = tuple(
        (torch.randn(shape, device=dev) * shape[-1] ** -0.5).requires_grad_()
        for shape in shapes
    )
    for idx in (0, 2, 5):
        dist.broadcast(factors[idx].detach(), src=0, group=group)

    def weight(fmt: DType, n: int, width: int) -> PeerBank:
        w = torch.randn(e, width, n, device=dev, dtype=x.dtype).mT * width**-0.5
        if fmt == DType.BF16:
            return w.requires_grad_()
        if fmt == DType.FP8_BLOCK:
            scales = torch.full((e, n // 128, width // 128), 0.013, device=dev)
            return FP8BlockWeight(
                (w / 0.013).to(torch.float8_e4m3fn).contiguous(), scales
            )
        if fmt == DType.MXFP4:
            blocks = torch.randint(
                256, (e, n, width // 32, 16), dtype=torch.uint8, device=dev
            )
            exponents = torch.randint(
                120, 124, blocks.shape[:-1], dtype=torch.uint8, device=dev
            )
            return ReloadableWeight(
                w.shape, dev, lambda: decode_weight(blocks, exponents)
            )
        return InklingPackedWeight.quantize(w, fmt)

    try:
        for fmt in (DType.BF16, DType.FP8_BLOCK, DType.MXFP8, DType.NVFP4, DType.MXFP4):
            w1, w2 = weight(fmt, 2 * i, h), weight(fmt, h, i)
            train = fmt == DType.BF16
            b1, b2 = (
                torch.randn(e, n, device=dev, dtype=x.dtype, requires_grad=train)
                for n in (2 * i, h)
            )
            lora = () if train else factors
            params = (x, scores, *lora)
            if isinstance(w1, Tensor) and isinstance(w2, Tensor):
                params += (w1, w2, b1, b2)
                # Replay must preserve exact dScores and dense weight gradients.
                for first, second, adapter, wrt in (
                    (w1.detach(), w2.detach(), (), (x, scores)),
                    (w1.detach(), w2.detach(), factors, (x, scores, *factors)),
                    (w1, w2, (), (x, scores, w1, w2)),
                ):
                    results = []
                    for replay in (False, True):
                        prepared._peer.replay_down = replay
                        prepared._peer.checkpoint_routes = replay
                        out = run_moe(
                            prepared,
                            x,
                            ids,
                            scores,
                            first,
                            second,
                            lora=adapter or None,
                        )
                        grads = torch.autograd.grad(out, wrt, dy)
                        results.append((out, *grads))
                    torch.testing.assert_close(*results, atol=0, rtol=0)

            def run(peer: bool) -> tuple[Tensor, ...]:
                apply = (
                    partial(run_moe, prepared)
                    if peer
                    else partial(reference_moe, reference, group=group)
                )
                y = apply(
                    x,
                    hot_ids if train else ids,
                    scores,
                    w1,
                    w2,
                    # Use FP32 scatter-add for the reference bias gradients.
                    gate_up_bias=b1 if peer else b1.float(),
                    down_bias=b2 if peer else b2.float(),
                    lora=lora or None,
                )
                if peer and train:
                    # Overwrite the forward scratch with a different placement.
                    with torch.no_grad():
                        run_moe(prepared, x, ids, scores, w1, w2)
                grads = list(torch.autograd.grad(y, params, dy))
                if lora:
                    _sum_shared_grads(grads, group)
                return y.detach(), *grads

            def check_saved(tensor: Tensor) -> Tensor:
                if train:
                    # Backward must not pin a full set of doubled expert banks.
                    assert tensor.shape not in ((2 * e, 2 * i, h), (2 * e, h, i))
                return tensor.detach()

            for save in (None, DType.MXFP8) if train else (DType.MXFP8,):
                reference.save_preactivation = prepared.save_preactivation = save
                ref = run(False)
                with torch.autograd.graph.saved_tensors_hooks(check_saved, lambda t: t):
                    actual = run(True)
                errors = torch.stack(
                    [
                        (a.float() - b.float()).norm()
                        / b.float().norm().clamp_min(1e-12)
                        for a, b in zip(actual, ref, strict=True)
                    ]
                )
                dist.all_reduce(errors, op=dist.ReduceOp.MAX)
                assert errors[0] < 0.001 and errors.max() < 0.012, (
                    fmt,
                    errors.tolist(),
                )
    finally:
        prepared.close()


def _check_transposed_replicas(dev: torch.device) -> None:
    from ..torch_mlp import ReloadableWeight
    from .replicas import ReplicaPool, replicate_experts

    group = dist.group.WORLD
    assert group is not None
    rank = group.rank()
    generator = torch.Generator().manual_seed(613)
    stored = torch.randn(2, 2, 48, 96, generator=generator).to(dev, torch.bfloat16)
    # Each rank borrows the other's second expert.
    ids = torch.tensor([[-1, 3], [-1, 1]], device=dev)
    expected = torch.cat((stored[rank], stored[1 - rank])).mT.clone()
    expected[2] = 0
    bank = stored[rank].mT
    pool = ReplicaPool(group)
    try:
        gate, *_ = replicate_experts(ids, pool, bank, bank, None, None, None)
        assert isinstance(gate, ReloadableWeight)
        staged = gate.dequantize()
        assert staged.is_contiguous()
        assert torch.equal(staged, expected)
    finally:
        pool.close()


def _check_duplicate_pulls(dev: torch.device) -> None:
    from loom.kernels.moe.peer.nvlink import gather_dy, gather_rows, prepare_peer_plan

    group = dist.group.WORLD
    assert group is not None
    rank = group.rank()
    plan = prepare_peer_plan(
        group, dev, max_rows=16, max_width=272, max_slots=32, max_routes=32
    )
    tokens = torch.arange(16 * 272, device=dev).view(16, 272).bfloat16()
    rows = tokens if rank == 0 else -tokens
    x, low = rows.split([256, 16], dim=1)
    plan.stage(x, extra=low)
    # Two distinct routes from the last remote token, a local row and padding.
    peer = (1 - rank) << 32
    source = torch.tensor([peer | 31, rank << 32, -1, peer | 30], device=dev)
    y, z, *_ = gather_rows(x, low, source, 2, plan, None)
    plan.synchronize()
    expected = torch.stack((-rows[-1], rows[0], torch.zeros_like(rows[0]), -rows[-1]))
    assert torch.equal(
        torch.cat((y, z), dim=1).view(torch.uint8), expected.view(torch.uint8)
    )

    # The same gradient is pulled once, then weighted separately for slots
    # 31 and 30. An invalid row must be zeroed on reuse.
    weights = torch.arange(1, 33, dtype=torch.float32, device=dev) / 32
    plan.stage(x, weights)
    y.fill_(float("nan"))
    gather_dy(plan, source, 2, y)
    plan.synchronize()
    target = expected[:, :256] * weights[[31, 0, 0, 30], None]
    assert torch.equal(y.view(torch.uint8), target.bfloat16().view(torch.uint8))


def _bf16_worker(rank: int, store: str) -> None:
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl", init_method=f"file://{store}", rank=rank, world_size=2, device_id=dev
    )
    try:
        _check_transposed_replicas(dev)
        # Exercise duplicate inputs and LoRA features with uneven peer lengths.
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr("loom.kernels.moe.peer.nvlink._MIN_STAGE_BYTES", 0)
            _check_bf16(dev)
            _check_duplicate_pulls(dev)
    finally:
        dist.destroy_process_group()


@pytest.mark.gpu(count=2, dedicated=True, sm=(90, 100, 103))
def test_bf16_peer_matches_all_to_all(peer_store: str) -> None:
    torch.multiprocessing.spawn(_bf16_worker, args=(peer_store,), nprocs=2)
