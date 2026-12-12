"""Run with pytest on two peer-addressable Blackwell GPUs."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import pytest
import torch
import torch.distributed as dist
from torch import Tensor

from loom.numerics import DType

GateUpBackend = Literal["peer", "staged", "dist-moe"]
FP4 = Literal["mxfp4", "nvfp4"]

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.device_count() < 2
    or torch.cuda.get_device_capability()[0] != 10,
    reason="requires two peer-addressable Blackwell GPUs",
)


def _worker(
    rank: int,
    store: str,
    backend: GateUpBackend,
    align_experts: bool,
    fuse_gate_grad_cast: bool,
    mixed: bool = False,
    biased: FP4 | None = None,
) -> None:
    from loom.kernels.blockscaled_moe import NativeMXFP4Weight, NativeNVFP4Weight
    from loom.kernels.inkling_quant import InklingPackedWeight
    from loom.kernels.nvfp4_peer_moe import prepare_fp4_peer_moe
    from loom.kernels.rounding_rng import SeedGenerator
    from loom.layers import moe_fn

    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl", init_method=f"file://{store}", rank=rank, world_size=2, device_id=dev
    )
    group = dist.group.WORLD
    t, k, e, h, i = 131, 2, 3, 256, 128
    r = 5 if biased else 16
    seed_gen = SeedGenerator(5611 + rank, dev)
    plan = prepare_fp4_peer_moe(
        group,
        dev,
        tokens=t,
        topk=k,
        hidden=h,
        experts_per_rank=e,
        rank=r + (-r % 8),
        capacity=t * k + 17,
        align_experts=align_experts,
        rounding_rng=seed_gen,
    )
    try:
        if biased:
            plan.gate_chunk_rows = 73  # split experts and leave a partial final wave
        plan.gate_up_backend = backend
        plan.fuse_gate_grad_cast = fuse_gate_grad_cast
        if backend != "peer":
            plan.scatter_dx = True
            plan.gather_dy = True
            plan.fuse_activation_cast = True
        torch.manual_seed(4801 + rank)

        def packed_weight(n: int, width: int) -> InklingPackedWeight:
            w = torch.randn(e, n, width, dtype=torch.bfloat16, device=dev) * width**-0.5
            return InklingPackedWeight.quantize(w, "nvfp4")

        def mx_bank(n: int, width: int) -> NativeMXFP4Weight:
            shape = (e, n, width // 32)
            codes = torch.randint(256, (*shape, 16), dtype=torch.uint8, device=dev)
            scales = torch.randint(120, 124, shape, dtype=torch.uint8, device=dev)
            return NativeMXFP4Weight.from_checkpoint(codes, scales)

        if biased == "mxfp4":
            gu, down = mx_bank(2 * i, h), mx_bank(h, i)
        else:
            packed_gu, packed_down = packed_weight(2 * i, h), packed_weight(h, i)
            gu = NativeNVFP4Weight.prepare(packed_gu, adjoint_mode="dynamic-rne")
            down = NativeNVFP4Weight.prepare(packed_down, adjoint_mode="dynamic-rne")
        options = {"activation": "softcapped_swiglu"}
        if biased:
            t -= 21 * rank
            options = dict(
                activation="clipped_swiglu",
                ordered_bf16_sum=True,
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
        # One route per owner per token. The second pass changes which experts
        # receive no rows. Both include spare capacity on each rank.
        routes = (
            torch.stack(((row + rank) % e, torch.full_like(row, e + 1)), dim=-1).int(),
            torch.stack((torch.full_like(row, 2), e + (row + rank) % e), dim=-1).int(),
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

        if backend == "dist-moe" and align_experts:
            from loom.kernels.dist_nvfp4_dispatch import gather_gate_up_dist
            from loom.kernels.nvfp4_peer_gather import publish_nvfp4_rows
            from loom.kernels.nvlink_moe import _device_routes

            source, _, ends = _device_routes(
                routes[0], e, plan.route, row_alignment=128
            )
            cu = torch.nn.functional.pad(ends, (1, 0))
            assert not (cu % 128).any()
            with torch.no_grad():
                publish_nvfp4_rows(xs[0], plan.route, dist_layout=True)
                plan.route.synchronize()
                pre = gather_gate_up_dist(
                    xs[0], source, cu, gu, plan.route, k, assume_aligned=True
                )
                assert (source < 0).any()
                assert (pre[source < 0] == 0).all()
                plan.route.synchronize()

        # Exercise a frozen pass and an odd rank in the same padded workspace.
        adapters = (None if biased else factors, factors)

        def run(peer: bool) -> list[Tensor]:
            view = plan.for_tokens(t) if biased else plan
            ys = []
            for x, ids, s, assignment, lora in zip(
                xs, routes, scores, assignments, adapters, strict=True
            ):
                if mixed and not peer:
                    # Independent single-adapter all-to-all reference. Each
                    # output depends only on the adapter assigned to that token.
                    separate = [
                        moe_fn(
                            x,
                            ids,
                            s,
                            gu,
                            down,
                            group=group,
                            lora=tuple(w[a] for w in factors),
                            backend="cute",
                            **options,
                        )
                        for a in range(2)
                    ]
                    ys.append(torch.where(assignment[:, None] == 0, *separate))
                else:
                    ys.append(
                        moe_fn(
                            x,
                            ids,
                            s,
                            gu,
                            down,
                            group=group,
                            lora=lora,
                            backend="peer" if peer else "cute",
                            peer_plan=view if peer else None,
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
                    for idx in (2, 4, 7):  # replicated gate-A, up-A and down-B
                        grads[idx] = grads[idx].contiguous()
                        dist.all_reduce(grads[idx], group=group)
                values.extend(grads)
            return values

        # The serial reference uses deterministic MXFP8 casts.
        assert plan.stochastic_rounding
        plan.stochastic_rounding = False
        expected, got = run(False), run(True)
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
            # Both route tables are live across scratch reuse. Compare with
            # identical Philox draws, including the gradient through the router.
            adapters = (factors, factors)
            plan.stochastic_rounding = True
            start = seed_gen.state_dict()
            baseline = run(True)
            end = seed_gen.state_dict()
            for precision in (DType.BF16, DType.MXFP8):
                plan.save_preactivation = precision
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
            plan.save_preactivation = None
        if fuse_gate_grad_cast:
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
            # Exercise local, push and peer-gather casting plus both dX epilogues
            # using the same random words for the same expert row/column.
            plan.fuse_gate_grad_cast = False
            for plan.scatter_dx, plan.gather_dy, plan.push_dy in (
                (False, False, False),
                (True, False, True),
                (True, True, False),
            ):
                seed_gen.load_state_dict(state)
                compare(run(True), first)
    finally:
        plan.close()
        dist.destroy_process_group()


@pytest.mark.parametrize(
    ("backend", "align_experts", "fuse_gate_grad_cast"),
    [
        ("peer", False, False),
        ("staged", False, False),
        ("staged", False, True),
        ("dist-moe", False, False),
        ("dist-moe", True, False),
    ],
)
def test_nvfp4_peer_reuse_matches_native_all_to_all(
    tmp_path: Path,
    backend: GateUpBackend,
    align_experts: bool,
    fuse_gate_grad_cast: bool,
) -> None:
    if backend == "dist-moe":
        pytest.importorskip("dist_moe")
    torch.multiprocessing.spawn(
        _worker,
        args=(str(tmp_path / "store"), backend, align_experts, fuse_gate_grad_cast),
        nprocs=2,
    )


@pytest.mark.parametrize("precision", ["mxfp4", "nvfp4"])
def test_biased_peer_with_unequal_inputs(tmp_path: Path, precision: FP4) -> None:
    torch.multiprocessing.spawn(
        _worker,
        args=(str(tmp_path / "store"), "staged", False, False, False, precision),
        nprocs=2,
    )


@pytest.mark.parametrize("align_experts", [False, True])
def test_mixed_adapter_slots_match_independent_lora(
    tmp_path: Path, align_experts: bool
) -> None:
    torch.multiprocessing.spawn(
        _worker,
        args=(str(tmp_path / "store"), "staged", align_experts, True, True),
        nprocs=2,
    )
