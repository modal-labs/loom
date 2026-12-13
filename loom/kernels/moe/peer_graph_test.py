"""Replay actual two-GPU peer routing with different IDs and ragged expert loads."""

from __future__ import annotations

from collections.abc import Sequence

import pytest
import torch
import torch.distributed as dist


def _worker(rank: int, store: str) -> None:
    from loom.kernels.moe.cute_mlp import routed_mlp
    from loom.kernels.moe.nvlink import PeerPlan, peer_moe, prepare_peer_plan
    from loom.layers import build_moe_plan, run_moe

    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl", init_method=f"file://{store}", rank=rank, world_size=2, device_id=dev
    )
    group = dist.group.WORLD
    assert group is not None
    # Reuse the CUDA contexts and compiled kernels across graph captures.
    for provider in ("peer", "mxfp8", "scatter", "scatter_dx"):
        e, h, i, t, k = 4, 256, 128, 257, 2
        torch.manual_seed(654 + rank)

        def value(shape: Sequence[int]) -> torch.Tensor:
            return (
                torch.randn(shape, device=dev, dtype=torch.bfloat16) * 0.0625
            ).requires_grad_()

        stream = torch.cuda.Stream(device=dev)
        stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(stream):
            x, w, d = value((t, h)), value((e, 2 * i, h)), value((e, h, i))
            if provider == "peer":
                # Resident GPT-OSS banks are transposed views of [E, in, out].
                w, d = value((e, h, 2 * i)).mT, value((e, i, h)).mT
            dy = torch.randn_like(x)
            ids = torch.rand(t, 2 * e, device=dev).topk(k).indices.int()
            scores = torch.rand(t, k, device=dev, requires_grad=True)
            weights = w, d
            if provider in {"peer", "mxfp8"}:
                if provider == "mxfp8":
                    from loom.kernels.moe.mxfp8_training import MXFP8TrainingWeight

                    w, d = (v.detach().float().requires_grad_() for v in (w, d))
                    weights = MXFP8TrainingWeight(w), MXFP8TrainingWeight(d)
                plan = prepare_peer_plan(
                    group,
                    dev,
                    max_rows=2 * t * k,
                    max_slots=t * k,
                    max_width=h,
                    graphable=True,
                    gate_chunk_rows=237,  # cut through experts and MXFP8 vertical blocks
                )
            else:
                from loom.kernels.moe.scatter import prepare_scatter_moe

                plan = prepare_scatter_moe(
                    group,
                    dev,
                    tokens=t,
                    topk=k,
                    hidden=h,
                    experts_per_rank=e,
                    capacity=2 * t * k,
                )
            leaves = x, scores, w, d
            reference = build_moe_plan(
                dev, group=group, backend="torch", save_preactivation=None
            )

            def forward(routes: torch.Tensor, peer: bool) -> torch.Tensor:
                args = x, routes, scores, *weights
                if not peer and provider != "mxfp8":
                    return run_moe(reference, *args)
                if isinstance(plan, PeerPlan):
                    # For MXFP8 compare against a single wave in the same expert order.
                    plan.gate_chunk_rows = 237 if peer else None
                    return peer_moe(
                        *args, plan=plan, lora=None, local_mlp=routed_mlp, options={}
                    )
                from loom.kernels.moe.scatter import scatter_moe

                return scatter_moe(
                    x,
                    routes,
                    scores,
                    w,
                    d,
                    plan=plan,
                    scatter_forward=provider == "scatter",
                )

            def run(peer: bool) -> tuple[torch.Tensor, ...]:
                y = forward(ids, peer)
                return (y, *torch.autograd.grad(y, leaves, dy))

            def check(
                values: Sequence[torch.Tensor], ref: Sequence[torch.Tensor]
            ) -> None:
                for a, b in zip(values, ref, strict=True):
                    error = (a.float() - b.float()).norm() / b.float().norm().clamp_min(
                        1.0e-12
                    )
                    assert error < 0.02, (provider, error.item())

            for _ in range(2):
                check(run(True), run(False))
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                replayed = run(True)
            for shift in (0, 3):
                ids.copy_((ids + shift) % (2 * e))
                graph.replay()
                check(replayed, run(False))
            stream.synchronize()
            graph.reset()
            if isinstance(plan, PeerPlan):
                # The autograd graph holds the plan. Release symmetric memory
                # while its NCCL communicator is still alive.
                del replayed, plan
            else:

                def two_passes(peer: bool) -> tuple[torch.Tensor, ...]:
                    # A second forward may reuse the FABRIC slots before the
                    # first backward reads its scores' saved expert outputs.
                    y1 = forward(ids, peer)
                    y2 = forward((ids + e) % (2 * e), peer)
                    return torch.autograd.grad((y1, y2), leaves, (dy, -dy))

                check(two_passes(True), two_passes(False))
                plan.close()
                plan.close()
                with pytest.raises(RuntimeError, match="plan is closed"):
                    run(True)
    # On capture failure, let spawn tear down the peer. Destroying NCCL
    # communicators can block on work in an invalid graph.
    dist.destroy_process_group()


@pytest.mark.gpu(count=2, sm=(100, 103))
def test_dynamic_peer_routes_cuda_graph(peer_store: str) -> None:
    pytest.importorskip("quack")
    torch.multiprocessing.spawn(_worker, args=(peer_store,), nprocs=2)
