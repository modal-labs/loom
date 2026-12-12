"""Replay actual two-GPU peer routing with different IDs and ragged expert loads."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest
import torch
import torch.distributed as dist


def _worker(rank: int, store: str, provider: str) -> None:
    from loom.kernels.nvlink_moe import prepare_peer_plan
    from loom.layers import routed_moe

    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl", init_method=f"file://{store}", rank=rank, world_size=2, device_id=dev
    )
    try:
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
            args = x, ids, scores, w, d
            leaves = x, scores, w, d
            if provider in {"peer", "mxfp8"}:
                if provider == "mxfp8":
                    from loom.kernels.mxfp8_training import MXFP8TrainingWeight

                    w, d = (v.detach().float().requires_grad_() for v in (w, d))
                    args = (
                        x,
                        ids,
                        scores,
                        MXFP8TrainingWeight(w),
                        MXFP8TrainingWeight(d),
                    )
                    leaves = x, scores, w, d
                plan = prepare_peer_plan(
                    dist.group.WORLD,
                    dev,
                    max_rows=2 * t * k,
                    max_slots=t * k,
                    max_width=h,
                    graphable=True,
                    gate_chunk_rows=237,  # cut through experts and MXFP8 vertical blocks
                )
                options = {"backend": "peer", "peer_plan": plan}
            else:
                from loom.kernels.scatter_moe import prepare_scatter_moe

                plan = prepare_scatter_moe(
                    dist.group.WORLD,
                    dev,
                    tokens=t,
                    topk=k,
                    hidden=h,
                    experts_per_rank=e,
                    capacity=2 * t * k,
                )
                options = {
                    "backend": "scatter",
                    "scatter_plan": plan,
                    "kernel_options": {"scatter_forward": provider == "scatter"},
                }

            def run(peer: bool) -> tuple[torch.Tensor, ...]:
                if provider == "mxfp8":
                    # Keep the full expert ordering and compare against a single wave.
                    plan.gate_chunk_rows = 237 if peer else None
                y = routed_moe(
                    *args,
                    group=dist.group.WORLD,
                    **(
                        options if peer or provider == "mxfp8" else {"backend": "torch"}
                    ),
                )
                return (y, *torch.autograd.grad(y, leaves, dy))

            def check(
                values: Sequence[torch.Tensor], ref: Sequence[torch.Tensor]
            ) -> None:
                for a, b in zip(values, ref, strict=True):
                    error = (a.float() - b.float()).norm() / b.float().norm().clamp_min(
                        1.0e-12
                    )
                    assert error < 0.02, error.item()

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
            if provider in {"peer", "mxfp8"}:
                # The autograd graph holds the plan. Release symmetric memory
                # while its NCCL communicator is still alive.
                del replayed, options, plan
            else:

                def two_passes(opt: dict[str, object]) -> tuple[torch.Tensor, ...]:
                    # A second forward may reuse the FABRIC slots before the
                    # first backward reads its scores' saved expert outputs.
                    y1 = routed_moe(*args, group=dist.group.WORLD, **opt)
                    y2 = routed_moe(
                        x,
                        (ids + e) % (2 * e),
                        scores,
                        w,
                        d,
                        group=dist.group.WORLD,
                        **opt,
                    )
                    return torch.autograd.grad((y1, y2), leaves, (dy, -dy))

                check(two_passes(options), two_passes({"backend": "torch"}))
                plan.close()
                plan.close()
                with pytest.raises(RuntimeError, match="plan is closed"):
                    run(True)
    except Exception:
        # Let spawn tear down the peer if an ongoing capture failed. NCCL
        # communicator destruction can block on work in the invalid graph.
        raise
    else:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.device_count() < 2
    or torch.cuda.get_device_capability()[0] != 10,
    reason="requires two peer-addressable Blackwell GPUs",
)
@pytest.mark.parametrize("provider", ["peer", "mxfp8", "scatter", "scatter_dx"])
def test_dynamic_peer_routes_cuda_graph(tmp_path: Path, provider: str) -> None:
    pytest.importorskip("quack")
    torch.multiprocessing.spawn(
        _worker, args=(str(tmp_path / "store"), provider), nprocs=2
    )
