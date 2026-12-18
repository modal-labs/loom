"""Replay actual two-GPU peer routing with different IDs and ragged expert loads."""

from __future__ import annotations

from collections.abc import Sequence

import pytest
import torch
import torch.distributed as dist


def _worker(rank: int, store: str) -> None:
    from loom.kernels.moe._testing import reference_moe
    from loom.layers import MoEWorkspace, build_moe_plan, run_moe
    from loom.numerics import DType

    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl", init_method=f"file://{store}", rank=rank, world_size=2, device_id=dev
    )
    group = dist.group.WORLD
    assert group is not None
    # Reuse the CUDA contexts and compiled kernels across graph captures.
    for provider in ("bf16", "mxfp8"):
        e, h, i, t, k = 4, 256, 128, 257, 4
        torch.manual_seed(654 + rank)

        def value(shape: Sequence[int]) -> torch.Tensor:
            return (
                torch.randn(shape, device=dev, dtype=torch.bfloat16) * 0.0625
            ).requires_grad_()

        stream = torch.cuda.Stream(device=dev)
        stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(stream):
            x, w, d = value((t, h)), value((e, 2 * i, h)), value((e, h, i))
            if provider == "bf16":
                # Resident GPT-OSS banks are transposed views of [E, in, out].
                w, d = value((e, h, 2 * i)).mT, value((e, i, h)).mT
            dy = torch.randn_like(x)
            ids = torch.rand(t, 2 * e, device=dev).topk(k).indices.int()
            scores = torch.rand(t, k, device=dev, requires_grad=True)
            weights = w, d
            if provider == "mxfp8":
                from loom.kernels.moe.weights.mxfp8_training import MXFP8TrainingWeight

                w, d = (v.detach().float().requires_grad_() for v in (w, d))
                weights = MXFP8TrainingWeight(w), MXFP8TrainingWeight(d)
            leaves = x, scores, w, d
            plan = build_moe_plan(
                dev,
                group=group,
                save_preactivation=None,
                peer=MoEWorkspace(
                    tokens_per_rank=t,
                    topk=k,
                    hidden=h,
                    experts_per_rank=e,
                    compute=DType.MXFP8 if provider == "mxfp8" else None,
                    mxfp8_training=provider == "mxfp8",
                ),
            )
            assert plan._peer is not None
            assert plan._peer.route.max_rows == (t * k if provider == "mxfp8" else t)
            assert (plan._peer._slots is None) == (provider == "mxfp8")
            reference = build_moe_plan(dev, backend="torch", save_preactivation=None)

            def forward(routes: torch.Tensor, peer: bool) -> torch.Tensor:
                if not peer and provider != "mxfp8":
                    return reference_moe(
                        reference, x, routes, scores, *weights, group=group
                    )
                assert plan._peer is not None
                # Compare trainable MXFP8 to a single wave in the same order.
                plan._peer.gate_chunk_rows = 237 if peer else None
                return run_moe(plan, x, routes, scores, *weights)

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

            def check_bytes(
                values: Sequence[torch.Tensor], ref: Sequence[torch.Tensor]
            ) -> None:
                for a, b in zip(values, ref, strict=True):
                    assert torch.equal(
                        a.contiguous().view(torch.uint8),
                        b.contiguous().view(torch.uint8),
                    )

            # Compare selective replay to the same waves without a second
            # dispatch. Exercise the large-batch policy on a small graph.
            plan.save_preactivation = DType.BF16
            expected = run(True)
            plan._peer.checkpoint_routes = True
            check_bytes(run(True), expected)
            # Capture deduplicated X and dY on small inputs. Compare every
            # output and gradient to direct pulls, including after rerouting.
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr("loom.kernels.moe.peer.nvlink._MIN_STAGE_BYTES", 0)
                actual = run(True)
                check_bytes(actual, expected)
                check(actual, run(False))
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    replayed = run(True)
            for routes in (ids % e, (ids + 3) % (2 * e)):
                ids.copy_(routes)
                graph.replay()
                check(replayed, run(False))
                check_bytes(replayed, run(True))
            stream.synchronize()
            graph.reset()
            del replayed
            plan.close()
    # On capture failure, let spawn tear down the peer. Destroying NCCL
    # communicators can block on work in an invalid graph.
    dist.destroy_process_group()


@pytest.mark.gpu(count=2, dedicated=True, sm=(100, 103))
def test_dynamic_peer_routes_cuda_graph(peer_store: str) -> None:
    pytest.importorskip("quack")
    torch.multiprocessing.spawn(_worker, args=(peer_store,), nprocs=2)
