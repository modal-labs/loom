"""Replay actual two-GPU peer routing with different IDs and ragged expert loads."""

import pytest
import torch
import torch.distributed as dist


def _worker(rank, store):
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

        def value(shape):
            return (
                torch.randn(shape, device=dev, dtype=torch.bfloat16) * 0.0625
            ).requires_grad_()

        stream = torch.cuda.Stream(device=dev)
        stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(stream):
            x, w, d = value((t, h)), value((e, 2 * i, h)), value((e, h, i))
            dy = torch.randn_like(x)
            ids = torch.rand(t, 2 * e, device=dev).topk(k).indices
            scores = torch.rand(t, k, device=dev, requires_grad=True)
            args = x, ids, scores, w, d
            leaves = x, scores, w, d
            plan = prepare_peer_plan(
                dist.group.WORLD,
                dev,
                max_rows=2 * t * k,
                max_slots=t * k,
                max_width=h,
                graphable=True,
            )

            def run(peer):
                y = routed_moe(
                    *args,
                    group=dist.group.WORLD,
                    backend="cute" if peer else "torch",
                    peer_plan=plan if peer else None,
                )
                return (y, *torch.autograd.grad(y, leaves, dy))

            def check(values, ref):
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
def test_dynamic_peer_routes_cuda_graph(tmp_path):
    pytest.importorskip("quack")
    torch.multiprocessing.spawn(_worker, args=(str(tmp_path / "store"),), nprocs=2)
