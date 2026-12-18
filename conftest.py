"""Select the Loom tests supported by the local CUDA devices."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import dataclass
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path

import pytest

# The distributed tests launch up to four CPU workers on the same host.
os.environ.setdefault("OMP_NUM_THREADS", "1")
# Keep Triton 3.9's fusion default for numerical comparisons.
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_setupnodes(config: pytest.Config) -> None:
    # xdist imports warning classes on receiver threads. Concurrent first
    # imports of CUTLASS can deadlock when two workers report DSL warnings.
    if config.option.markexpr != "not gpu" and find_spec("cutlass") is not None:
        import_module("cutlass")


def pytest_make_collect_report(collector: pytest.Collector) -> None:
    # Overlap the fork server's imports with collection of the full suite.
    # Start under pytest's output capture so child processes inherit it too.
    config = collector.config
    if (
        isinstance(collector, pytest.Module)
        and config.args_source == pytest.Config.ArgsSource.TESTPATHS
        and not config.option.collectonly
        and not config.option.keyword
        and config.option.markexpr in ("", "not gpu")
    ):
        from loom._testing import preload_cpu_workers

        preload_cpu_workers()


@dataclass
class _GPURequirement:
    count: int = 1
    sm: tuple[int, ...] | None = None
    sm_min: int = 0
    dedicated: bool = False

    def supports(self, sm: int) -> bool:
        return sm >= self.sm_min and (self.sm is None or sm in self.sm)


def _gpu_requirements(item: pytest.Item) -> list[_GPURequirement]:
    return [_GPURequirement(*m.args, **m.kwargs) for m in item.iter_markers("gpu")]


def _gpu_order(item: pytest.Item) -> tuple[bool, int, int]:
    requirements = _gpu_requirements(item)
    # Keep Blackwell-only cases together so striding spreads the H200 skips too.
    return (
        any(r.dedicated for r in requirements),
        max((r.count for r in requirements), default=0),
        max((min(r.sm) if r.sm else r.sm_min for r in requirements), default=0),
    )


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    # Sort after pytest applies selectors. Each Modal host takes a different
    # stride through the same list, spreading each GPU group across hosts.
    shard = os.environ.get("LOOM_TEST_SHARD")
    if shard or "PYTEST_XDIST_WORKER" in os.environ:
        items.sort(key=_gpu_order)
    if shard:
        index, count = map(int, shard.split("/"))
        if not 0 <= index < count:
            raise pytest.UsageError(f"Invalid LOOM_TEST_SHARD={shard}")
        # xdist checks collection consistency within a host. Let the runner
        # check it across hosts before accepting the combined result.
        if os.environ.get("PYTEST_XDIST_WORKER", "gw0") == "gw0":
            Path(os.environ["LOOM_TEST_COLLECTION"]).write_text(
                "\n".join(item.nodeid for item in items)
            )
        selected = items[index::count]
        config.hook.pytest_deselected(
            items=[item for i, item in enumerate(items) if i % count != index]
        )
        items[:] = selected


def _visible_devices(assigned: list[int]) -> str:
    # Spawned ranks see cuda:0..N-1. Preserve a host mask of indices or UUIDs.
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is None:
        return ",".join(map(str, assigned))
    visible = mask.split(",")
    return ",".join(visible[i] for i in assigned)


@pytest.fixture(autouse=True)
def _gpu_access(
    request: pytest.FixtureRequest,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[list[int]]:
    requirements = _gpu_requirements(request.node)
    if not requirements:
        yield []
        return

    import torch

    from loom._testing import reserve_gpus

    count = max(r.count for r in requirements)
    if any(r.count < 1 for r in requirements):
        pytest.fail("gpu(count=...) must be positive")
    available = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if available < count:
        pytest.skip(
            f"requires {count} CUDA {'GPU' if count == 1 else 'GPUs'}, found {available}"
        )
    if count > 1 and not torch.distributed.is_nccl_available():
        pytest.skip("multi-GPU tests require NCCL")
    devices = []
    for i in range(available):
        major, minor = torch.cuda.get_device_capability(i)
        if all(r.supports(10 * major + minor) for r in requirements):
            devices.append(i)
    if len(devices) < count:
        pytest.skip(f"GPU compute capability does not match {requirements}")

    parallel = "PYTEST_XDIST_WORKER" in os.environ
    if parallel:
        # Local xdist workers have separate base directories under one run directory.
        directory = tmp_path_factory.getbasetemp().parent
        reservation = reserve_gpus(
            directory, devices, count, dedicated=any(r.dedicated for r in requirements)
        )
    else:
        reservation = nullcontext(devices[:count])

    with reservation as assigned, torch.cuda.device(assigned[0]):
        # CUDA is already initialized here. Only fresh spawn workers see the mask.
        if count > 1:
            monkeypatch.setenv("CUDA_VISIBLE_DEVICES", _visible_devices(assigned))
        try:
            yield assigned
        finally:
            if parallel:
                for i in assigned:
                    torch.cuda.synchronize(i)
                torch.cuda.empty_cache()


@pytest.fixture
def peer_store(tmp_path: Path, _gpu_access: list[int]) -> str:
    """Rendezvous file for tests that exchange memory directly between two GPUs."""
    import torch

    a, b = _gpu_access[:2]
    if not (
        torch.cuda.can_device_access_peer(a, b)
        and torch.cuda.can_device_access_peer(b, a)
    ):
        pytest.skip("requires bidirectional CUDA peer access")
    return str(tmp_path / "store")
