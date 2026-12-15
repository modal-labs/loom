"""Select the Loom tests supported by the local CUDA devices."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

# The distributed tests launch up to four CPU workers on the same host.
os.environ.setdefault("OMP_NUM_THREADS", "1")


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


def pytest_itemcollected(item: pytest.Item) -> None:
    for marker in item.iter_markers("gpu"):
        count = marker.args[0] if marker.args else marker.kwargs.get("count", 1)
        if count > 1:
            item.add_marker(pytest.mark.multi_gpu)
            break


def _require_gpu(
    *, count: int = 1, sm: tuple[int, ...] | None = None, sm_min: int = 0
) -> None:
    import torch

    available = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if available < count:
        pytest.skip(
            f"requires {count} CUDA {'GPU' if count == 1 else 'GPUs'}, found {available}"
        )
    if count > 1 and not torch.distributed.is_nccl_available():
        pytest.skip("multi-GPU tests require NCCL")
    for i in range(count):
        major, minor = torch.cuda.get_device_capability(i)
        actual = 10 * major + minor
        if sm is not None and actual not in sm:
            supported = " or ".join(f"SM{arch}" for arch in sm)
            pytest.skip(f"requires {supported}, GPU {i} is SM{actual}")
        if actual < sm_min:
            pytest.skip(f"requires SM{sm_min} or newer, GPU {i} is SM{actual}")


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    for marker in item.iter_markers("gpu"):
        _require_gpu(*marker.args, **marker.kwargs)


@pytest.fixture
def peer_store(tmp_path: Path) -> str:
    """Rendezvous file for tests that exchange memory directly between two GPUs."""
    import torch

    if not (
        torch.cuda.can_device_access_peer(0, 1)
        and torch.cuda.can_device_access_peer(1, 0)
    ):
        pytest.skip("requires bidirectional CUDA peer access")
    return str(tmp_path / "store")
