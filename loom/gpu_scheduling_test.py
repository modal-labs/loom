from __future__ import annotations

from pathlib import Path

import pytest

from ._testing import reserve_gpus


def test_compiled_cache_separates_host_instructions(tmp_path: Path) -> None:
    from modal_bench import _compiled_cache_dir

    root = tmp_path / "x86_64-sm90"
    avx2 = _compiled_cache_dir(root, "flags\t: avx avx2")
    assert avx2 == _compiled_cache_dir(root, "flags: avx2  avx")
    assert avx2 != _compiled_cache_dir(root, "flags: avx avx2 avx512f")
    assert _compiled_cache_dir(root, "Features: asimd").parent == root
    assert not _compiled_cache_dir(root, "model name: unknown").is_relative_to(root)


def test_gpu_reservations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Separate file opens contend even in one process. Fail instead of waiting
    # when the test deliberately requests an incompatible reservation.
    fcntl = pytest.importorskip("fcntl")
    flock = fcntl.flock
    monkeypatch.setattr(
        fcntl, "flock", lambda fd, mode: flock(fd, mode | fcntl.LOCK_NB)
    )

    with reserve_gpus(tmp_path, [0], 1):
        with reserve_gpus(tmp_path, [0, 1], 2) as shared:
            assert shared == [0, 1]
            with reserve_gpus(tmp_path, [0, 1], 2) as other:
                assert other == shared
        with reserve_gpus(tmp_path, [0, 1], 1, dedicated=True) as exclusive:
            assert exclusive == [1]
        with (
            pytest.raises(BlockingIOError),
            reserve_gpus(tmp_path, [0, 1], 2, dedicated=True),
        ):
            pytest.fail("a dedicated test overlapped a shared test")

    with reserve_gpus(tmp_path, [0, 1], 2, dedicated=True):
        for i in (0, 1):
            with (
                pytest.raises(BlockingIOError),
                reserve_gpus(tmp_path, [i], 1),
            ):
                pytest.fail("a shared test overlapped a dedicated test")
