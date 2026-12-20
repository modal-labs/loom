from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from unittest.mock import Mock

import pytest

from ._testing import reserve_gpus


def test_gpu_shards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from conftest import pytest_collection_modifyitems

    def case(name: str, **kwargs: object) -> pytest.Item:
        item = Mock(nodeid=name)
        item.iter_markers.return_value = [pytest.mark.gpu(**kwargs).mark]
        return item

    items = [
        case("blackwell", count=2, dedicated=True, sm=(100, 103)),
        case("pair", count=2, dedicated=True, sm_min=90),
        case("a"),
        case("b"),
        case("single", dedicated=True),
        case("shared_pair", count=2),
    ]
    path = tmp_path / "collection"
    monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw0")
    monkeypatch.setenv("LOOM_TEST_COLLECTION", str(path))
    for i, expected in enumerate(
        (["a", "shared_pair", "pair"], ["b", "single", "blackwell"])
    ):
        monkeypatch.setenv("LOOM_TEST_SHARD", f"{i}/2")
        selected = items.copy()
        pytest_collection_modifyitems(Mock(), selected)
        assert [item.nodeid for item in selected] == expected
        assert path.read_text().splitlines() == [
            "a",
            "b",
            "shared_pair",
            "single",
            "pair",
            "blackwell",
        ]


def test_shard_failures() -> None:
    from modal_test import ShardResult, _summarize

    ok = ShardResult("same", 0.1, 1, 0)
    empty = ShardResult("same", 0.1, 0, 0)
    _summarize([ok, empty])
    with pytest.raises(RuntimeError, match="shard.*failed"):
        _summarize([ValueError("remote failure"), ok])
    with pytest.raises(RuntimeError, match="different tests"):
        _summarize([ok, ShardResult("different", 0.1, 1, 0)])
    with pytest.raises(RuntimeError, match="No tests"):
        _summarize([empty, empty])


def test_benchmark_clusters_use_full_hosts() -> None:
    from modal_bench import _worker_layout

    assert _worker_layout("B300", 16) == (2, 8)
    assert _worker_layout("GB200", 32) == (8, 4)
    with pytest.raises(ValueError, match="8 GPUs per host"):
        _worker_layout("B300", 12)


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
    pytest.importorskip("fcntl")
    monkeypatch.setattr("loom._testing.sleep", Mock(side_effect=BlockingIOError))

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


def test_disjoint_gpu_pairs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from conftest import _visible_devices

    pytest.importorskip("fcntl")
    with ExitStack() as busy, reserve_gpus(tmp_path, [0, 2], 2, dedicated=True):
        busy.enter_context(reserve_gpus(tmp_path, [3], 1, dedicated=True))

        def release_gpu(_: float) -> None:
            monkeypatch.setattr("loom._testing.sleep", Mock(side_effect=AssertionError))
            # While our pair waits for GPU 3, GPU 1 must still be available.
            with reserve_gpus(tmp_path, [1], 1, dedicated=True):
                busy.close()

        monkeypatch.setattr("loom._testing.sleep", release_gpu)
        with reserve_gpus(tmp_path, [0, 1, 2, 3], 2, dedicated=True) as pair:
            assert pair == [1, 3]
            monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
            assert _visible_devices(pair) == "1,3"
            monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-a,GPU-b,GPU-c,GPU-d")
            assert _visible_devices(pair) == "GPU-b,GPU-d"
