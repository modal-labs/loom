"""Run pytest on one Modal host. Example: LOOM_GPU=B300:2 modal run modal_test.py -q."""

from __future__ import annotations

import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

from modal_bench import examples_image, gpu

app = modal.App("loom-test")
cache = modal.Volume.from_name("loom-test-kernels", version=2, create_if_missing=True)
root = Path(__file__).parent
project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
image = (
    examples_image.pip_install(*project["optional-dependencies"]["dev"])
    .add_local_python_source("loom", "loom_miles", "examples", "modal_bench")
    .add_local_file(root / "pyproject.toml", "/root/pyproject.toml")
    .add_local_file(root / "conftest.py", "/root/conftest.py")
)


def _kernel_cache_env(directory: Path) -> dict[str, str]:
    driver_cache = directory / "cuda"
    driver_cache.mkdir(parents=True, exist_ok=True)
    # QuACK's own source hash doesn't cover Loom's custom epilogue classes.
    digest = hashlib.sha256()
    for path in sorted((root / "loom/kernels").rglob("*.py")):
        if not path.name.endswith("_test.py"):
            digest.update(path.relative_to(root).as_posix().encode())
            digest.update(path.read_bytes())
    return {
        "CUDA_CACHE_PATH": str(driver_cache),
        # Fetching each Triton IR file remotely costs more than recompiling.
        # Share these kernels across ranks and pytest workers on this host.
        "TRITON_CACHE_DIR": "/tmp/loom-triton",
        "TILELANG_CACHE_DIR": "/tmp/loom-tilelang",
        "FLA_CACHE_RESULTS": "1",
        "TORCHINDUCTOR_CACHE_DIR": str(directory / "inductor"),
        "QUACK_CACHE_DIR": str(directory / "quack" / digest.hexdigest()[:16]),
        "FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED": "1",
        "FLASH_ATTENTION_CUTE_DSL_CACHE_DIR": str(directory / "fa4"),
        "CUTE_DSL_CACHE_DIR": str(directory / "cute"),
        "MOK_CUTEDSL_CACHE_DIR": str(directory / "mok"),
    }


def _copy_tuning(source: Path, destination: Path) -> None:
    # Triton keys these timings by backend, kernel, input signature and configs.
    # Reusing them compiles just the winning FLA kernels on a fresh worker.
    for result in source.glob("*/*.autotune.json"):
        target = destination / result.relative_to(source)
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(result, target)


@app.function(image=image, gpu=gpu, cpu=16, timeout=3600, volumes={"/cache": cache})
def run_pytest(args: tuple[str, ...]) -> None:
    # Compiled objects contain both host code and GPU code.
    capability = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"], text=True
    ).splitlines()[0]
    directory = Path("/cache") / f"{platform.machine()}-sm{capability.replace('.', '')}"
    env = _kernel_cache_env(directory)
    local = Path(env["TRITON_CACHE_DIR"])
    shared = directory / "triton-tuning"
    _copy_tuning(shared, local)
    # TileLang treats a partially published kernel directory as a hard error.
    # Share a complete snapshot across workers and compile on local disk.
    tilelang = Path(env["TILELANG_CACHE_DIR"])
    snapshot = directory / "tilelang.tar"
    if snapshot.exists():
        shutil.unpack_archive(snapshot, tilelang, filter="data")
    try:
        subprocess.run(
            [sys.executable, "-m", "pytest", *args],
            cwd="/root",
            env={**os.environ, **env},
            check=True,
        )
        if tilelang.is_dir():
            with TemporaryDirectory(dir=directory) as temp:
                archive = shutil.make_archive(f"{temp}/cache", "tar", tilelang)
                os.replace(archive, snapshot)
    finally:
        _copy_tuning(local, shared)
        cache.commit()


@app.local_entrypoint()
def main(*args: str) -> None:
    run_pytest.remote(args)
