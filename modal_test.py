"""Run pytest on one Modal host. Example: LOOM_GPU=B300:2 modal run modal_test.py -q."""

from __future__ import annotations

import hashlib
import os
import platform
import subprocess
import sys
import tomllib
from pathlib import Path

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


def _kernel_cache_env() -> dict[str, str]:
    # Compiled objects contain both host code and GPU code.
    capability = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"], text=True
    ).splitlines()[0]
    directory = Path("/cache") / f"{platform.machine()}-sm{capability.replace('.', '')}"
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
        "TORCHINDUCTOR_CACHE_DIR": str(directory / "inductor"),
        "QUACK_CACHE_DIR": str(directory / "quack" / digest.hexdigest()[:16]),
        "FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED": "1",
        "FLASH_ATTENTION_CUTE_DSL_CACHE_DIR": str(directory / "fa4"),
        "CUTE_DSL_CACHE_DIR": str(directory / "cute"),
        "MOK_CUTEDSL_CACHE_DIR": str(directory / "mok"),
    }


@app.function(image=image, gpu=gpu, cpu=16, timeout=3600, volumes={"/cache": cache})
def run_pytest(args: tuple[str, ...]) -> None:
    # Distributed cases spawn their own ranks on this host.
    subprocess.run(
        [sys.executable, "-m", "pytest", *args],
        cwd="/root",
        env={**os.environ, **_kernel_cache_env()},
        check=True,
    )
    cache.commit()


@app.local_entrypoint()
def main(*args: str) -> None:
    run_pytest.remote(args)
