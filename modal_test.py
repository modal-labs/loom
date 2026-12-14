"""Run pytest on one Modal host. Example: LOOM_GPU=B300:2 modal run modal_test.py -q."""

from __future__ import annotations

import os
import subprocess
import sys
import tomllib
from pathlib import Path

import modal

from modal_bench import examples_image, gpu, kernel_cache, kernel_volumes

app = modal.App("loom-test")
root = Path(__file__).parent
project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
image = (
    examples_image.pip_install(*project["optional-dependencies"]["dev"])
    .add_local_python_source("loom", "loom_miles", "examples", "modal_bench")
    .add_local_file(root / "pyproject.toml", "/root/pyproject.toml")
    .add_local_file(root / "conftest.py", "/root/conftest.py")
)


@app.function(image=image, gpu=gpu, cpu=16, timeout=3600, volumes=kernel_volumes)
def run_pytest(args: tuple[str, ...]) -> None:
    with kernel_cache() as cache:
        subprocess.run(
            [sys.executable, "-m", "pytest", *args],
            cwd="/root",
            env={**os.environ, **cache},
            check=True,
        )


@app.local_entrypoint()
def main(*args: str) -> None:
    run_pytest.remote(args)
