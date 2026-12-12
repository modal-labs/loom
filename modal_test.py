"""Run pytest on one Modal host. Example: LOOM_GPU=B300:2 modal run modal_test.py -q."""

from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

import modal

from modal_bench import base_image, gpu

app = modal.App("loom-test")
root = Path(__file__).parent
project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
image = (
    base_image.pip_install(*project["optional-dependencies"]["dev"])
    .add_local_python_source("loom", "modal_bench")
    .add_local_file(root / "pyproject.toml", "/root/pyproject.toml")
    .add_local_file(root / "conftest.py", "/root/conftest.py")
)


@app.function(image=image, gpu=gpu, cpu=8, timeout=3600)
def run_pytest(args: tuple[str, ...]) -> None:
    # Distributed cases spawn their own ranks on this host.
    subprocess.run([sys.executable, "-m", "pytest", *args], cwd="/root", check=True)


@app.local_entrypoint()
def main(*args: str) -> None:
    run_pytest.remote(args)
