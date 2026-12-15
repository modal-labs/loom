"""Run pytest on one Modal host. Use --gpu-suite for one worker per GPU."""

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


def _gpu_suite() -> tuple[tuple[str, ...], ...]:
    import torch

    count = torch.cuda.device_count()
    if not count:
        raise RuntimeError("The GPU suite requires at least one visible GPU")
    # Preserve the host's device mapping, including UUIDs and noncontiguous IDs.
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = visible.split(",")[:count] if visible else map(str, range(count))
    workers = [
        f"--tx=popen//env:CUDA_VISIBLE_DEVICES={device.strip()}" for device in devices
    ]
    parallel = ("--dist=load", "--maxschedchunk=1", *workers)
    report = ("-q", "-rs", "--durations=5")
    return (
        ("-m", "gpu and not multi_gpu", *parallel, *report),
        ("-m", "multi_gpu", *report),
    )


@app.function(image=image, gpu=gpu, cpu=16, timeout=3600, volumes=kernel_volumes)
def run_pytest(args: tuple[str, ...]) -> None:
    batches = _gpu_suite() if args == ("--gpu-suite",) else (args,)
    failure = None
    with kernel_cache() as cache:
        for batch in batches:
            # Wait for all single-GPU workers to exit before using the entire host.
            result = subprocess.run(
                [sys.executable, "-m", "pytest", *batch],
                cwd="/root",
                env={**os.environ, **cache},
            )
            # pytest exits with 1 for test failures. Still run the distributed tests.
            if result.returncode == 1:
                failure = result
            else:
                result.check_returncode()
    if failure is not None:
        failure.check_returncode()


@app.local_entrypoint()
def main(*args: str) -> None:
    run_pytest.remote(args)
