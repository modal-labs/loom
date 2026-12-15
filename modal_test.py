"""Run pytest on Modal. Example: LOOM_GPU=B300:2 modal run modal_test.py --shards 2 -m gpu."""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import tomllib
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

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


@dataclass
class ShardResult:
    collection: str
    seconds: float
    tests: int
    skipped: int


@app.function(image=image, gpu=gpu, cpu=16, timeout=3600, volumes=kernel_volumes)
def run_pytest(index: int, shards: int, args: tuple[str, ...]) -> ShardResult | None:
    with (
        kernel_cache(shard=index if shards > 1 else None) as cache,
        TemporaryDirectory() as tmp,
    ):
        env = {**os.environ, **cache}
        command = [sys.executable, "-m", "pytest"]
        if shards == 1:
            subprocess.run([*command, *args], cwd="/root", env=env, check=True)
            return None

        collection = Path(tmp) / "collection"
        report = Path(tmp) / "report.xml"
        env.update(
            LOOM_TEST_SHARD=f"{index}/{shards}", LOOM_TEST_COLLECTION=str(collection)
        )
        print(f"Running pytest shard {index + 1}/{shards}", flush=True)
        process = subprocess.run(
            [*command, f"--junitxml={report}", *args], cwd="/root", env=env
        )
        # A narrow selector may leave some shards empty (pytest exit code 5).
        if process.returncode != 5:
            process.check_returncode()
        suite = ET.parse(report).find("testsuite")
        assert suite is not None
        manifest = collection.read_bytes()
        tests = int(suite.attrib["tests"])
        if tests != len(manifest.splitlines()[index::shards]):
            raise RuntimeError(f"Shard {index + 1} did not run its complete selection")
        return ShardResult(
            hashlib.sha256(manifest).hexdigest(),
            float(suite.attrib["time"]),
            tests,
            int(suite.attrib["skipped"]),
        )


def _summarize(results: list[ShardResult | BaseException]) -> None:
    tests = skipped = 0
    collections = set()
    slowest = 0.0
    failures = []
    for i, result in enumerate(results, 1):
        label = f"Shard {i}/{len(results)}"
        if isinstance(result, BaseException):
            print(f"{label} failed: {result}", file=sys.stderr)
            failures.append(result)
            continue
        collections.add(result.collection)
        tests += result.tests
        skipped += result.skipped
        slowest = max(slowest, result.seconds)
        print(
            f"{label}: {result.tests} collected, {result.skipped} skipped, {result.seconds:.2f}s"
        )
    if failures:
        raise RuntimeError(f"{len(failures)} pytest shard(s) failed") from failures[0]
    if len(collections) != 1:
        raise RuntimeError("Pytest collected different tests across shards")
    if not tests:
        raise RuntimeError("No tests collected across shards")
    print(
        f"Total: {tests - skipped} passed, {skipped} skipped, slowest shard {slowest:.2f}s"
    )


@app.local_entrypoint()
def main(*args: str) -> None:
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--shards", type=int, default=1)
    options, forwarded = parser.parse_known_args(args)
    shards = options.shards
    if shards < 1:
        parser.error("--shards must be positive")
    if shards == 1:
        run_pytest.remote(0, 1, tuple(forwarded))
        return

    results = run_pytest.map(
        range(shards),
        kwargs={"shards": shards, "args": tuple(forwarded)},
        return_exceptions=True,
    )
    _summarize(list(results))
