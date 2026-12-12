"""Run Loom on a single Modal node. Set LOOM_GPU=H200:2 for two GPU workers."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

app = modal.App("loom-bench")
gpu = os.environ.get("LOOM_GPU", "H200")
platform = "linux/arm64" if gpu.split(":")[0] == "GB200" else None
if modal.is_local() and gpu.split(":")[0] in ("B300", "GB200"):
    # Grace hosts use runc. B300 peers exchange CUDA allocation FDs locally.
    os.environ.setdefault("MODAL_FUNCTION_RUNTIME", "runc")
base_image = (
    modal.Image.from_registry(
        "nvidia/cuda:13.2.0-base-ubuntu24.04", add_python="3.14", platform=platform
    )
    .pip_install(
        "torch==2.12.1+cu132", extra_index_url="https://download.pytorch.org/whl/cu132"
    )
    .apt_install("build-essential")  # Triton compiles host launchers for FlexAttention.
    .env({"TORCHINDUCTOR_COMPILE_THREADS": "2"})
    .pip_install_from_pyproject(str(Path(__file__).with_name("pyproject.toml")))
)
image = base_image.add_local_python_source(
    "loom",
    ignore=[
        "**",
        "!**/*.py",
        "**/*_test.py",
        "**/_testing.py",
        "**/.*",
        "**/__pycache__",
    ],
)
if source_package := os.environ.get("LOOM_MODEL_PACKAGE"):
    image = image.add_local_python_source(source_package)


@app.function(image=image, gpu=gpu, cpu=8, timeout=3600)
def train_on_gpu(args: list[str], files: modal.Volume) -> dict[str, list[str]]:
    subprocess.run([sys.executable, "-m", "loom.train", *args], cwd="/root", check=True)
    artifacts = {}
    for name in ("output", "traces"):
        directory = Path("/loom-run") / name
        if directory.is_dir():
            artifacts[name] = [
                str(path.relative_to(directory))
                for path in directory.rglob("*")
                if path.is_file()
            ]
    if artifacts:
        files.commit()
    return artifacts


@app.function(image=image, gpu=gpu, cpu=8, timeout=3600)
def benchmark(
    *args: str,
    collect_traces: bool = False,
    token_file: tuple[str, bytes, bytes | None] | None = None,
    numerics_file: bytes | None = None,
) -> str | tuple[str, dict[str, bytes]]:
    with TemporaryDirectory() as directory:
        report = Path(directory) / "report.json"
        traces = Path(directory) / "traces"
        if numerics_file is not None:
            precision_path = Path(directory) / "numerics.json"
            precision_path.write_bytes(numerics_file)
            args = (*args, "--numerics", str(precision_path))
        if token_file is not None:
            suffix, tokens, manifest = token_file
            if suffix not in {".npy", ".npz"}:
                raise ValueError("expected a .npy or .npz token file")
            path = Path(directory) / f"tokens{suffix}"
            path.write_bytes(tokens)
            if manifest is not None:
                path.with_suffix(".json").write_bytes(manifest)
            args = (*args, "--token-file", str(path))
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc-per-node=gpu",
                "--module",
                "loom.bench",
                "--device",
                "cuda",
                *args,
                *(["--trace-dir", str(traces)] if collect_traces else []),
                "--output",
                str(report),
            ],
            cwd="/root",
            check=True,
        )
        if collect_traces:
            return report.read_text(), {
                p.name: p.read_bytes() for p in traces.glob("*.json.gz")
            }
        return report.read_text()


@app.local_entrypoint()
def main(*args: str) -> str:
    # Input and output paths on the command line belong to the caller.
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--trace-dir", type=Path)
    parser.add_argument("--token-file", type=Path)
    parser.add_argument("--numerics", type=Path)
    options, bench_args = parser.parse_known_args(args)
    token_file = None
    if options.token_file is not None:
        manifest = options.token_file.with_suffix(".json")
        token_file = (
            options.token_file.suffix,
            options.token_file.read_bytes(),
            manifest.read_bytes() if manifest.is_file() else None,
        )
    numerics_file = (
        options.numerics.read_bytes() if options.numerics is not None else None
    )
    if options.trace_dir:
        report, traces = benchmark.remote(
            *bench_args,
            collect_traces=True,
            token_file=token_file,
            numerics_file=numerics_file,
        )
        options.trace_dir.mkdir(parents=True, exist_ok=True)
        for name, data in traces.items():
            (options.trace_dir / name).write_bytes(data)
    else:
        report = benchmark.remote(
            *bench_args, token_file=token_file, numerics_file=numerics_file
        )
    if options.output:
        options.output.parent.mkdir(parents=True, exist_ok=True)
        options.output.write_text(report)
    return report
