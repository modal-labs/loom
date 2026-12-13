"""Run Loom on Modal. LOOM_GPU=GB200:16 uses four hosts on one NVLink fabric."""

import argparse
import os
import subprocess
import sys
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory

import modal
import modal.experimental

app = modal.App("loom-bench")
gpu = os.environ.get("LOOM_GPU", "H200")
product, _, count = gpu.partition(":")
platform = "linux/arm64" if product == "GB200" else None
hosts = 1
worker_gpu = gpu
if product == "GB200" and int(count or 1) > 4:
    hosts, extra = divmod(int(count), 4)
    if extra:
        raise ValueError("A GB200 cluster requires four GPUs per host")
    worker_gpu = "GB200:4"
if modal.is_local() and product in ("H100", "H200", "B200", "B300", "GB200"):
    # Grace hosts use runc. NVLink peers exchange CUDA allocation FDs locally.
    os.environ.setdefault("MODAL_FUNCTION_RUNTIME", "runc")
base_image = (
    modal.Image.from_registry(
        "nvidia/cuda:13.2.0-base-ubuntu24.04", add_python="3.14", platform=platform
    )
    .pip_install(
        "torch==2.15.0+cu132", extra_index_url="https://download.pytorch.org/whl/cu132"
    )
    .apt_install("build-essential")  # Triton compiles host launchers for FlexAttention.
    .env({"TORCHINDUCTOR_COMPILE_THREADS": "2"})
    .pip_install_from_pyproject(str(Path(__file__).with_name("pyproject.toml")))
)
examples_image = base_image
if modal.is_local():
    project = tomllib.loads(Path(__file__).with_name("pyproject.toml").read_text())
    examples_image = base_image.pip_install(*project["dependency-groups"]["examples"])

source_ignore = [
    "**",
    "!**/*.py",
    "**/*_test.py",
    "**/_testing.py",
    "**/.*",
    "**/__pycache__",
]
image = base_image.env({"LOOM_GPU": gpu}) if hosts > 1 else base_image
image = image.add_local_python_source("loom", ignore=source_ignore)
train_image = examples_image.add_local_python_source(
    "loom", "examples", ignore=source_ignore
)
if source_package := os.environ.get("LOOM_MODEL_PACKAGE"):
    image = image.add_local_python_source(source_package)


@app.function(image=train_image, gpu=worker_gpu, cpu=8, timeout=3600)
def train_on_gpu(args: list[str], files: modal.Volume) -> dict[str, list[str]]:
    subprocess.run(
        [sys.executable, "-m", "examples.train", *args], cwd="/root", check=True
    )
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


def _single_node[T](function: T) -> T:
    return function


def _gather_traces(master: str, rank: int, directory: Path) -> None:
    """Modal returns only the first host's result. Gather after torchrun exits."""
    from torch.distributed import TCPStore

    store = TCPStore(master, 29785, hosts, rank == 0)
    if rank:
        for path in directory.glob("*.json.gz"):
            with path.open("rb") as file:
                # Each TCPStore message is limited to 8 MiB.
                while chunk := file.read(4 << 20):
                    store.queue_push(path.name, chunk)
                store.queue_push(path.name, b"")
    else:
        for i in range(4, 4 * hosts):
            path = directory / f"rank-{i:04d}.json.gz"
            with path.open("wb") as file:
                while chunk := store.queue_pop(path.name):
                    file.write(chunk)


@app.function(
    image=image,
    gpu=worker_gpu,
    cpu=8,
    timeout=3600,
    experimental_options={"fabric_size": hosts} if hosts > 1 else None,
)
@(modal.clustered(size=hosts, rdma=True) if hosts > 1 else _single_node)
def benchmark(
    *args: str,
    collect_traces: bool = False,
    token_file: tuple[str, bytes, bytes | None] | None = None,
) -> str | tuple[str, dict[str, bytes]]:
    rank = 0
    rendezvous = ["--standalone"]
    env = os.environ.copy()
    if hosts > 1:
        cluster = modal.Cluster.from_context()
        rank = cluster.container_rank()
        master = cluster.container_ips()[0]
        peers = modal.experimental.get_fabric_peers()
        if peers != list(range(hosts)):
            raise RuntimeError("GB200 hosts do not share the requested NVLink fabric")
        env["LOOM_FABRIC_PEERS"] = ",".join(map(str, peers))
        rendezvous = [
            f"--nnodes={hosts}",
            f"--node-rank={rank}",
            f"--master-addr={master}",
            "--master-port=29784",
        ]
    with TemporaryDirectory() as directory:
        report = Path(directory) / "report.json"
        traces = Path(directory) / "traces"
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
                *rendezvous,
                "--nproc-per-node=gpu",
                "--module",
                "loom.bench",
                *args,
                *(["--trace-dir", str(traces)] if collect_traces else []),
                "--output",
                str(report),
            ],
            cwd="/root",
            env=env,
            check=True,
        )
        if collect_traces and hosts > 1:
            _gather_traces(master, rank, traces)
        if rank:
            return ""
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
    options, bench_args = parser.parse_known_args(args)
    token_file = None
    if options.token_file is not None:
        manifest = options.token_file.with_suffix(".json")
        token_file = (
            options.token_file.suffix,
            options.token_file.read_bytes(),
            manifest.read_bytes() if manifest.is_file() else None,
        )
    remote = benchmark
    if volume := os.environ.get("LOOM_HF_VOLUME"):
        # Large frozen embedding tables share one pinned allocation per host.
        full_node = worker_gpu in ("GB200:4", "B300:8")
        remote = benchmark.with_options(
            volumes={"/models": modal.Volume.from_name(volume).read_only()},
            env={"HF_HUB_CACHE": "/models", "HF_HUB_OFFLINE": "1"},
            memory=320 * 1024 if full_node else None,
            cpu=24 if full_node else None,
        )
    result = remote.remote(
        *bench_args, collect_traces=options.trace_dir is not None, token_file=token_file
    )
    if isinstance(result, tuple):
        report, traces = result
        options.trace_dir.mkdir(parents=True, exist_ok=True)
        for name, data in traces.items():
            (options.trace_dir / name).write_bytes(data)
    else:
        report = result
    if options.output:
        options.output.parent.mkdir(parents=True, exist_ok=True)
        options.output.write_text(report)
    return report
