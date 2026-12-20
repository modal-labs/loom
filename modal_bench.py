"""Run Loom on Modal, including multi-host B300 and GB200 benchmarks."""

import argparse
import hashlib
import os
import platform as host_platform
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import modal
import modal.experimental


def _worker_layout(product: str, total: int) -> tuple[int, int]:
    """Clustered functions require full hosts. Single workers can use fewer GPUs."""
    width = {"GB200": 4, "B300": 8}.get(product, total)
    if total <= width:
        return 1, total
    hosts, extra = divmod(total, width)
    if extra:
        raise ValueError(f"A {product} cluster requires {width} GPUs per host")
    return hosts, width


app = modal.App("loom-bench")
gpu = os.environ.get("LOOM_GPU", "H200")
product, _, count = gpu.partition(":")
platform = "linux/arm64" if product == "GB200" else None
hosts, per_host = _worker_layout(product, int(count or 1))
worker_gpu = f"{product}:{per_host}" if hosts > 1 else gpu
shared_fabric = product == "GB200" and hosts > 1
if modal.is_local() and product == "GB200":
    # Grace hosts use runc.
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
if product == "B300" and hosts > 1:
    # The EFA NCCL plugin loads the unversioned CUDA runtime by name.
    # The CUDA base image ships only the versioned library.
    image = image.apt_install("libibverbs1", "ibverbs-providers").run_commands(
        "cd /usr/local/cuda/lib64 && test -f libcudart.so.13 && ln -s libcudart.so.13 libcudart.so"
    )
image = image.add_local_python_source("loom", ignore=source_ignore)
train_image = examples_image.add_local_python_source(
    "loom", "examples", ignore=source_ignore
)
if source_package := os.environ.get("LOOM_MODEL_PACKAGE"):
    image = image.add_local_python_source(source_package)

# Function.with_options replaces volumes, so callers pass these again.
kernels = modal.Volume.from_name("loom-test-kernels", version=2, create_if_missing=True)
kernel_volumes: dict[str | PurePosixPath, modal.Volume | modal.CloudBucketMount] = {
    "/cache": kernels
}


def _compiled_cache_dir(root: Path, cpuinfo: str) -> Path:
    # FA4 and other JITs persist native host code alongside GPU kernels. Two
    # x86_64 hosts with the same GPU can differ in AVX-512 support.
    for line in cpuinfo.splitlines():
        name, _, value = line.partition(":")
        if name.strip() in {"flags", "Features"} and value.strip():
            features = " ".join(sorted(value.split()))
            return root / ("cpu-" + hashlib.sha256(features.encode()).hexdigest()[:16])
    # Unknown CPU features are safe to reuse only within this container.
    return Path("/tmp/loom-compiled")


def _kernel_cache_env(directory: Path) -> dict[str, str]:
    driver_cache = directory / "cuda"
    driver_cache.mkdir(parents=True, exist_ok=True)
    # QuACK's own source hash doesn't cover Loom's custom epilogue classes.
    # Images differ in test files, so hash only what they all ship.
    root = Path(__file__).parent
    digest = hashlib.sha256()
    for path in sorted((root / "loom/kernels").rglob("*.py")):
        if not path.name.endswith(("_test.py", "_testing.py")):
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
    }


def _copy_tuning(source: Path, destination: Path) -> None:
    # Triton keys these timings by backend, kernel, input signature and configs.
    # Reusing them compiles just the winning FLA kernels on a fresh worker.
    for result in source.glob("*/*.autotune.json"):
        target = destination / result.relative_to(source)
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            # Other shards may already be reading from the shared volume.
            with TemporaryDirectory(dir=target.parent) as temp:
                os.replace(shutil.copyfile(result, Path(temp) / target.name), target)


@contextmanager
def kernel_cache(*, shard: int | None = None) -> Generator[dict[str, str]]:
    """Reuse compiled kernels in a child process and publish its new ones."""
    capability = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"], text=True
    ).splitlines()[0]
    machine = host_platform.machine()
    root = Path("/cache") / f"{machine}-sm{capability.replace('.', '')}"
    cpuinfo = Path("/proc/cpuinfo")
    directory = _compiled_cache_dir(
        root, cpuinfo.read_text() if cpuinfo.is_file() else ""
    )
    env = _kernel_cache_env(directory)
    local = Path(env["TRITON_CACHE_DIR"])
    # Triton's tuning decisions contain no host instructions.
    shared = root / "triton-tuning"
    _copy_tuning(shared, local)
    # TileLang treats a partially published kernel directory as a hard error.
    # Share a complete snapshot across workers and compile on local disk.
    tilelang = Path(env["TILELANG_CACHE_DIR"])
    # Concurrent test shards can compile different kernels. Seed each from
    # the unsharded cache and publish to separate files to retain both sets.
    base = directory / "tilelang.tar"
    snapshot = base if shard is None else directory / f"tilelang-{shard}.tar"
    source = snapshot if snapshot.exists() else base
    if source.exists():
        shutil.unpack_archive(source, tilelang, filter="data")
    try:
        yield env
        if tilelang.is_dir():
            with TemporaryDirectory(dir=directory) as temp:
                archive = shutil.make_archive(f"{temp}/cache", "tar", tilelang)
                os.replace(archive, snapshot)
    finally:
        _copy_tuning(local, shared)
        kernels.commit()


@app.function(
    image=train_image, gpu=worker_gpu, cpu=8, timeout=3600, volumes=kernel_volumes
)
def train_on_gpu(args: list[str], files: modal.Volume) -> dict[str, list[str]]:
    with kernel_cache() as cache:
        subprocess.run(
            [sys.executable, "-m", "examples.train", *args],
            cwd="/root",
            env={**os.environ, **cache},
            check=True,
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
        for i in range(per_host, per_host * hosts):
            path = directory / f"rank-{i:04d}.json.gz"
            with path.open("wb") as file:
                while chunk := store.queue_pop(path.name):
                    file.write(chunk)


@app.function(
    image=image,
    gpu=worker_gpu,
    cpu=8,
    timeout=3600,
    volumes=kernel_volumes,
    experimental_options={"fabric_size": hosts} if shared_fabric else None,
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
        if shared_fabric:
            peers = modal.experimental.get_fabric_peers()
            if peers != list(range(hosts)):
                raise RuntimeError(
                    "GB200 hosts do not share the requested NVLink fabric"
                )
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
        with kernel_cache() as cache:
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
                env={**env, **cache},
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
            volumes={
                **kernel_volumes,
                "/models": modal.Volume.from_name(volume).read_only(),
            },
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
