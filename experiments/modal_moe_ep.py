"""Launch the routed-layer experiment on Modal GB200s (four nodes of four GPUs by default)."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import modal

ROOT = Path(__file__).resolve().parents[1]
app = modal.App("loom-moe-ep")
if modal.is_local():
    os.environ.setdefault("MODAL_FUNCTION_RUNTIME", "runc")
image = (
    modal.Image.from_registry(
        "nvidia/cuda:13.2.0-base-ubuntu24.04", add_python="3.11", platform="linux/arm64"
    )
    .pip_install(
        "torch==2.12.1+cu132", extra_index_url="https://download.pytorch.org/whl/cu132"
    )
    .apt_install("build-essential", "libibverbs1")
    .pip_install("nvidia-cutlass-dsl[cu13]==4.9.0", "quack-kernels[cu13]==0.6.5")
    .add_local_dir(
        ROOT / "loom", remote_path="/root/loom", ignore=["**/__pycache__/**"]
    )
    .add_local_file(ROOT / "experiments/moe_ep.py", remote_path="/root/moe_ep.py")
)


NODES = int(os.environ.get("LOOM_EP_NODES", "4"))
GPUS = int(os.environ.get("LOOM_EP_GPUS_PER_NODE", "4"))
if not 1 <= NODES or not 1 <= GPUS <= 4:
    raise ValueError("expected a positive node count and one to four GB200s per node")


def launch(options, trace, rank, ips, peers, nodes, gpus):
    with TemporaryDirectory() as directory:
        result = Path(directory) / "result.json"
        profile = Path(directory) / "rank-0.json.gz"
        if trace:
            options = [*options, "--trace-output", str(profile)]
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                f"--nnodes={nodes}",
                f"--nproc-per-node={gpus}",
                f"--node-rank={rank}",
                f"--master-addr={ips[0]}",
                "--master-port=29561",
                "/root/moe_ep.py",
                *options,
                "--output",
                str(result),
            ],
            check=True,
            env={**os.environ, "PYTHONPATH": "/root", "OMP_NUM_THREADS": "1"},
        )
        if rank == 0:
            report = json.loads(result.read_text())
            report["fabric_host_peers"] = peers
            return json.dumps(report, indent=2), profile.read_bytes() if trace else None
        return "", None


def placement(fn):
    return modal.clustered(size=NODES, rdma=True)(fn) if NODES > 1 else fn


@app.function(
    image=image,
    gpu=f"GB200:{GPUS}",
    cpu=12,
    timeout=900,
    experimental_options={"fabric_size": NODES}
    if NODES > 1 and os.environ.get("LOOM_EP_ONE_FABRIC", "1") == "1"
    else {},
)
@placement
def run(options: list[str], trace: bool, nodes: int, gpus: int):
    if nodes == 1:
        return launch(options, trace, 0, ["127.0.0.1"], [0], nodes, gpus)
    from modal.experimental import get_fabric_peers

    cluster = modal.Cluster.from_context()
    return launch(
        options,
        trace,
        cluster.container_rank(),
        cluster.container_ips(),
        get_fabric_peers(),
        nodes,
        gpus,
    )


@app.local_entrypoint()
def main(*args: str):
    import argparse

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace-output", type=Path)
    options, bench_args = parser.parse_known_args(args)
    result, trace = run.remote(
        bench_args, options.trace_output is not None, NODES, GPUS
    )
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(result)
    if trace is not None:
        options.trace_output.parent.mkdir(parents=True, exist_ok=True)
        options.trace_output.write_bytes(trace)
    print(json.dumps(json.loads(result), indent=2))
