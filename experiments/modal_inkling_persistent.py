"""Compare routed MoE training implementations on a single GB200 allocation.

For an EP16 comparison at 1,048,576 source tokens, run from the checkout::

    modal run experiments/modal_inkling_persistent.py --gpus 16 --tokens 65536 \
        --storage nvfp4 --precision bf16 --lora-rank 64 --compare-loom \
        --loom-schedules serial pipeline --warmup 2 --steps 9 \
        --output benchmarks/inkling-ep16-paired.json

For MXFP8 tensor core math on both paths, set storage and precision to mxfp8.
"""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import modal
import modal.experimental

ROOT = Path(__file__).resolve().parents[1]
app = modal.App("loom-inkling-persistent")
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
    .pip_install("nvidia-cudnn-frontend==1.35.0")
    .add_local_dir(ROOT / "loom", "/root/loom", ignore=["**/__pycache__/**"])
    .add_local_file(ROOT / "experiments/moe_bench.py", "/root/moe_bench.py")
    .add_local_file(
        ROOT / "experiments/inkling_persistent.py", "/root/inkling_persistent.py"
    )
)


def launch(args, trace, nnodes, nproc, rank=0, addr="127.0.0.1"):
    with TemporaryDirectory() as tmp:
        out = Path(tmp) / "report.json"
        prof = Path(tmp) / "rank0.json.gz"
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            f"--nnodes={nnodes}",
            f"--nproc-per-node={nproc}",
            f"--node-rank={rank}",
            f"--master-addr={addr}",
            "--master-port=29784",
            "/root/inkling_persistent.py",
            *args,
            "--output",
            str(out),
        ]
        if trace:
            cmd.extend(["--trace", str(prof)])
        subprocess.run(
            cmd,
            check=True,
            env={
                **os.environ,
                "PYTHONPATH": "/root",
                "OMP_NUM_THREADS": "1",
                "NCCL_DEBUG": os.getenv("NCCL_DEBUG", "WARN"),
            },
        )
        return (
            (out.read_text(), prof.read_bytes() if trace and prof.exists() else None)
            if rank == 0
            else ("", None)
        )


@app.function(
    image=image,
    gpu="GB200:4",
    cpu=12,
    timeout=900,
    experimental_options={"fabric_size": 4},
)
@modal.clustered(size=4, rdma=True)
def ep16(args, trace):
    cluster = modal.Cluster.from_context()
    peers = modal.experimental.get_fabric_peers()
    print(f"NVLink fabric host peers {peers}", flush=True)
    os.environ["LOOM_FABRIC_PEERS"] = ",".join(map(str, peers))
    return launch(
        args, trace, 4, 4, cluster.container_rank(), cluster.container_ips()[0]
    )


@app.function(image=image, gpu="GB200:4", cpu=12, timeout=900)
def ep4(args, trace):
    return launch(args, trace, 1, 4)


@app.function(image=image, gpu="GB200", cpu=8, timeout=900)
def ep1(args, trace):
    return launch(args, trace, 1, 1)


@app.local_entrypoint()
def main(*args: str):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--gpus", type=int, choices=(1, 4, 16), default=16)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace-output", type=Path)
    opts, passed = parser.parse_known_args(args)
    report, trace = {1: ep1, 4: ep4, 16: ep16}[opts.gpus].remote(
        passed, opts.trace_output is not None
    )
    opts.output.parent.mkdir(parents=True, exist_ok=True)
    opts.output.write_text(report)
    if trace is not None:
        opts.trace_output.parent.mkdir(parents=True, exist_ok=True)
        opts.trace_output.write_bytes(trace)
    print(report)
