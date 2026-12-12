"""Run matched BF16 full-training comparisons on two or sixteen GB200s.

    modal run experiments/modal_dist_moe_compare.py --gpus 16 --tokens 65536 --experts 384 \
        --routing random --providers dist_moe,peergraph --graph-providers peergraph,dist_moe \
        --activation softcapped_swiglu --output benchmarks/gb200/dist-moe.json
"""

import argparse
import gzip
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import modal
import modal.experimental

if modal.is_local():
    os.environ.setdefault("MODAL_FUNCTION_RUNTIME", "runc")
here = Path(__file__).resolve().parent
revision = "aebc6d1170c1e41203c6a4339504acb2f0cbbf97"
image = (
    modal.Image.from_registry(
        "nvidia/cuda:13.0.3-devel-ubuntu24.04",
        add_python="3.12",
        platform="linux/arm64",
    )
    .pip_install(
        "torch==2.14.0+cu130", extra_index_url="https://download.pytorch.org/whl/cu130"
    )
    .pip_install(
        "nvidia-cutlass-dsl[cu13]==4.8.0",
        "quack-kernels[cu13]==0.6.5",
        "cuda-python==13.4.1",
        "numpy",
        f"dist-moe @ https://codeload.github.com/meta-pytorch/dist_moe/tar.gz/{revision}",
    )
    .env(
        {
            "CUDA_HOME": "/usr/local/cuda",
            "TORCHINDUCTOR_COMPILE_THREADS": "1",
            "OMP_NUM_THREADS": "1",
        }
    )
    .add_local_dir(
        str(here.parent / "loom"), "/root/loom", ignore=["**/__pycache__/**"]
    )
    .add_local_file(str(here / "moe_owner_exchange.py"), "/root/moe_owner_exchange.py")
    .add_local_file(str(here / "dist_moe_lora.py"), "/root/dist_moe_lora.py")
    .add_local_file(str(here / "dist_moe_compare.py"), "/root/dist_moe_compare.py")
)
app = modal.App("loom-dist-moe-comparison")


def launch(args, nodes, gpus, trace, rank=0, addr="127.0.0.1"):
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "metrics.json"
        profile = Path(td) / "rank-0.json.gz"
        if trace:
            args = [*args, "--trace-output", str(profile)]
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                f"--nnodes={nodes}",
                f"--nproc-per-node={gpus}",
                f"--node-rank={rank}",
                f"--master-addr={addr}",
                "--master-port=29783",
                "/root/dist_moe_compare.py",
                *args,
                "--output",
                str(out),
            ],
            check=True,
        )
        return (
            (out.read_text(), profile.read_bytes() if trace else None)
            if rank == 0
            else ("", None)
        )


@app.function(image=image, gpu="GB200:2", cpu=16, timeout=1800)
def benchmark(args: list[str], trace: bool):
    return launch(args, 1, 2, trace)


@app.function(
    image=image,
    gpu="GB200:4",
    cpu=20,
    timeout=1800,
    experimental_options={"fabric_size": 4},
)
@modal.clustered(size=4, rdma=True)
def ep16(args: list[str], trace: bool):
    cluster = modal.Cluster.from_context()
    peers = modal.experimental.get_fabric_peers()
    print(f"NVLink fabric host peers {peers}", flush=True)
    os.environ["LOOM_FABRIC_PEERS"] = ",".join(map(str, peers))
    return launch(
        args, 4, 4, trace, cluster.container_rank(), cluster.container_ips()[0]
    )


@app.local_entrypoint()
def main(*args: str):
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--gpus", type=int, choices=(2, 16), default=2)
    p.add_argument("--trace-output", type=Path)
    opts, forwarded = p.parse_known_args(args)
    result, profile = (benchmark if opts.gpus == 2 else ep16).remote(
        forwarded, opts.trace_output is not None
    )
    opts.output.parent.mkdir(parents=True, exist_ok=True)
    opts.output.write_text(result)
    print(opts.output)
    if profile is not None:
        opts.trace_output.parent.mkdir(parents=True, exist_ok=True)
        opts.trace_output.write_bytes(
            profile if opts.trace_output.suffix == ".gz" else gzip.decompress(profile)
        )
        print(opts.trace_output)
