"""Replay a rank-local Inkling 2 expert layer on one Modal GB200.

For example, time 65,536 local routed rows in native, base-fusion and
adapter-fusion configurations with a packed NVFP4 base and rank-64 LoRA:

    modal run experiments/modal_moe.py --rows 65536 --skew --storage nvfp4 \
        --lora-rank 64 --tiles 256x256x2x1 --schedules base adapter adapter-stream \
        --output benchmarks/gb200-inkling/local.json

Compare native NVFP4 Four Over Six forward / MXFP8 input gradients with
BF16 compute on the same packed frozen weights. Select mxfp8 for A8W8:

    modal run experiments/modal_moe.py --rows 32768 --skew --storage nvfp4 \
        --native-blockscaled --lora-rank 64 --warmup 3 --steps 5 \
        --output benchmarks/gb200-inkling/native-nvfp4.json
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

if modal.is_local():
    os.environ.setdefault("MODAL_FUNCTION_RUNTIME", "runc")
here = Path(__file__).resolve().parent
app = modal.App("loom-gb200-expert-research")
image = (
    modal.Image.from_registry(
        "nvidia/cuda:13.2.0-base-ubuntu24.04", add_python="3.11", platform="linux/arm64"
    )
    .pip_install(
        "torch==2.12.1+cu132", extra_index_url="https://download.pytorch.org/whl/cu132"
    )
    .apt_install("build-essential")
    .pip_install("quack-kernels[cu13]==0.6.5", "nvidia-cutlass-dsl[cu13]==4.9.0")
    .env({"TORCHINDUCTOR_COMPILE_THREADS": "2"})
    .add_local_dir(
        str(here.parent / "loom"), "/root/loom", ignore=["**/__pycache__/**"]
    )
    .add_local_file(str(here / "moe_bench.py"), "/root/moe_bench.py")
)


@app.function(image=image, gpu="GB200", cpu=8, timeout=2400)
def benchmark(args: list[str]):
    with TemporaryDirectory() as directory:
        output = Path(directory) / "metrics.json"
        subprocess.run(
            [sys.executable, "/root/moe_bench.py", *args, "--output", str(output)],
            check=True,
        )
        return output.read_text()


@app.local_entrypoint()
def main(*args: str):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--output", required=True, type=Path)
    options, forwarded = parser.parse_known_args(args)
    report = benchmark.remote(forwarded)
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(report)
    print(options.output)
