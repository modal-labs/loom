"""Launch the Loom training CLI on a Modal GPU node."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

from modal_bench import app, gpu, train_on_gpu


@app.local_entrypoint(name="train")
def main(*args: str) -> None:
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--num-gpus", type=int)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--numerics", type=Path)
    parser.add_argument("--output-dir", type=Path)
    traces = parser.add_mutually_exclusive_group()
    traces.add_argument("--trace-dir", type=Path, default=Path("traces"))
    traces.add_argument(
        "--no-trace", dest="trace_dir", action="store_const", const=None
    )
    options, forwarded = parser.parse_known_args(args)
    product, _, configured_count = gpu.partition(":")
    count = int(configured_count or 1) if options.num_gpus is None else options.num_gpus
    if count < 1 or (configured_count and count != int(configured_count)):
        parser.error(f"--num-gpus must be positive and agree with LOOM_GPU={gpu}")
    if (
        options.output_dir
        and options.output_dir.exists()
        and (not options.output_dir.is_dir() or any(options.output_dir.iterdir()))
    ):
        parser.error("--output-dir must be a new or empty directory for the download")

    with modal.Volume.ephemeral() as files:
        if options.data is not None or options.numerics is not None:
            with files.batch_upload() as upload:
                for flag, path, filename in (
                    ("--data", options.data, "sharegpt.json"),
                    ("--numerics", options.numerics, "numerics.json"),
                ):
                    if path is not None:
                        upload.put_file(path, f"/{filename}")
                        forwarded.extend([flag, f"/loom-run/{filename}"])
        if options.output_dir:
            forwarded.extend(["--output-dir", "/loom-run/output"])
        if options.trace_dir:
            forwarded.extend(["--trace-dir", "/loom-run/traces"])
        else:
            forwarded.append("--no-trace")
        remote = train_on_gpu.with_options(
            gpu=f"{product}:{count}", volumes={"/loom-run": files}
        )
        artifacts = remote.remote([*forwarded, "--num-gpus", str(count)], files)
        if options.output_dir:
            names = artifacts.get("output", [])
            if not names:
                raise RuntimeError("Training finished without writing its output files")
            options.output_dir.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=options.output_dir.parent) as directory:
                staging = Path(directory) / "output"
                staging.mkdir()
                for name in names:
                    target = staging / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open("wb") as sink:
                        files.read_file_into_fileobj(f"/output/{name}", sink)
                staging.replace(options.output_dir)
        if options.trace_dir:
            names = artifacts.get("traces", [])
            if len(names) != count:
                raise RuntimeError(
                    f"Expected {count} rank traces, received {len(names)}"
                )
            options.trace_dir.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=options.trace_dir) as directory:
                for name in sorted(names):
                    target = Path(directory) / name
                    with target.open("wb") as sink:
                        files.read_file_into_fileobj(f"/traces/{name}", sink)
                    path = target.replace(options.trace_dir / name)
                    print(f"Saved Perfetto trace to {path}")
