"""Run the driver next to the imported Miles source tree."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

from . import patch_miles


def launch(script: str) -> None:
    try:
        import miles
    except ModuleNotFoundError as exc:
        if exc.name != "miles":
            raise
        raise SystemExit(
            "Run in the Miles environment with its checkout on PYTHONPATH."
        ) from exc
    driver = Path(miles.__file__).resolve().parent.parent / script
    if not driver.is_file():
        raise SystemExit(
            f"Missing {driver}. Use a Miles source checkout with the driver scripts."
        )
    patch_miles()
    # A module invocation selects Loom by default. A Python caller opts in with
    # --train-backend loom and can continue using the other backends.
    args = sys.argv[1:]
    if not any(
        arg == "--train-backend" or arg.startswith("--train-backend=") for arg in args
    ):
        args = ["--train-backend", "loom", *args]
    previous = sys.argv
    try:
        sys.argv = [str(driver), *args]
        runpy.run_path(str(driver), run_name="__main__")
    finally:
        sys.argv = previous
