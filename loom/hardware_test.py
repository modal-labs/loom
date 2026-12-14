from __future__ import annotations

from loom.hardware import _cpu_model


def test_cpu_model_falls_back_under_gvisor() -> None:
    assert _cpu_model("model name\t: AMD EPYC 9575F\n") == "AMD EPYC 9575F"
    sandbox = (
        "vendor_id\t: AuthenticAMD\ncpu family\t: 25\n"
        "model\t\t: 1\nmodel name\t: unknown\n"
    )
    assert _cpu_model(sandbox) == "AuthenticAMD family 25 model 1"
