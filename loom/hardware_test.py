from __future__ import annotations

import json

from loom.hardware import _cpu_model, host_fingerprint


def test_host_fingerprint_is_reportable() -> None:
    host = host_fingerprint()
    assert host["cpu"] and host["machine"]
    assert host["usable_cpus"] >= 1
    # Any host copies faster than 100 MB/s. The rate itself varies by machine.
    assert host["memory_copy_gb_per_sec"] > 0.1
    json.dumps(host, allow_nan=False)


def test_cpu_model_falls_back_to_family_and_model_under_gvisor() -> None:
    bare_metal = "processor\t: 0\nmodel name\t: AMD EPYC 9575F 64-Core Processor\n"
    assert _cpu_model(bare_metal) == "AMD EPYC 9575F 64-Core Processor"
    sandbox = (
        "processor\t: 0\nvendor_id\t: AuthenticAMD\ncpu family\t: 25\n"
        "model\t\t: 1\nmodel name\t: unknown\n\n"
        "processor\t: 1\nvendor_id\t: AuthenticAMD\ncpu family\t: 25\n"
        "model\t\t: 2\nmodel name\t: unknown\n"
    )
    assert _cpu_model(sandbox) == "AuthenticAMD family 25 model 1"
    # Arm lists implementer and part numbers under other keys.
    assert _cpu_model("processor\t: 0\nCPU part\t: 0xd4f\n") is None
