from __future__ import annotations

import json

from loom.hardware import host_fingerprint


def test_host_fingerprint_is_reportable() -> None:
    host = host_fingerprint()
    assert host["cpu"] and host["machine"]
    assert host["usable_cpus"] >= 1
    # Any host copies faster than 100 MB/s. The rate itself varies by machine.
    assert host["memory_copy_gb_per_sec"] > 0.1
    json.dumps(host, allow_nan=False)
