"""Training GPU support and published dense BF16 Tensor Core reference peaks."""

from __future__ import annotations

import math
import os
import platform
from pathlib import Path
from time import perf_counter
from typing import Literal, TypedDict

import torch

TrainingGPU = Literal["hopper", "blackwell"]
_TRAINING_GPUS: dict[int, TrainingGPU] = {
    90: "hopper",
    100: "blackwell",
    103: "blackwell",
}


def _sm(device: torch.device | int) -> int:
    if isinstance(device, torch.device) and device.type != "cuda":
        return 0
    if not torch.cuda.is_available():
        return 0
    major, minor = torch.cuda.get_device_capability(device)
    return 10 * major + minor


def training_gpu_family(device: torch.device | int) -> TrainingGPU | None:
    """Identify a supported device without requiring one for optional kernels."""
    return _TRAINING_GPUS.get(_sm(device))


def _single_fabric(hosts: int, local: int) -> bool:
    # The launcher verifies membership with the scheduler. VMM handle exchange
    # and symmetric-memory rendezvous still validate actual cross-host mappings.
    if os.environ.get("LOOM_FABRIC_PEERS") != ",".join(map(str, range(hosts))):
        return False
    from cuda.bindings import driver as drv

    # The driver query fails with NOT_INITIALIZED before any CUDA call.
    torch.cuda.init()
    attr = drv.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED
    return all(
        drv.cuDeviceGetAttribute(attr, i) == (drv.CUresult.CUDA_SUCCESS, 1)
        for i in range(local)
    )


def require_peer_access(ep: int) -> None:
    """Check local P2P and require one confirmed NVLink fabric for remote EP."""
    if ep <= 1:
        return
    visible = torch.cuda.device_count()
    world = int(os.environ.get("WORLD_SIZE", ep))
    local = int(os.environ.get("LOCAL_WORLD_SIZE", world))
    if world < ep or world % ep or not 1 <= local <= visible or world % local:
        raise ValueError(
            f"EP{ep} requires all local GPUs to be visible to each rank "
            f"(world size {world}, local size {local}, visible GPUs {visible})"
        )
    # The capability query initializes CUDA before the fabric driver calls.
    # device_count() alone can use NVML without initializing the driver.
    family = require_training_gpu(torch.device("cuda", 0))
    if local % ep and (ep % local or not _single_fabric(world // local, local)):
        raise ValueError(
            f"EP{ep} spans hosts and requires one verified NVLink fabric. "
            f"Choose an EP size that divides the {local} GPUs per host."
        )
    for i in range(1, local):
        if training_gpu_family(i) != family:
            raise ValueError("Peer EP requires GPUs of the same supported family")
        for j in range(i // ep * ep, i):
            if not (
                torch.cuda.can_device_access_peer(i, j)
                and torch.cuda.can_device_access_peer(j, i)
            ):
                raise ValueError(
                    f"EP{ep} requires mutual P2P access between GPUs {i} and {j}"
                )


def require_training_gpu(device: torch.device) -> TrainingGPU:
    """Reject unsupported workers before initializing NCCL or loading weights."""
    sm = _sm(device)
    family = _TRAINING_GPUS.get(sm)
    if family is None:
        found = f"SM{sm}" if sm else "no CUDA GPU"
        raise ValueError(
            "Loom targets Blackwell (SM100, SM103) and supports Hopper (SM90). "
            f"Found {found} on {device}."
        )
    return family


_A100 = (
    312,
    "https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf",
    "The A100 datasheet lists 312 dense BF16 TFLOP/s for both memory capacities and form factors.",
)

# Match reported product names, never a requested accelerator or a family substring.
# Each number is for one physical GPU. The HGX and NVL72 tables quote system totals.
# Driver product names: https://download.nvidia.com/XFree86/Linux-x86_64/615.78.08/README/supportedchips.html
_BF16_PEAKS = {
    "NVIDIA A100-SXM4-40GB": _A100,
    "NVIDIA A100-SXM4-80GB": _A100,
    "NVIDIA A100-PCIE-40GB": _A100,
    "NVIDIA A100 80GB PCIe": _A100,
    "NVIDIA H100 80GB HBM3": (
        1979 / 2,
        "https://www.nvidia.com/en-us/data-center/h100/",
        "H100 SXM: 1,979 sparse TFLOP/s per GPU divided by 2.",
    ),
    "NVIDIA H200": (
        1979 / 2,
        "https://www.nvidia.com/en-us/data-center/h200/",
        "H200 SXM: 1,979 sparse TFLOP/s per GPU divided by 2.",
    ),
    "NVIDIA H200 NVL": (
        1671 / 2,
        "https://www.nvidia.com/en-us/data-center/h200/",
        "H200 NVL: 1,671 sparse TFLOP/s per GPU divided by 2.",
    ),
    "NVIDIA B200": (
        36000 / 2 / 8,
        "https://www.nvidia.com/en-us/data-center/hgx/",
        "HGX B200 publishes 36 sparse PFLOP/s across eight GPUs. Dense throughput is half.",
    ),
    "NVIDIA B300 SXM6 AC": (
        36000 / 2 / 8,
        "https://www.nvidia.com/en-us/data-center/hgx/",
        "HGX B300: 36 sparse PFLOP/s divided by 2 and by 8 GPUs.",
    ),
    "NVIDIA GB200": (
        360000 / 2 / 72,
        "https://www.nvidia.com/en-us/data-center/gb200-nvl72/",
        "GB200 NVL72: 360 sparse PFLOP/s divided by 2 and by 72 GPUs.",
    ),
    "NVIDIA GB300": (
        360000 / 2 / 72,
        "https://www.nvidia.com/en-us/data-center/gb300-nvl72/",
        "GB300 NVL72 publishes 360 sparse PFLOP/s across 72 GPUs. Dense throughput is half.",
    ),
    "NVIDIA GB300-252": (
        5000 / 2,
        "https://www.nvidia.com/en-us/products/workstations/dgx-station/",
        "The 252 GB GB300 Desktop Superchip lists 5 sparse BF16 PFLOP/s for one GPU. Dense throughput is half.",
    ),
}


def resolve_peak(
    device_name: str, dtype: str, peak_tflops: float | None = None
) -> dict:
    """Resolve the dense BF16 MFU denominator independently of model math or storage."""
    dtype = str(dtype).removeprefix("torch.")
    result = {
        "device": device_name,
        "dtype": dtype,
        "peak_dtype": "bfloat16",
        "peak_density": "dense",
        "tflops_per_gpu": None,
        "source": None,
        "source_url": None,
        "derivation": None,
    }
    if peak_tflops is not None:
        if not math.isfinite(peak_tflops) or peak_tflops <= 0:
            raise ValueError("--peak-tflops must be finite and positive")
        result.update(
            tflops_per_gpu=peak_tflops,
            source="user",
            derivation="Explicit dense BF16 --peak-tflops per GPU.",
        )
    elif device_name == "cpu":
        result["derivation"] = "GPU Tensor Core MFU is unavailable on CPU."
    elif device_name not in _BF16_PEAKS:
        result["derivation"] = (
            "No published dense BF16 peak configured for this exact device name."
        )
    else:
        peak, url, derivation = _BF16_PEAKS[device_name]
        result.update(
            tflops_per_gpu=peak, source="NVIDIA", source_url=url, derivation=derivation
        )
    return result


class HostFingerprint(TypedDict):
    cpu: str
    machine: str
    usable_cpus: int
    memory_copy_gb_per_sec: float


def _cpu_model(cpuinfo: str) -> str | None:
    """gVisor hides the model name. Fall back to vendor, family and model."""
    fields = {}
    for line in cpuinfo.splitlines():
        key, separator, value = line.partition(":")
        if not separator:
            break
        fields.setdefault(key.strip(), value.strip())
    name = fields.get("model name")
    if name and name != "unknown":
        return name
    if {"vendor_id", "cpu family", "model"} <= fields.keys():
        return f"{fields['vendor_id']} family {fields['cpu family']} model {fields['model']}"
    return None


def host_fingerprint() -> HostFingerprint:
    """CPU model, usable cores and single-thread memory copy rate."""
    cpuinfo = Path("/proc/cpuinfo")
    model = _cpu_model(cpuinfo.read_text()) if cpuinfo.is_file() else None
    # Untouched pages share one zero page, so fill the source first.
    size = 256 << 20
    source = bytearray(b"\x01") * size
    target = memoryview(bytearray(size))
    seconds = math.inf
    for _ in range(3):
        start = perf_counter()
        target[:] = source
        seconds = min(seconds, perf_counter() - start)
    return {
        "cpu": model or platform.processor() or platform.machine(),
        "machine": platform.machine(),
        "usable_cpus": os.process_cpu_count() or 1,
        "memory_copy_gb_per_sec": size / seconds / 1e9,
    }
