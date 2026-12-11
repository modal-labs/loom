"""Published dense BF16 Tensor Core reference peaks for complete GPUs."""

import math


# Match reported product names, never a requested accelerator or a family substring.
# Each number is for one physical GPU. The HGX and NVL72 tables quote system totals.
_BF16_PEAKS = {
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
    "NVIDIA L4": (
        242 / 2,
        "https://resources.nvidia.com/en-us-gpu-resources/l4-tensor-datasheet",
        "L4: 242 sparse TFLOP/s per GPU divided by 2.",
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
