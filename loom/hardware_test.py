import pytest
import torch

from loom.hardware import require_training_gpu, resolve_peak


def test_training_hardware_is_stricter_than_peak_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = torch.device("cuda", 1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for sm, family in [(90, "hopper"), (100, "blackwell"), (103, "blackwell")]:
        monkeypatch.setattr(
            torch.cuda, "get_device_capability", lambda gpu: divmod(sm, 10)
        )
        assert require_training_gpu(device) == family
    for sm in (80, 89, 120):
        monkeypatch.setattr(
            torch.cuda, "get_device_capability", lambda gpu: divmod(sm, 10)
        )
        with pytest.raises(ValueError, match=f"SM{sm}"):
            require_training_gpu(device)
    with pytest.raises(ValueError, match="CUDA"):
        require_training_gpu(torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA"):
        require_training_gpu(device)


@pytest.mark.parametrize(
    ("device", "dense_tflops"),
    [
        ("NVIDIA A100-SXM4-40GB", 312),
        ("NVIDIA A100-SXM4-80GB", 312),
        ("NVIDIA A100-PCIE-40GB", 312),
        ("NVIDIA A100 80GB PCIe", 312),
        ("NVIDIA H100 80GB HBM3", 989.5),
        ("NVIDIA H200", 989.5),
        ("NVIDIA H200 NVL", 835.5),
        ("NVIDIA B200", 2250),
        ("NVIDIA B300 SXM6 AC", 2250),
        ("NVIDIA GB200", 2500),
        ("NVIDIA GB300", 2500),
        ("NVIDIA GB300-252", 2500),
        ("NVIDIA L4", 121),
        ("NVIDIA L40S", 362.05),
    ],
)
def test_published_dense_peak_per_gpu(device: str, dense_tflops: float) -> None:
    result = resolve_peak(device, "torch.bfloat16")
    assert result["tflops_per_gpu"] == dense_tflops
    assert result["peak_dtype"] == "bfloat16" and result["peak_density"] == "dense"
    assert result["source"] == "NVIDIA" and result["source_url"].startswith("https://")
    assert result["derivation"]


@pytest.mark.parametrize(
    ("device", "dtype"),
    [
        ("A100-80GB", "bf16"),
        ("NVIDIA A100-SXM4-80GB MIG 1g.10gb", "bf16"),
        ("B200", "bf16"),
        ("NVIDIA GB300 NVL72", "bf16"),
        ("NVIDIA L40", "bf16"),
        ("NVIDIA H200 MIG 1g.18gb", "bf16"),
        ("NVIDIA H100", "bf16"),
        ("Unrecognized accelerator", "float32"),
    ],
)
def test_ambiguous_device_requires_an_explicit_peak(device: str, dtype: str) -> None:
    missing = resolve_peak(device, dtype)
    assert missing["tflops_per_gpu"] is None and missing["derivation"]
    override = resolve_peak(device, dtype, 100)
    assert override["source"] == "user" and override["tflops_per_gpu"] == 100


@pytest.mark.parametrize("dtype", ["torch.float32", "torch.bfloat16", "mxfp4"])
def test_b300_mfu_reference_is_dense_bf16_independent_of_precision(dtype: str) -> None:
    peak = resolve_peak("NVIDIA B300 SXM6 AC", dtype)
    assert peak["tflops_per_gpu"] == 2250
    assert peak["peak_dtype"] == "bfloat16"
    assert peak["dtype"] == dtype.removeprefix("torch.")
    assert resolve_peak("cpu", dtype)["tflops_per_gpu"] is None


@pytest.mark.parametrize("invalid", [0, -1, float("nan"), float("inf")])
def test_invalid_override_rejected(invalid: float) -> None:
    with pytest.raises(ValueError, match="finite and positive"):
        resolve_peak("NVIDIA H200", "bfloat16", invalid)
