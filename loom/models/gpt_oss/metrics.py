"""GPT-OSS expert arithmetic and resident weight storage."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from torch.distributed.tensor import DTensor

from loom.hardware import training_gpu_family
from loom.numerics import DType

from .packed import PackedExperts

if TYPE_CHECKING:
    from .model import GptOss


def expert_precision(model: GptOss, pretrained: bool) -> dict[str, Any]:
    banks = model.expert_banks()
    projection_tensors = [
        w for bank in banks for w in (bank.gate_up_proj, bank.down_proj)
    ]
    logical_elements = sum(w.numel() for w in projection_tensors)
    packed = [bank for bank in banks if isinstance(bank, PackedExperts)]
    if packed:
        if len(packed) != len(banks):
            raise ValueError("GPT-OSS expert precision requires uniform expert storage")
        metadata = packed[0].precision_metadata
        metadata["weight_decode"] = (
            "native_blockscaled_mma"
            if packed[0].forward_dtype != "bf16"
            else "temporary_bf16_projection"
        )
        resident_bytes = sum(bank.resident_projection_bytes for bank in packed)
    else:
        resident_bytes = sum(
            w.to_local().nbytes if isinstance(w, DTensor) else w.nbytes
            for w in projection_tensors
        )
        dtype = DType.from_torch(projection_tensors[0].dtype)
        plan = banks[0].moe_plan
        metadata = {
            "resident_format": str(projection_tensors[0].dtype).removeprefix("torch."),
            "resident_dtype": dtype,
            "forward_arithmetic": dtype,
            "input_gradient_arithmetic": dtype,
            "projection_backend": plan.backend if plan is not None else "torch",
        }
        if model.mxfp8_training:
            metadata.update(
                resident_dtype=DType.BF16,
                forward_arithmetic=DType.MXFP8,
                input_gradient_arithmetic=DType.MXFP8,
                weight_gradient_arithmetic=DType.MXFP8,
                projection_backend="cute_blockscaled_grouped_mm",
            )
    ep = model.expert_parallel
    if (
        ep is not None
        and training_gpu_family(banks[0].down_proj_bias.device) == "hopper"
    ):
        metadata["projection_backend"] = (
            "hopper_peer_transient_bf16" if packed else "hopper_peer_bf16"
        )
    degree = ep.group.size() if ep is not None else 1
    sharded = set(model.expert_sharded_parameters()) if ep is not None else set()
    logical_elements *= degree
    metadata.update(
        experts_per_rank=banks[0].down_proj_bias.shape[0],
        router_weight_dtype=str(model.decoder_layers()[0].mlp.router.weight.dtype),
        # The pinned GPT-OSS router passes its projection dtype to top-k softmax.
        router_score_dtype=str(model.decoder_layers()[0].mlp.router.weight.dtype),
        checkpoint_format="mxfp4_e2m1_e8m0" if pretrained else None,
        logical_projection_elements=logical_elements,
        resident_projection_bytes=resident_bytes,
        expert_projection_weight_gradients=banks[0].gate_up_proj.requires_grad,
        expert_adapter_parameters=sum(
            p.numel() * (degree if p in sharded else 1)
            for bank in banks
            if hasattr(bank, "expert_lora")
            for p in bank.expert_lora.parameters()
        ),
    )
    return metadata
