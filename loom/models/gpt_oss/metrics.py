"""GPT-OSS expert arithmetic and resident weight storage."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from torch.distributed.tensor import DTensor

from loom.block_scaled_tensor import BlockScaledTensor
from loom.hardware import training_gpu_family
from loom.numerics import DType

if TYPE_CHECKING:
    from ..moe import ExpertBank
    from .model import GptOss


def resident_projection_bytes(bank: ExpertBank) -> int:
    """Count checkpoint storage and any distinct prepared forward operands once."""
    tensors = []
    for weight in (bank.gate_up_proj, bank.down_proj):
        local = weight.to_local() if isinstance(weight, DTensor) else weight
        assert isinstance(local, BlockScaledTensor)
        tensors.extend(local.parts)
    for operand in bank.native.first or ():
        tensors.extend((operand.forward_operand.qdata, operand.forward_operand.scale))
    return sum(storage.nbytes() for storage in {t.untyped_storage() for t in tensors})


def _packed_metadata(bank: ExpertBank) -> dict[str, Any]:
    plan = bank.moe_plan
    if bank.forward_dtype != DType.BF16:
        backend = "cute_blockscaled_grouped_mm"
    elif plan is not None and plan.backend == "cute":
        backend = "cute_transient_bf16_grouped_mm"
    elif plan is not None:
        backend = "hopper_transient_bf16"
    else:
        backend = "torch_transient_bf16"
    return {
        "resident_format": "mxfp4_e2m1_e8m0",
        "resident_dtype": bank.weight_format.value,
        "forward_arithmetic": bank.forward_dtype.value,
        "forward_activation_dtype": bank.activation_format.value,
        "input_gradient_arithmetic": bank.backward_dtype.value,
        "projection_backend": backend,
        "weight_decode": (
            "native_blockscaled_mma"
            if bank.forward_dtype != DType.BF16
            else "temporary_bf16_projection"
        ),
    }


def expert_precision(model: GptOss, pretrained: bool) -> dict[str, Any]:
    banks = model.expert_banks()
    projection_tensors = [
        w for bank in banks for w in (bank.gate_up_proj, bank.down_proj)
    ]
    logical_elements = sum(w.numel() for w in projection_tensors)
    packed = [bank for bank in banks if bank.weight_format == DType.MXFP4]
    if packed:
        if len(packed) != len(banks):
            raise ValueError("GPT-OSS expert precision requires uniform expert storage")
        metadata = _packed_metadata(packed[0])
        resident_bytes = sum(resident_projection_bytes(bank) for bank in packed)
    else:
        # A trainable packed leaf exposes a logical BF16 dtype to autograd.
        weights = [
            w.to_local() if isinstance(w, DTensor) else w for w in projection_tensors
        ]
        resident_bytes = sum(
            w.storage_bytes if isinstance(w, BlockScaledTensor) else w.nbytes
            for w in weights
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
            formats = tuple(
                dict.fromkeys(
                    w.format if isinstance(w, BlockScaledTensor) else dtype
                    for w in weights
                )
            )
            if len(formats) > 1:
                metadata.update(resident_format="mixed", resident_dtype=formats)
            elif formats == (DType.MXFP8,):
                metadata.update(
                    resident_format="mxfp8_e4m3_e8m0", resident_dtype=DType.MXFP8
                )
            metadata.update(
                forward_arithmetic=DType.MXFP8,
                input_gradient_arithmetic=DType.MXFP8,
                weight_gradient_arithmetic=DType.MXFP8,
                projection_backend="cute_blockscaled_grouped_mm",
            )
    ep = model.expert_parallel
    if ep is not None and training_gpu_family(banks[0].down_proj.device) == "hopper":
        metadata["projection_backend"] = (
            "hopper_peer_transient_bf16" if packed else "hopper_peer_bf16"
        )
    degree = ep.group.size() if ep is not None else 1
    sharded = set(model.expert_sharded_parameters()) if ep is not None else set()
    logical_elements *= degree
    metadata.update(
        experts_per_rank=banks[0].num_experts,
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
            if bank.expert_lora is not None
            for p in bank.expert_lora.parameters()
        ),
    )
    return metadata
