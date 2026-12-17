"""GPT-OSS sink attention and biased expert gradients across mixed LoRA packs."""

from __future__ import annotations

from functools import partial
from pathlib import Path

import pytest
import torch

from loom import DType, LoRAConfig, Microbatch, Parallelism, Trainer, TrainingConfig

from .._batch_invariance import check_distributed_packing, check_packing
from .model import GptOss, gpt_oss_config
from .packed import PackedExperts


def _model(device: torch.device, *, packed: bool = False) -> GptOss:
    torch.manual_seed(305)
    config = gpt_oss_config("gpt-oss-20b")
    config.vocab_size, config.pad_token_id, config.eos_token_id = 1024, 0, 91
    config.num_hidden_layers = 2
    config.layer_types = ["sliding_attention", "full_attention"]
    config.hidden_size, config.intermediate_size = 512, 256
    config.num_attention_heads, config.num_key_value_heads = 16, 2
    config.num_local_experts = 8
    model = GptOss(config, device=device, dtype=torch.bfloat16)
    if packed:
        for layer in model.decoder_layers():
            weights = PackedExperts(config, device=device)
            for proj in (weights.gate_up_proj, weights.down_proj):
                proj.blocks.random_(0, 256)
                proj.scales.random_(118, 122)
            layer.mlp.experts = weights
    for bank in model.expert_banks():
        torch.nn.init.normal_(bank.gate_up_proj_bias, std=0.02)
        torch.nn.init.normal_(bank.down_proj_bias, std=0.02)
    model.attach_adapters(
        (LoRAConfig(7), LoRAConfig(16), LoRAConfig(8, train_mlp=False))
    )
    for name, param in model.named_parameters():
        if "lora_B" in name or name.endswith("_B"):
            torch.nn.init.normal_(param, std=0.02)
    return model


@pytest.mark.gpu(sm_min=90)
def test_packed_adapter_gradients() -> None:
    check_packing(Parallelism(), _model)


@pytest.mark.gpu(sm=(100, 103))
def test_mxfp4_adapter_gradients() -> None:
    check_packing(
        Parallelism(), partial(_model, packed=True), expert_compute=DType.MXFP4
    )


@pytest.mark.gpu(count=2, dedicated=True, sm_min=90)
@pytest.mark.parametrize("cp", [2, 1])
def test_packed_adapter_gradients_ep(tmp_path: Path, cp: int) -> None:
    layout = Parallelism(num_gpus=2, cp=cp, ep=2, fsdp=2)
    check_distributed_packing(tmp_path, layout, _model)


@pytest.mark.gpu(sm=(100, 103))
@pytest.mark.parametrize("rounding", ["stochastic", "nearest"])
def test_expert_rounding_replays_by_request_and_repetition(rounding: str) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    model = _model(device, packed=True)
    config = TrainingConfig(
        expert_compute=DType.MXFP4, expert_grad_rounding=rounding, microbatch_tokens=256
    )
    ids = torch.arange(113, device=device)[None]
    with Trainer(model, config) as trainer:
        assert trainer.moe_cuda_graph_max_tokens == 0
        assert (
            model.precision_metrics(config, pretrained=False)["expert_grad_rounding"]
            == rounding
        )

        def gradients(batch: Microbatch) -> torch.Tensor:
            trainer.zero_grad()
            trainer.forward_backward(batch)
            return torch.cat(
                [p.grad.flatten() for p in trainer._params[0] if p.grad is not None]
            )

        target = gradients(Microbatch(ids, document_ids=("req-123/0",)))
        other = gradients(Microbatch(ids, document_ids=("req-123/1",)))
        assert torch.equal(target, other) == (rounding == "nearest")
        assert torch.equal(
            target, gradients(Microbatch(ids, document_ids=("req-123/0",)))
        )
        if rounding == "stochastic":
            fallback = Microbatch(ids)
            sample = gradients(fallback)
            assert torch.equal(sample, gradients(fallback))
            assert not torch.equal(sample, gradients(Microbatch(ids)))
            assert model.rounding_rng is not None
            assert model.rounding_rng.state_dict()["block_offset"] == 0
