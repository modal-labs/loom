from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from loom.engine import PackedDocuments
from loom.models import build_model
from loom.parallelism import ContextShard


def _compare_packed_models(rank: int, rendezvous: str) -> None:
    from loom.models.gpt_oss import configure_gpt_oss_training

    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=rendezvous)
    try:
        lengths = (3, 7, 3)  # The middle document spans both ranks.
        packed = PackedDocuments.from_lengths(lengths, "cpu")
        sl = slice(0, 7) if rank == 0 else slice(7, 13)
        shard = ContextShard(
            dist.group.WORLD, packed.position_ids[:, sl], packed, sl.start, 13, (7, 6)
        )
        for name in ("tiny-dense", "tiny-moe", "gpt-oss-tiny", "deepseek-v3-tiny"):
            torch.manual_seed(731)
            ref = build_model(
                name,
                lora_adapters=[
                    {"rank": 3},
                    {"rank": 2, "train_attn": False, "train_unembed": False},
                    {"rank": 4, "train_attn": False, "train_mlp": False},
                ],
            )
            with torch.no_grad():
                for p in ref.parameters():
                    if p.requires_grad:
                        p.normal_(std=0.06)
                if name == "gpt-oss-tiny":
                    for layer in ref.model.layers:
                        layer.self_attn.sinks.copy_(torch.linspace(-1, 1, steps=4))
                        # Both CP ranks need tokens from the other rank for this document.
                        if layer.attention_type == "sliding_attention":
                            layer.self_attn.sliding_window = 3
                    ref.model.config.sliding_window = 3
            model = deepcopy(ref)
            model.configure_context_parallel("torch")
            if name == "gpt-oss-tiny":
                configure_gpt_oss_training(
                    model, attention="eager", checkpoint_layers=True
                )
            tokens = torch.randint(0, ref.vocab_size, (1, 13))
            slots = torch.tensor([[0] * 3 + [1] * 7 + [2] * 3])
            expected = torch.cat(
                [
                    ref(doc, adapter_slots=ids)
                    for doc, ids in zip(
                        tokens.split(lengths, 1), slots.split(lengths, 1), strict=True
                    )
                ],
                dim=1,
            )
            actual = model(
                tokens[:, sl], adapter_slots=slots[:, sl], context_parallel=shard
            )
            torch.testing.assert_close(actual, expected[:, sl], atol=1e-5, rtol=1e-5)
            grad = torch.randn_like(expected)
            actual.backward(grad[:, sl])
            expected.backward(grad)
            for path, parameter in model.named_parameters():
                if not parameter.requires_grad:
                    assert parameter.grad is None
                    continue
                found = (
                    torch.zeros_like(parameter)
                    if parameter.grad is None
                    else parameter.grad.clone()
                )
                dist.all_reduce(found)
                wanted = ref.get_parameter(path).grad
                if wanted is None:
                    assert torch.count_nonzero(found) == 0, (name, path)
                else:
                    torch.testing.assert_close(
                        found,
                        wanted,
                        atol=3e-5,
                        rtol=3e-5,
                        msg=lambda why: f"{name}/{path}: {why}",
                    )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_packed_cp_models_match_independent_documents_and_adapter_gradients(
    tmp_path: Path,
) -> None:
    mp.spawn(_compare_packed_models, args=((tmp_path / "init").as_uri(),), nprocs=2)


@pytest.mark.parametrize("name", ["tiny-moe", "gpt-oss-tiny", "deepseek-v3-tiny"])
def test_cp_defaults_to_all_tinker_targets_without_changing_unsharded_scope(
    name: str,
) -> None:
    from loom.layers import LoRALinear
    from loom.parallelism import Parallelism

    cp = build_model(
        name, parallelism=Parallelism(num_gpus=2, cp=2), lora_rank=2, num_adapters=2
    )
    assert cp.lora_scope == "tinker"
    assert cp.cp_attention_backend == "auto"
    assert isinstance(cp.lm_head, LoRALinear)
    assert isinstance(
        cp.layers[0].attn.o_proj
        if name == "tiny-moe"
        else cp.model.layers[0].self_attn.o_proj,
        LoRALinear,
    )
    if name == "tiny-moe":
        assert isinstance(cp.layers[0].mlp.experts[0][0], LoRALinear)
    elif name == "gpt-oss-tiny":
        assert cp.model.layers[0].mlp.experts.expert_lora.num_adapters == 2
    else:
        assert isinstance(cp.model.layers[1].mlp.experts[0].up_proj, LoRALinear)
    assert not isinstance(build_model(name, lora_rank=2).lm_head, LoRALinear)
