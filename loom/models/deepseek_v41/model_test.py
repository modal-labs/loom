from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import save_file
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from loom._testing import run_cpu_workers
from loom.adapters import AdapterSlot
from loom.block_scaled_tensor import BlockScaledTensor
from loom.checkpoint import load_adapter, save_adapter
from loom.engine import (
    Microbatch,
    PackedDocuments,
    _deterministic_training,
    prepare_microbatch,
)
from loom.flops import FlopBatch
from loom.layers.adapter_routing import AdapterRouting, use_adapter_routing
from loom.layers.context import SegmentedShard, contiguous_context
from loom.layers.linear import LoRALinear
from loom.layers.lora_config import LoRAConfig
from loom.models import build_model
from loom.multimodal import ImageBatch
from loom.numerics import DType
from loom.parallelism import ContextShard, ContiguousShard, Parallelism
from loom.parameter_policy import configure_parameter_numerics
from loom.train import ActivationCheckpointing, TrainingConfig

from .attention import Attention, Sequence, _grouped_update
from .checkpoint import DeepseekV41Config
from .loader import load_weights
from .model import DeepseekV41, LayerRouting
from .moe import Router


@pytest.mark.parametrize("packed", [False, True])
def test_grouped_adapter_matches_merged_blocks(packed: bool) -> None:
    torch.manual_seed(0)
    layer = LoRALinear(
        torch.nn.Linear(16, 24, bias=False), 8, num_adapters=2, slot_ranks=(8, 5)
    )
    factors = [layer.adapter_for_slot(slot) for slot in range(2)]
    for adapter in factors:
        torch.nn.init.normal_(adapter.lora_B.weight)
    x = torch.randn(5, 3, 16)
    slots = torch.tensor([0, 0, 1, 1, 1] if packed else [0] * 5)
    routing = AdapterRouting.from_tokens(slots, slots, 2) if packed else None
    base = torch.einsum("tgd,grd->tgr", x, layer.weight.view(3, 8, 16))
    with use_adapter_routing(routing):
        out = _grouped_update(layer, x, base)
    for slot, adapter in enumerate(factors):
        a, b = adapter.active_weights()
        merged = (layer.weight + b @ a).view(3, 8, 16)
        rows = slots == slot
        expected = torch.einsum("tgd,grd->tgr", x[rows], merged)
        torch.testing.assert_close(out[rows], expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("release", ["1017", "1214"])
def test_flash_targets_and_logical_work(release: str) -> None:
    adapter = LoRAConfig(rank=17)
    model = build_model(
        f"deepseek-v4.1-flash-{release}", device="meta", lora_adapters=[adapter]
    )
    assert isinstance(model, DeepseekV41)
    assert model.base_model_name_or_path == f"deepseek-ai/DeepSeek-V4.1-Flash-{release}"
    with pytest.raises(ValueError, match="native MXFP4"):
        model.configure_training(TrainingConfig(expert_compute=DType.NVFP4))
    with pytest.raises(ValueError, match="rounding"):
        model.configure_training(TrainingConfig(expert_grad_rounding="invalid"))
    assert len(model.decoder_layers()) == 40
    assert len(model.host_parameter_names) == 4
    trainable = {key for key, p in model.named_parameters() if p.requires_grad}
    assert any("ffn.experts.expert_lora" in name for name in trainable)
    assert any("attn.wo_a.lora_A" in name for name in trainable)
    tinker = LoRAConfig(rank=17, attn_targets=("wq_a", "wkv", "wo_b"))
    narrow = build_model(
        f"deepseek-v4.1-flash-{release}", device="meta", lora_adapters=[tinker]
    )
    adapted = {
        name.split(".")[-3]
        for name, p in narrow.named_parameters()
        if p.requires_grad and ".attn." in name
    }
    assert adapted == {"wq_a", "wkv", "wo_b"}
    assert not any(
        any(w in name for w in ("compressor", "indexer", "engram", ".gate."))
        for name in trainable
    )
    assert all(p.dtype == torch.float32 for p in model.parameters() if p.requires_grad)
    policies = configure_parameter_numerics(model, parallelism=Parallelism())
    expert = policies["layers.0.ffn.experts.gate_up_proj"]
    assert expert.forward == DType.MXFP4 and expert.backward == DType.MXFP8
    assert policies["layers.1.engram.embed.weight"].storage == DType.MXFP8
    packed = model.flop_count(FlopBatch(lengths=(127, 2053), lora=adapter))
    solo = [
        model.flop_count(FlopBatch(lengths=(n,), lora=adapter)) for n in (127, 2053)
    ]
    assert packed == solo[0] + solo[1]
    assert packed.backward_weight > 0


def _layer_config() -> DeepseekV41Config:
    return DeepseekV41Config(
        hidden_size=64,
        moe_intermediate_size=32,
        vocab_size=64,
        image_token_id=63,
        num_hidden_layers=1,
        num_attention_heads=2,
        head_dim=32,
        q_lora_rank=32,
        o_lora_rank=32,
        o_groups=1,
        n_routed_experts=4,
        num_experts_per_tok=2,
        engram_layer_ids=(),
    )


def test_attention_only_slots_and_restore_to_broader_bank(tmp_path: Path) -> None:
    def build(max_config: LoRAConfig) -> DeepseekV41:
        model = DeepseekV41(_layer_config())
        model.base_model_name_or_path = "fixtures/deepseek"
        with patch(
            "loom.models.deepseek_v41.loader.build_deepseek", return_value=model
        ):
            build_model(
                "deepseek-v4.1-flash-1214",
                device="cpu",
                num_adapters=2,
                max_lora_config=max_config,
            )
        return model

    attention = ("wq_a", "wkv", "wq_b", "wo_b")
    max_config = LoRAConfig(
        8, attn_targets=attention, train_mlp=False, train_unembed=False
    )
    model = build(max_config)
    assert set(model.lora_targets) == {f"layers.0.attn.{name}" for name in attention}
    assert model.expert_banks()[0].expert_lora is None
    assert model.lora_adapters == (None, None)
    batch = FlopBatch(lengths=(11,), lora=max_config)
    per_slot = sum(p.numel() for p in model.parameters() if p.requires_grad) // 2
    assert model.flop_count(batch).backward_weight == 2 * batch.tokens * per_slot
    slot = AdapterSlot(model, 1)
    with pytest.raises(ValueError, match="train_mlp"):
        slot.validate(LoRAConfig(3, train_unembed=False))
    with pytest.raises(ValueError, match="wo_a"):
        slot.validate(
            LoRAConfig(3, train_mlp=False, train_unembed=False, attn_targets=("wo_a",))
        )
    slot.initialize(
        LoRAConfig(3, train_mlp=False, train_unembed=False),
        torch.optim.Adam(model.parameters()),
        seed=1,
    )
    assert slot.config == LoRAConfig(
        3, attn_targets=attention, train_mlp=False, train_unembed=False
    )
    save_adapter(model, tmp_path, adapter_slot=1)

    broader = build(LoRAConfig(12))
    load_adapter(broader, tmp_path)
    assert broader.lora_adapters == (slot.config, None)
    bank = broader.expert_banks()[0].expert_lora
    assert bank is not None and bank.rank == 0
    shared = broader.get_submodule("layers.0.ffn.shared_experts.w1")
    assert isinstance(shared, LoRALinear) and shared.rank == 0
    assert broader.get_submodule("layers.0.attn.wo_a").rank == 0

    # A single train_mlp choice controls both kinds of expert in the other slot.
    AdapterSlot(broader, 1).initialize(
        LoRAConfig(3, train_attn=False, train_unembed=False),
        torch.optim.Adam(broader.parameters()),
        seed=2,
    )
    assert bank.adapter_for_slot(1).rank == shared.adapter_for_slot(1).rank == 3


def test_custom_rotary_positions_keep_window_and_engram_document_local() -> None:
    ids = torch.arange(8)[None]
    c = DeepseekV41Config(sliding_window=4)
    docs = PackedDocuments((4, 4), ids + 7)
    packed = Sequence.prepare(ids, docs, None, c)
    single = Sequence.prepare(ids, PackedDocuments((8,), ids + 7), None, c)
    assert packed.window[4].tolist() == [-1, -1, -1, 4]
    assert packed.positions.tolist() == [[0, 1, 2, 3, 0, 1, 2, 3]]
    torch.testing.assert_close(packed.rotary, single.rotary)


def test_cp_packed_image_and_head_only_adapter(tmp_path: Path) -> None:
    run_cpu_workers(_mixed_adapters, (tmp_path / "gloo").as_uri())


def _mixed_adapters(rank: int, rendezvous: str) -> None:
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        model = DeepseekV41(_layer_config())
        model.attach_adapters(
            (
                LoRAConfig(4, train_mlp=False),
                LoRAConfig(4, train_attn=False, train_mlp=False),
            )
        )
        model.checkpointing = ActivationCheckpointing.LAYER
        (layer,) = model.decoder_layers()

        # Exercise the real projection and halo exchange without CUDA-only layers.
        def project(
            x: Tensor, pre: Tensor, seq: Sequence, *_: object
        ) -> tuple[Tensor, Tensor, None]:
            assert isinstance(seq.cp, SegmentedShard)
            assert seq.image_mask is not None
            assert seq.image_mask.tolist() == [[rank == 1, rank == 1, False, False]]
            assert seq.query_ranges == ((2 * rank, 2 * rank + 2),) * 2
            if rank == 1:
                # The image was split across zigzag ranks. Both rows must
                # reach the correct contiguous owner before stream expansion.
                torch.testing.assert_close(
                    x[0, :2], features[:, None].expand_as(x[0, :2])
                )
            window = layer.attn.wkv(x[..., 0, :])
            assert window.requires_grad
            keys = seq.windows(window)
            assert len(keys) == window.size(1) + 2 * (model.config.sliding_window - 1)
            previous = keys.view(2, -1, keys.size(-1))[:, -3:-1].flatten(0, 1).sum(-1)
            return x + previous[None, :, None, None], pre, None

        group = dist.group.WORLD
        assert group is not None
        packed = PackedDocuments.from_lengths((4, 4), "cpu")
        cp = ContextShard(group, torch.tensor([[rank, 3 - rank] * 2]), packed, rank, 8)
        # Each rank keeps two tokens from each document, including the head-only one.
        slots = torch.tensor([[0, 0, 1, 1]])
        columns = torch.tensor([rank, 3 - rank, rank + 4, 7 - rank])
        features = torch.arange(128).float().reshape(2, 64)
        images = ImageBatch(
            features, torch.tensor([2, 3]), packed.position_ids.expand(3, 1, 8)
        ).shard(rank, columns)
        ids = torch.tensor([[0, 0, 63, 63, 1, 1, 1, 1]])[:, columns]
        with patch.object(layer, "forward", project):
            model(
                ids, context_parallel=cp, adapter_slots=slots, images=images
            ).sum().backward()
        assert model.embed.weight.grad is None
    finally:
        dist.destroy_process_group()


def test_checkpoint_ep_slice_and_router(tmp_path: Path) -> None:
    config = _layer_config()
    with torch.device("meta"):
        model = DeepseekV41(config, (2, 4))
        model.decoder_layers()[0].attn.wq_a.bfloat16()
    # The shard deliberately contains only the experts owned by rank one.
    tensors = {
        name.replace("lm_head", "head"): torch.zeros(p.shape, dtype=p.dtype)
        for name, p in model.named_parameters()
        if not isinstance(p, BlockScaledTensor)
    }
    key = "layers.0.attn.wq_a"
    tensors[key + ".weight"] = torch.ones(32, 64).to(torch.float8_e4m3fn)
    tensors[key + ".scale"] = torch.tensor([[0.5, 2.0]]).to(torch.float8_e8m0fnu)
    for e in (2, 3):
        for j in (1, 2, 3):
            name = f"layers.0.ffn.experts.{e}.w{j}"
            n, k = (64, 32) if j == 2 else (32, 64)
            tensors[name + ".weight"] = torch.full(
                (n, k // 2), 10 * e + j, dtype=torch.int8
            )
            tensors[name + ".scale"] = torch.full((n, k // 32), 2.0**j).to(
                torch.float8_e8m0fnu
            )
    file = "model.safetensors"
    save_file(tensors, tmp_path / file)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(tensors, file)})
    )
    load_weights(model, tmp_path, torch.device("cpu"))
    (layer,) = model.decoder_layers()
    assert layer.attn.wq_a.weight[0, ::32].tolist() == [0.5, 2.0]
    bank = layer.ffn.experts
    assert isinstance(bank.gate_up_proj, BlockScaledTensor)
    assert bank.gate_up_proj.blocks[:, :4, 0, 0].tolist() == [
        [21, 23, 21, 23],
        [31, 33, 31, 33],
    ]
    assert bank.gate_up_proj.scales[0, :4, 0].tolist() == [128, 130, 128, 130]
    gate = layer.ffn.gate
    with torch.no_grad():
        gate.bias.copy_(torch.tensor([0.0, 10.0, 0.0, 5.0]))
        gate.bias_vl.copy_(torch.tensor([5.0, 0.0, 10.0, 0.0]))
    weights, ids = gate(torch.ones(2, 64), image_mask=torch.tensor([[False, True]]))
    assert ids.tolist() == [[1, 3], [2, 0]]
    torch.testing.assert_close(weights, torch.full_like(weights, 0.75))


def test_checkpoint_replays_discrete_routes_with_score_gradients() -> None:
    c = DeepseekV41Config(hidden_size=3, n_routed_experts=3, num_experts_per_tok=2)
    gate = Router(c).requires_grad_(False)
    gate.weight.copy_(torch.eye(3))
    gate.bias.copy_(torch.tensor([0.0, 2.0, 1.0]))
    x = torch.ones(1, 3, requires_grad=True)
    expected, ids = gate(x)
    scores, selected = checkpoint(gate, x, LayerRouting(), use_reentrant=False)
    assert torch.equal(ids, selected)
    # Make a fresh selection disagree during backward. A replay must still
    # differentiate through the two experts that received the original rows.
    gate.bias[0] = 4
    assert not torch.equal(ids, gate(x)[1])
    (dx,) = torch.autograd.grad(scores[0, 0], x)
    (ref,) = torch.autograd.grad(expected[0, 0], x)
    assert torch.count_nonzero(dx) == 2
    torch.testing.assert_close(dx, ref)


@pytest.mark.gpu(count=2, dedicated=True, sm=(100, 103))
def test_packed_shared_latent_gradients(tmp_path: Path) -> None:
    mp.spawn(_worker, args=((tmp_path / "nccl").as_uri(),), nprocs=2)


def _worker(rank: int, rendezvous: str) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=2)
    try:
        _check_latents(rank)
    finally:
        dist.destroy_process_group()


def _check_latents(rank: int) -> None:
    # The first document has an odd tail and the CP cut bisects a pair in the second.
    torch.manual_seed(9)
    c = DeepseekV41Config(hidden_size=128, q_lora_rank=64, o_lora_rank=32)
    with torch.device("cuda"):
        source = Attention(c, 2).bfloat16().requires_grad_(False)
        consumer = Attention(c, 3).bfloat16().requires_grad_(False)
        for layer in (source, consumer):
            layer.attn_sink = torch.nn.Parameter(
                torch.zeros(c.num_attention_heads, dtype=torch.float32),
                requires_grad=False,
            )
        x = torch.randn(1, 174, c.hidden_size, dtype=torch.bfloat16, requires_grad=True)

    def run(x: Tensor, cp: ContextShard | None = None) -> Tensor:
        seq = Sequence.prepare(x.new_zeros(x.shape[:2], dtype=torch.long), None, cp, c)
        if cp is None:
            out, memory = source(x, seq, None)
        else:
            out, memory = checkpoint(
                source, x, seq, None, LayerRouting(), use_reentrant=False
            )
        assert memory is not None
        result, reused = consumer(out, seq, memory)
        assert reused is memory
        return result

    packed = PackedDocuments.from_lengths((67, 107), x.device)
    widths = (88, 86)
    start = sum(widths[:rank])
    part = slice(start, start + widths[rank])
    group = dist.group.WORLD
    assert group is not None
    cp = ContiguousShard(
        group, packed.position_ids[:, part], packed, start, 174, widths
    )
    local = x[:, part].detach().requires_grad_()
    together = run(local, cp)
    separate = torch.cat((run(x[:, :67]), run(x[:, 67:])), dim=1)
    grad = torch.randn_like(separate)
    (dx,) = torch.autograd.grad(together, local, grad[:, part])
    (ref,) = torch.autograd.grad(separate, x, grad)
    for a, b in ((together, separate[:, part]), (dx, ref[:, part])):
        assert (a.float() - b.float()).norm() < 0.02 * b.float().norm()

    # The second document selects from more than 512 compressed keys.
    # Repacking shifts key offsets and may change cuDNN's dKV reductions.
    docs = PackedDocuments.from_lengths((260, 1036), x.device)
    batch = Microbatch(docs.position_ids, packed=docs)
    zigzag = prepare_microbatch(batch, group)["context_parallel"]
    with _deterministic_training():
        layout = contiguous_context(zigzag)
        assert isinstance(layout.shard, SegmentedShard)
        rows = torch.randn(
            1, 648, c.hidden_size, device=x.device, dtype=x.dtype, requires_grad=True
        )
        target = rows[:, 130:].detach().requires_grad_()
        actual = run(rows, layout.shard)
        solo = ContiguousShard(
            group, layout.shard.position_ids[:, 130:], None, rank * 518, 1036
        )
        expected = run(target, solo)
        delta = torch.randn_like(actual)
        (packed_grad,) = torch.autograd.grad(actual, rows, delta)
        (solo_grad,) = torch.autograd.grad(expected, target, delta[:, 130:])
        torch.testing.assert_close(actual[:, 130:], expected, rtol=0, atol=0)
        error = (packed_grad[:, 130:].float() - solo_grad.float()).norm()
        assert error < 0.02 * solo_grad.float().norm()

        replay = run(rows, layout.shard)
        (replayed_grad,) = torch.autograd.grad(replay, rows, delta)
        torch.testing.assert_close(replayed_grad, packed_grad, rtol=0, atol=0)
