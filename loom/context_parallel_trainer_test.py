from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.multiprocessing as mp
from torch.utils.checkpoint import checkpoint

from loom._sft import train_step
from loom._testing import as_replicas, build_test_gpt_oss, run_cpu_workers
from loom.engine import (
    Microbatch,
    PackedDocuments,
    context_token_counts,
    prepare_microbatch,
)
from loom.flops import FlopBatch
from loom.kernels.attention._testing import reference_attention
from loom.kernels.attention.cp.exchange import HaloExchange
from loom.layers.adapter_routing import (
    AdapterRouting,
    checkpoint_adapter_context,
    current_adapter_routing,
    use_adapter_routing,
)
from loom.layers.context import CausalHistory, SegmentedShard, contiguous_context
from loom.layers.lora_config import LoRAConfig
from loom.models.gpt_oss import GptOss
from loom.parallelism import Parallelism
from loom.token_file import RaggedRows, file_microbatches
from loom.train import Trainer, TrainingConfig, step_utilization
from loom.training_state import TrainingState

_ADAPTERS = (
    LoRAConfig(rank=3),
    LoRAConfig(rank=2, train_attn=False, train_mlp=False),
)


def _logical_batches(dp_rank: int, step: int) -> list[Microbatch]:
    # Multiple documents and adapters, including padding within the first document.
    lengths = (3, 5) if dp_rank == 0 else (3, 6)
    ids = (torch.arange(sum(lengths)).unsqueeze(0) + 11 * dp_rank + 31 * step + 1) % 512
    mask = torch.ones_like(ids, dtype=torch.bool)
    if dp_rank == 0:
        mask[:, 4:] = False
    if step == 1:
        mask[:, 1] = False
    packed = Microbatch(
        ids, mask, PackedDocuments.from_lengths(lengths, "cpu"), torch.tensor([0, 1])
    )
    # Only slot 1 runs on the last accumulation microbatch. Preserve the slot 0
    # gradients accumulated on one or more other ranks.
    return [packed, Microbatch(torch.flip(ids, (1,)), adapter_slots=torch.tensor([1]))]


def _check_step_utilization(model: GptOss, dp_rank: int, mesh: Parallelism) -> None:
    lengths, widths = ((5, 7), (9, 2)), ((8, 12), (12, 4))
    real = lengths[dp_rank]
    # Real IDs also contain the pad ID; only one position is a supervised target.
    ids = np.arange(sum(real), dtype=np.int64) % 5
    rows = RaggedRows(ids, np.cumsum((0, *real)), np.arange(ids.size) == 2)
    batches = file_microbatches(
        rows, [real], 0, 512, "cpu", packed_widths=[widths[dp_rank]]
    )
    elapsed_ms, peak = 25.0 + dist.get_rank(), 8.0
    slowest_ms = 28.0
    reported = step_utilization(model, batches, mesh, elapsed_ms, peak)
    assert reported["total_ms"] == slowest_ms
    assert reported["dense_bf16_peak_tflops"] == peak
    assert reported["physical_tokens"] == 36
    assert reported["unpadded_tokens"] == 23
    for scope, sizes in (("padded", widths), ("unpadded", lengths)):
        flops = model.flop_count(
            FlopBatch(
                lengths=tuple(n for replica in sizes for n in replica),
                lora=_ADAPTERS[0],
            )
        ).total
        assert reported[f"model_flops_{scope}"] == flops
        assert reported[f"mfu_{scope}_percent"] == pytest.approx(
            100 * flops / (slowest_ms / 1000 * peak * 1e12)
        )


def test_step_utilization_sums_per_document_adapter_flops() -> None:
    widths, real = (8, 12), (5, 9)
    pack = Microbatch(
        torch.arange(sum(widths))[None],
        packed=PackedDocuments.from_lengths(widths, "cpu", real_lengths=real),
        adapter_slots=torch.tensor([0, 1]),
    )
    model = build_test_gpt_oss(lora_adapters=_ADAPTERS)
    singles = [build_test_gpt_oss(lora_adapters=[config]) for config in _ADAPTERS]
    reported = step_utilization(model, [pack], Parallelism(), 25.0, 8.0)
    for scope, lengths in (("padded", widths), ("unpadded", real)):
        expected = sum(
            single.flop_count(FlopBatch(lengths=(length,), lora=config)).total
            for single, config, length in zip(singles, _ADAPTERS, lengths, strict=True)
        )
        assert reported[f"model_flops_{scope}"] == expected


@reference_attention()
def _compare_updates(rank: int, directory: Path) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=(directory / "rendezvous").as_uri(), world_size=4, rank=rank
    )
    try:
        mesh = Parallelism(num_gpus=4, cp=2)
        cp_group = mesh.create_context_group()
        assert cp_group is not None
        dp_rank, cp_rank = divmod(rank, mesh.cp)
        assert dist.get_rank(cp_group) == cp_rank
        _check_padded_rows(cp_group, cp_rank)
        _check_recurrent_exchange(cp_group, torch.device("cpu"))
        assert dist.group.WORLD is not None
        _check_recurrent_exchange(dist.group.WORLD, torch.device("cpu"))

        def new_model() -> GptOss:
            return build_test_gpt_oss(
                lora_adapters=[*_ADAPTERS, LoRAConfig(rank=4)],
            )

        def training_state(model: torch.nn.Module) -> TrainingState:
            optimizer = torch.optim.AdamW(
                (p for p in model.parameters() if p.requires_grad), lr=0.003, eps=1e-5
            )
            return TrainingState(model, optimizer)

        torch.manual_seed(430)
        serial = new_model()
        _check_step_utilization(serial, dp_rank, mesh)
        with torch.no_grad():
            for param in serial.parameters():
                if param.requires_grad:
                    param.normal_(0, 0.03)
        dormant = {
            n: p.detach().clone()
            for n, p in serial.named_parameters()
            if ".extra_adapters.1." in n
        }
        assert dormant
        runner = as_replicas(deepcopy(serial))
        state = training_state(runner)
        reference = training_state(serial)

        # Two distinct packed batches under DP2 × CP2. The final CP4 case
        # exercises the default head when three ranks own zero valid targets.
        checkpoint = directory / "after-first-update"
        for step, chunk in enumerate((0, 3, None)):
            if step == 2:
                local = global_batches = [Microbatch(torch.tensor([[9, 6]]))]
                group = Parallelism(num_gpus=4, cp=4).create_context_group()
                count = 1
            else:
                local = _logical_batches(dp_rank, step)
                global_batches = [
                    b for i in range(mesh.dp) for b in _logical_batches(i, step)
                ]
                group = cp_group
                count = 24 - 2 * step
            expected = train_step(
                serial, reference.optimizer, global_batches, head_chunk_size=chunk
            )
            actual = train_step(
                runner,
                state.optimizer,
                local,
                context_group=group,
                head_chunk_size=chunk,
            )
            state.step += 1
            assert actual.target_tokens == expected.target_tokens == count
            assert actual.loss == pytest.approx(expected.loss, abs=2e-6)
            assert actual.grad_norm == pytest.approx(
                expected.grad_norm, rel=3e-5, abs=2e-7
            )
            for name, param in runner.named_parameters():
                ref = serial.get_parameter(name)
                torch.testing.assert_close(param, ref, atol=3e-6, rtol=3e-5)
                torch.testing.assert_close(param.grad, ref.grad, atol=3e-7, rtol=3e-5)
                torch.testing.assert_close(
                    state.optimizer.state.get(param),
                    reference.optimizer.state.get(ref),
                    atol=3e-8,
                    rtol=3e-5,
                )
                if name in dormant:
                    torch.testing.assert_close(param, dormant[name], atol=0, rtol=0)
                    assert param.grad is None and param not in state.optimizer.state

            if step == 0:
                dcp.save({"train": state}, checkpoint_id=checkpoint)
            elif step == 1:
                fresh = as_replicas(new_model())
                restored = training_state(fresh)
                dcp.load({"train": restored}, checkpoint_id=checkpoint)
                assert restored.step == 1
                replay = train_step(
                    fresh,
                    restored.optimizer,
                    _logical_batches(dp_rank, restored.step),
                    context_group=cp_group,
                    head_chunk_size=chunk,
                )
                restored.step += 1
                assert (
                    replay.target_tokens,
                    replay.loss,
                    replay.grad_norm,
                    restored.step,
                ) == (
                    actual.target_tokens,
                    actual.loss,
                    actual.grad_norm,
                    state.step,
                )
                torch.testing.assert_close(
                    fresh.state_dict(), runner.state_dict(), rtol=0, atol=0
                )
                torch.testing.assert_close(
                    restored.optimizer.state_dict(),
                    state.optimizer.state_dict(),
                    rtol=0,
                    atol=0,
                )
                for name, param in fresh.named_parameters():
                    torch.testing.assert_close(
                        param.grad, runner.get_parameter(name).grad, rtol=0, atol=0
                    )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_mixed_adapters_cp_by_dp_match_serial_adamw(tmp_path: Path) -> None:
    run_cpu_workers(_compare_updates, tmp_path, nprocs=4)


def test_cp_zigzag_counts_only_owned_real_tokens_and_starts() -> None:
    batch = Microbatch(
        torch.arange(8)[None], packed=PackedDocuments.from_lengths((3, 5), "cpu")
    )
    # Both ranks own early and late chunks of both independently padded documents.
    assert [context_token_counts(batch, (3, 3), 2, rank) for rank in range(2)] == [
        (6, 3, 2),
        (6, 3, 0),
    ]

    # A nine-token pack grows to twelve physical positions. Its real document
    # lengths exclude the final padding token in each physical document.
    odd = Microbatch(
        torch.arange(9)[None], packed=PackedDocuments.from_lengths((4, 5), "cpu")
    )
    assert [context_token_counts(odd, (3, 4), 2, rank) for rank in range(2)] == [
        (6, 3, 2),
        (6, 4, 0),
    ]
    short = Microbatch(torch.tensor([[9, 6]]))
    assert [context_token_counts(short, (2,), 4, rank) for rank in range(4)] == [
        (2, 1, 1),
        (2, 1, 0),
        (2, 0, 0),
        (2, 0, 0),
    ]


def test_cp1_leaves_odd_packed_row_unpadded() -> None:
    batch = Microbatch(
        torch.arange(9)[None], packed=PackedDocuments.from_lengths((4, 5), "cpu")
    )
    group = Parallelism(cp=1).create_context_group()
    prepared = prepare_microbatch(batch, group)
    assert prepared["input_ids"] is batch.input_ids
    assert prepared["packed"] is batch.packed
    assert prepared["context_parallel"] is None
    assert prepared["target_ids"][prepared["target_mask"]].tolist() == [
        1,
        2,
        3,
        5,
        6,
        7,
        8,
    ]
    assert context_token_counts(batch, (4, 5), 1, 0) == (9, 9, 2)


def _check_padded_rows(group: dist.ProcessGroup, rank: int) -> None:
    ids = torch.arange(9)[None]
    valid = torch.tensor([[True, True, True, False, True, True, True, True, False]])
    # A document passed alone and in a pack must route the same expert rows,
    # including its masked padding after the recurrent stack's CP exchange.
    model = build_test_gpt_oss(lora_adapters=_ADAPTERS, dtype=torch.bfloat16)
    runner = Trainer(model, TrainingConfig(parallelism=Parallelism(num_gpus=2, cp=2)))
    runner.context_group = group
    plain, _, _ = runner._prepare_batch(Microbatch(ids, valid))
    single, _, _ = runner._prepare_batch(
        Microbatch(ids, valid, packed=PackedDocuments.from_lengths((9,), "cpu"))
    )
    for key in ("input_ids", "target_mask", "score_mask"):
        assert torch.equal(plain[key], single[key])
    cp = plain["context_parallel"]
    assert cp.packed.real_lengths == (9,)
    assert cp.packed.position_ids.tolist() == [[*range(9), 8, 8, 8]]
    assert torch.equal(
        cp.packed.position_ids, single["context_parallel"].packed.position_ids
    )

    batch = Microbatch(
        ids, valid, PackedDocuments.from_lengths((4, 5), "cpu"), torch.tensor([0, 1])
    )
    packed = prepare_microbatch(batch, group, pad_token_id=17)
    shard = packed["context_parallel"]
    assert shard.sequence_layout == "zigzag"
    assert shard.global_length == 12 and shard.sequence_lengths == (6, 6)
    assert packed["input_ids"].shape == (1, 6)
    assert packed["input_ids"][0].tolist() == (
        [0, 3, 4, 5, 17, 17] if rank == 0 else [1, 2, 6, 7, 8, 17]
    )
    assert shard.packed.physical_lengths == (4, 8)
    assert shard.position_ids[0].tolist() == (
        [0, 3, 0, 1, 4, 4] if rank == 0 else [1, 2, 2, 3, 4, 4]
    )
    assert packed["adapter_slots"][0].tolist() == [0, 0, 1, 1, 1, 1]
    mask = packed["target_mask"][0]
    # The second document's first token cannot be a target for the first.
    assert mask.tolist() == (
        [True, False, True, True, False, False]
        if rank == 0
        else [True, False, True, False, False, False]
    )
    assert packed["target_ids"][0, mask].tolist() == (
        [1, 5, 6] if rank == 0 else [2, 7]
    )
    assert packed["adapter_slots"][0, mask].tolist() == (
        [0, 1, 1] if rank == 0 else [0, 1]
    )
    dense = prepare_microbatch(Microbatch(ids.expand(2, -1)), group)
    assert dense["input_ids"].shape == (2, 6)
    assert dense["context_parallel"].sequence_layout == "zigzag"
    for labels, mask in zip(dense["target_ids"], dense["target_mask"], strict=True):
        assert labels[mask].tolist() == ([1, 2, 3] if rank == 0 else [4, 5, 6, 7, 8])


def _check_recurrent_exchange(group: dist.ProcessGroup, device: torch.device) -> None:
    # Even adjacent documents with the same slot need independent CP cuts.
    # Use custom positions so a reset or a missing segment offset is visible.
    rank, size = group.rank(), group.size()
    lengths, real = (8, 16, 8, 24), (7, 13, 6, 21)
    slots = (0, 0, 2, 3) if size == 2 else (2, 2, 2, 2)
    ids = torch.arange(sum(lengths), device=device)[None]
    packed = PackedDocuments(lengths, 3 * ids + 7, real_lengths=real)
    batch = Microbatch(
        ids, packed=packed, adapter_slots=torch.tensor(slots, device=device)
    )
    local = prepare_microbatch(batch, group)
    zigzag, cp = local["input_ids"], local["context_parallel"]
    routing = AdapterRouting.from_tokens(local["adapter_slots"], zigzag, 4)
    x = zigzag.unsqueeze(-1).expand(-1, -1, 512).to(torch.bfloat16).requires_grad_()
    # A convolution-only stack needs one contiguous range of the entire
    # pack. The shard boundary can now bisect an adapter's span.
    whole = contiguous_context(cp, per_document=False)
    with use_adapter_routing(routing):
        mapped = whole.adapter_routing()
        assert mapped is not None
        expected_slots = whole.to_contiguous(local["adapter_slots"])
        torch.testing.assert_close(mapped.slots, expected_slots.flatten())
        assert (
            mapped.spans == AdapterRouting.from_tokens(expected_slots, zigzag, 4).spans
        )
        ordered = whole.to_contiguous(zigzag)
        torch.testing.assert_close(ordered, ids.chunk(size, dim=1)[rank])
        torch.testing.assert_close(whole.restore(ordered), zigzag)

    layout = contiguous_context(cp)
    with use_adapter_routing(routing):
        shard = layout.shard
        assert isinstance(shard, SegmentedShard)
        assert current_adapter_routing() is routing
        expected = []
        history, uses = [], []
        assert shard.document_widths == tuple(n // size for n in lengths)
        assert shard.packed is packed
        for tokens in ids.split(lengths, dim=1):
            start = rank * (tokens.size(1) // size)
            owned = tokens.chunk(size, dim=1)[rank]
            expected.append(owned)
            # Five preceding tokens can span several ranks.
            left = torch.arange(owned.size(1), device=device)
            history.append(
                torch.nn.functional.pad(tokens, (5, 0))[
                    :, start : start + 5 + owned.size(1)
                ]
            )
            uses.append(1 + ((left + 5) // owned.size(1)).clamp_max(size - rank - 1))
        ordered = layout.to_contiguous(x)
        values = ordered.detach().requires_grad_()
        context = CausalHistory(values, 5, shard)
        torch.testing.assert_close(
            context.values.index_select(1, context.indices), ordered
        )
        torch.testing.assert_close(
            context.values[..., 0], torch.cat(history, 1).bfloat16()
        )
        for delay in (0, 1, 5):
            rows = torch.cat(
                [part[:, 5 - delay : part.size(1) - delay] for part in history], 1
            )
            torch.testing.assert_close(context.lag(delay)[..., 0], rows.bfloat16())
        (grad,) = torch.autograd.grad(context.values.sum(), values)
        torch.testing.assert_close(grad[0, :, 0], torch.cat(uses).bfloat16())
        # Fused convolutions keep the prefixes separate and add their gradients
        # to an already populated dX, including when several peers use one row.
        exchange = HaloExchange(shard, 5)
        with torch.no_grad():
            halo = exchange.fetch(values)
            assert halo is not None
            torch.testing.assert_close(
                halo[..., 0], torch.cat([part[:, :5] for part in history]).bfloat16()
            )
            dx = torch.ones_like(values)
            dh = exchange.empty_grad(dx)
            assert dh is not None and dh.shape == halo.shape
            exchange.add_grad(dx, dh.fill_(1))
            torch.testing.assert_close(dx, grad)
        ordered.retain_grad()
        target = torch.cat(expected, dim=1)
        torch.testing.assert_close(ordered[..., 0], target.bfloat16())
        torch.testing.assert_close(shard.position_ids, 3 * target + 7)
        # Recompute attention after the forward's routing context has exited.
        visits = []

        def attention(rows: torch.Tensor) -> torch.Tensor:
            restored, original = layout.attention_input(rows)
            assert original is cp
            visits.append(current_adapter_routing() is routing)
            torch.testing.assert_close(restored, x)
            return restored.float().square().sum() / 2

        loss = checkpoint(
            attention,
            ordered,
            use_reentrant=False,
            context_fn=checkpoint_adapter_context,
        )
        # Peers with frozen projections still owe the reverse exchange.
        projected = ordered.detach().requires_grad_(rank == 0)
        mixed = layout.restore(projected)
    loss.backward()
    assert visits == [True, True]
    torch.testing.assert_close(ordered.grad, ordered)
    torch.testing.assert_close(x.grad, x)
    mixed.backward(x.detach())
    if rank == 0:
        torch.testing.assert_close(projected.grad, ordered)


def _cuda_update_parity(rank: int, init: str) -> None:
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl", init_method=init, world_size=2, rank=rank, device_id=device
    )
    try:
        torch.manual_seed(7295)
        serial = build_test_gpt_oss(
            dtype=torch.bfloat16,
            device=device,
            lora_adapters=[{"rank": 8}, {"rank": 4}, {"rank": 2}],
        )
        # Keep the BF16 parity comparison continuous. Tiny FA4 roundoff near
        # a top-k tie can otherwise change which experts receive gradients.
        for layer in serial.decoder_layers():
            router = layer.mlp.router
            router.top_k = router.num_experts
        with torch.no_grad():
            for param in serial.parameters():
                if param.requires_grad:
                    param.normal_(0, 0.03)
        model = deepcopy(serial)
        group = Parallelism(num_gpus=2, cp=2).create_context_group()
        assert group is not None
        _check_recurrent_exchange(group, device)
        runner = as_replicas(model)
        before = {
            n: p.detach().clone()
            for n, p in serial.named_parameters()
            if p.requires_grad
        }
        ref_opt = torch.optim.AdamW(serial.parameters(), lr=1e-3, eps=3e-5)
        cp_opt = torch.optim.AdamW(model.parameters(), lr=1e-3, eps=3e-5)
        # Both documents require independent padding for mirrored CP shards.
        lengths = (129, 191)
        ids = torch.arange(sum(lengths), dtype=torch.long, device=device)[None]
        batch = Microbatch(
            ids,
            packed=PackedDocuments.from_lengths(lengths, device),
            adapter_slots=torch.tensor([0, 1], device=device),
        )
        ref = train_step(serial, ref_opt, [batch], head_chunk_size=64)
        cp = train_step(
            runner, cp_opt, [batch], context_group=group, head_chunk_size=64
        )
        assert cp.target_tokens == ref.target_tokens == sum(lengths) - len(lengths)
        gradients, updates, refs, ref_updates = [], [], [], []
        for name, p in model.named_parameters():
            q = serial.get_parameter(name)
            assert (p.grad is None) == (q.grad is None)
            assert (p in cp_opt.state) == (q in ref_opt.state)
            if q.grad is not None:
                assert p.grad is not None
                gradients.append(p.grad.flatten())
                refs.append(q.grad.flatten())
                updates.append((p.detach() - before[name]).flatten())
                ref_updates.append((q.detach() - before[name]).flatten())

        def relative_l2(
            actual: list[torch.Tensor], expected: list[torch.Tensor]
        ) -> float:
            target = torch.cat(expected)
            return ((torch.cat(actual) - target).norm() / target.norm()).item()

        grad_error = relative_l2(gradients, refs)
        update_error = relative_l2(updates, ref_updates)
        if rank == 0:
            print(
                f"CP/serial BF16 FA4 loss {cp.loss:.8f}/{ref.loss:.8f}; gradient relative L2={grad_error:.6g}, AdamW update relative L2={update_error:.6g}"
            )
        assert cp.loss == pytest.approx(ref.loss, abs=2e-3)
        assert grad_error < 0.02
        assert update_error < 0.04
    finally:
        dist.destroy_process_group()


@pytest.mark.gpu(count=2, dedicated=True, sm=(90, 100, 103))
def test_bf16_fa4_cp2_matches_serial_adamw(tmp_path: Path) -> None:
    mp.spawn(_cuda_update_parity, args=((tmp_path / "nccl-init").as_uri(),), nprocs=2)
