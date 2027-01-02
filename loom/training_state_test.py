from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.tensor import DTensor

from loom._sft import sft_step
from loom._testing import build_test_gpt_oss, run_cpu_workers, train_step
from loom.block_scaled_tensor import BlockScaledTensor
from loom.engine import Microbatch
from loom.layers.linear import Linear
from loom.layers.lora_config import LoRAConfig
from loom.numerics import DType
from loom.optimizer import AdamW, AdamWConfig
from loom.parallelism import Parallelism
from loom.train import Trainer, temporary_update, training_optimizer
from loom.training_state import TrainingState

# DCP warns about single-process mode even with an explicit no_dist=True.
_single_process_dcp = pytest.mark.filterwarnings(
    r"ignore:torch\.distributed is disabled, .* in a single process:UserWarning:torch\.distributed\.checkpoint\."
)


def _cuda_resume(rank: int, root: Path) -> None:
    import torch.distributed as dist

    from loom.host_memory import host_writer, shared_pinned_like
    from loom.kernels.host_embedding import host_embedding

    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        "nccl",
        init_method=(root / "store").as_uri(),
        rank=rank,
        world_size=2,
        device_id=device,
    )
    try:
        for moment_dtype in (DType.FP32, DType.BF16):
            _check_master_resharding(root, device, moment_dtype)
        for fsdp in (1, 2):
            model = torch.nn.Linear(4, 4, device=device)
            table = shared_pinned_like(
                torch.empty(16, 128, dtype=torch.bfloat16), device
            )
            model.register_parameter(
                "table", torch.nn.Parameter(table, requires_grad=False)
            )
            setattr(model, "host_parameter_names", ("table",))
            layout = Parallelism(num_gpus=2, fsdp=fsdp)
            state = TrainingState(
                *training_optimizer(model, device, 0.01, parallelism=layout)
            )
            assert host_writer(table) == (rank == 0)
            assert ("table" in state.state_dict()["model"]) == (rank == 0)
            if rank == 0:
                table.fill_(42)
            dist.barrier()
            path = root / str(fsdp)
            dcp.save({"train": state}, checkpoint_id=path)
            if rank == 0:
                table.zero_()
            dist.barrier()
            dcp.load({"train": state}, checkpoint_id=path)
            rows = host_embedding(
                model.get_parameter("table"), torch.arange(16, device=device)
            )
            assert (rows == 42).all()
    finally:
        dist.destroy_process_group()


@pytest.mark.gpu(count=2, dedicated=True, sm_min=90)
def test_dcp_offloaded_moments_and_shared_table_single_writer(tmp_path: Path) -> None:
    torch.multiprocessing.spawn(_cuda_resume, args=(tmp_path,), nprocs=2)


def test_snapshot_does_not_advance_fresh_optimizer() -> None:
    model = torch.nn.Linear(2, 2)
    opt = AdamW(model.parameters())
    snapshot = TrainingState(model, opt).state_dict()
    assert not opt.state
    assert snapshot["optimizer"]["state"]["weight"]["step"].item() == -1
    model(torch.ones(1, 2)).sum().backward()
    opt.step()
    assert opt.state[model.weight]["step"].item() == 1


def test_unknown_optimizer_schema_is_rejected_without_stepping() -> None:
    class CustomAdamW(AdamW):
        pass

    model = torch.nn.Linear(2, 2)
    for cls in (torch.optim.AdamW, CustomAdamW):
        optimizer = cls(model.parameters())
        with pytest.raises(TypeError, match=cls.__name__ + "$"):
            TrainingState(model, optimizer)  # ty: ignore[invalid-argument-type]
        assert not optimizer.state


@_single_process_dcp
@pytest.mark.parametrize("lora_rank", [0, 2])
def test_dcp_restores_weights_adamw_and_next_update(
    tmp_path: Path, lora_rank: int
) -> None:
    torch.manual_seed(88)
    batch = [Microbatch(torch.tensor([[1, 2, 3, 4]]), sr_seed=19)]

    def new_state() -> TrainingState:
        model = build_test_gpt_oss(lora_rank=lora_rank)
        opt = AdamW((p for p in model.parameters() if p.requires_grad), lr=0.01)
        return TrainingState(model, opt)

    original = new_state()
    train_step(original.model, original.optimizer, batch)
    original.step += 1
    dcp.save({"train": original}, checkpoint_id=tmp_path)
    restored = new_state()
    dcp.load({"train": restored}, checkpoint_id=tmp_path)
    assert original.step == restored.step == 1
    for state in (original, restored):
        train_step(state.model, state.optimizer, batch)
    torch.testing.assert_close(
        original.model.state_dict(), restored.model.state_dict(), rtol=0, atol=0
    )


def test_dcp_requires_matching_max_lora_config() -> None:
    source = build_test_gpt_oss(max_lora_config=LoRAConfig(5, train_mlp=False))
    target = build_test_gpt_oss(max_lora_rank=5)
    state = TrainingState(source, AdamW(source.parameters())).model_state_dict()
    with pytest.raises(ValueError, match="maximum LoRA configuration"):
        TrainingState(target, AdamW(target.parameters())).load_state_dict(state)


@_single_process_dcp
def test_dcp_restores_adapter_layout_and_moments(tmp_path: Path) -> None:
    torch.manual_seed(91)
    source = build_test_gpt_oss(max_lora_rank=5, num_adapters=2)
    target = build_test_gpt_oss(max_lora_config=LoRAConfig(5), num_adapters=2)
    config = LoRAConfig(2, train_unembed=False)
    ids = torch.tensor([[1, 2, 3, 4]])
    batch = [Microbatch(ids, adapter_slots=torch.tensor([1]), sr_seed=19)]
    with (
        Trainer(source, lr=0.01) as original,
        Trainer(target, lr=0.01) as resumed,
    ):
        original.add_adapter(config, slot=1, seed=42)
        sft_step(original, batch)
        saved = TrainingState(original.model, original.optimizer, step=1)
        dcp.save({"train": saved}, checkpoint_id=tmp_path)

        # Restore over a different live adapter, including its Adam moments.
        resumed.add_adapter(LoRAConfig(4), slot=0, seed=11)
        sft_step(resumed, [Microbatch(ids, adapter_slots=torch.tensor([0]))])
        restored = TrainingState(resumed.model, resumed.optimizer)
        dcp.load({"train": restored}, checkpoint_id=tmp_path)
        assert target.lora_adapters == (None, config)
        assert restored.step == 1
        torch.testing.assert_close(
            resumed.optimizer.state_dict(),
            original.optimizer.state_dict(),
            rtol=0,
            atol=0,
        )

        sft_step(original, batch)
        sft_step(resumed, batch)
        torch.testing.assert_close(
            target.state_dict(), source.state_dict(), rtol=0, atol=0
        )


@_single_process_dcp
@pytest.mark.parametrize("active", [(), (0, 0, 2)])
@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.gpu(sm_min=90))],
)
def test_dcp_restores_lazy_adamw_slots(
    tmp_path: Path, active: tuple[int, ...], device: str
) -> None:
    torch.manual_seed(42)

    def new_state() -> TrainingState:
        model = build_test_gpt_oss(
            device=device,
            lora_adapters=[LoRAConfig(2, train_mlp=False, train_unembed=False)] * 3,
        )
        opt = AdamW(
            (p for p in model.parameters() if p.requires_grad),
            lr=0.01,
            amsgrad=True,
            fused=device == "cuda",
        )
        return TrainingState(model, opt)

    def update(state: TrainingState, slot: int) -> None:
        batch = Microbatch(
            torch.tensor([[1, 2, 3, 4]], device=device),
            adapter_slots=torch.tensor([slot], device=device),
            sr_seed=state.step,
        )
        train_step(state.model, state.optimizer, [batch])
        state.step += 1

    def moments(state: TrainingState) -> dict:
        return {
            name: {k: v.clone() for k, v in state.optimizer.state[p].items()}
            for name, p in state.model.named_parameters()
            if p in state.optimizer.state
        }

    original = new_state()
    for slot in active:
        update(original, slot)
    expected = moments(original)
    assert not any("extra_adapters.0." in name for name in expected)
    assert {int(v["step"]) for v in expected.values()} == ({1, 2} if active else set())
    for name, entry in original.state_dict()["optimizer"]["state"].items():
        if name not in expected:
            assert entry["step"].item() == -1
            assert all(t.device.type == "cpu" for t in entry.values())
    dcp.save({"train": original}, checkpoint_id=tmp_path)
    torch.testing.assert_close(moments(original), expected, rtol=0, atol=0)
    restored = new_state()
    assert not restored.optimizer.state
    dcp.load({"train": restored}, checkpoint_id=tmp_path)
    assert restored.step == len(active)
    torch.testing.assert_close(moments(restored), expected, rtol=0, atol=0)
    # The first update to the previously idle slot must start at step 1.
    for state in (original, restored):
        update(state, 1)
        assert {
            int(v["step"])
            for n, v in moments(state).items()
            if "extra_adapters.0." in n
        } == {1}
    torch.testing.assert_close(
        original.model.state_dict(), restored.model.state_dict(), rtol=0, atol=0
    )
    torch.testing.assert_close(moments(original), moments(restored), rtol=0, atol=0)
    # Restoring over a training run must also discard a previously live slot.
    dcp.load({"train": restored}, checkpoint_id=tmp_path)
    torch.testing.assert_close(moments(restored), expected, rtol=0, atol=0)


@_single_process_dcp
def test_dcp_restores_legacy_partial_adamw_into_fresh_target(tmp_path: Path) -> None:
    from torch.distributed.checkpoint.state_dict import get_state_dict

    adapters = [LoRAConfig(2, train_mlp=False, train_unembed=False)] * 2
    source = build_test_gpt_oss(lora_adapters=adapters)
    legacy = torch.optim.AdamW(p for p in source.parameters() if p.requires_grad)
    # One target gives the same normalization before and after backward.
    ids = torch.tensor([[1, 2]])

    def legacy_step() -> None:
        legacy.zero_grad(set_to_none=True)
        logits = source(ids, adapter_slots=torch.ones_like(ids))
        torch.nn.functional.cross_entropy(logits[:, 0], ids[:, 1]).backward()
        legacy.step()

    legacy_step()
    model, optimizer = get_state_dict(source, legacy)
    dcp.save(
        {"train": {"model": model, "optimizer": optimizer, "step": 1}},
        checkpoint_id=tmp_path,
    )
    target = build_test_gpt_oss(lora_adapters=adapters)
    restored = TrainingState(
        target, AdamW(p for p in target.parameters() if p.requires_grad)
    )
    dcp.load(
        {"train": restored},
        checkpoint_id=tmp_path,
        planner=dcp.DefaultLoadPlanner(allow_partial_load=True),
    )
    assert restored.step == 1
    torch.testing.assert_close(
        legacy.state_dict(), restored.optimizer.state_dict(), rtol=0, atol=0
    )
    legacy_step()
    batch = Microbatch(ids, adapter_slots=torch.tensor([1]))
    train_step(target, restored.optimizer, [batch], head_chunk_size=0)
    torch.testing.assert_close(source.state_dict(), target.state_dict(), rtol=0, atol=0)


@_single_process_dcp
@pytest.mark.parametrize("packed", [False, True])
def test_dcp_full_fine_tuning_weights(tmp_path: Path, packed: bool) -> None:
    model = Linear(32, 32, bias=True, dtype=torch.bfloat16)
    model.mxfp8_training = packed
    model.register_parameter("tied", model.get_parameter("weight"))
    initial = model.weight.detach().float()
    state = TrainingState(*training_optimizer(model, torch.device("cpu"), 1e-3))
    if packed:
        with temporary_update(model, state.optimizer) as scratch:
            model.weight.grad = torch.randn(model.weight.shape)
            scratch.step()
        assert not state.optimizer.state
        assert torch.equal(state.state_dict()["model"]["weight"], initial)
    model.weight.grad = torch.ones(model.weight.shape)
    state.optimizer.step()  # The bias has no Adam state yet.
    master = state.optimizer.state[model.weight]["master"].clone()
    bias = model.bias.detach().clone()
    path = tmp_path / "current"
    keys = dcp.save({"train": state}, checkpoint_id=path).state_dict_metadata
    assert not any(k.endswith(".master") or k.endswith(".tied") for k in keys)
    for name in ("weight", "bias"):
        info = keys[f"train.model.{name}"]
        assert (
            isinstance(info, dcp.TensorStorageMetadata)
            and info.properties.dtype == torch.float32
        )

    state.optimizer.state.clear()
    for p in model.parameters():
        p.detach().copy_(torch.zeros(p.shape))
    weights = state.model_state_dict()
    dcp.load({"train": weights}, checkpoint_id=path)
    state.load_state_dict(weights)
    assert not state.optimizer.state
    if packed:
        expected = BlockScaledTensor.quantize(master, DType.MXFP8, block_shape=(32, 32))
        assert isinstance(model.weight, BlockScaledTensor)
        assert torch.equal(
            model.weight.blocks.view(torch.uint8), expected.blocks.view(torch.uint8)
        )
        assert torch.equal(model.weight.scales, expected.scales)
        assert torch.equal(state.model_state_dict()["model"]["weight"], master)
    else:
        assert torch.equal(model.weight, master.bfloat16())
    dcp.load({"train": state}, checkpoint_id=path)
    assert torch.equal(state.optimizer.state[model.weight]["master"], master)
    assert torch.equal(model.bias, bias) and model.bias not in state.optimizer.state
    if packed:
        restored = state.optimizer.state[model.weight]["master"]
        state.optimizer.state.clear()
        model.weight.grad = torch.zeros(model.weight.shape)
        state.optimizer.step()
        assert state.optimizer.state[model.weight]["master"] is restored


@_single_process_dcp
@pytest.mark.gpu
def test_dcp_restores_fractional_offload(tmp_path: Path) -> None:
    def state(fraction: float) -> TrainingState:
        model = torch.nn.Linear(16, 64, device="cuda", dtype=torch.bfloat16)
        return TrainingState(
            *training_optimizer(
                model, torch.device("cuda"), 1e-3, offload_optimizer_state=fraction
            )
        )

    def step(job: TrainingState) -> dict:
        for p in job.model.parameters():
            p.grad = torch.ones_like(p, dtype=torch.float32)
        job.optimizer.step()
        return job.optimizer.state_dict()

    source = state(0.0)
    step(source)
    # Half the state bytes falls inside the weight, leaving the bias on GPU.
    for fraction, pinned in ((0.5, 1), (1.0, 2), (0.0, 0)):
        path = tmp_path / str(fraction)
        dcp.save({"train": source}, checkpoint_id=path)
        resumed = state(fraction)
        dcp.load({"train": resumed}, checkpoint_id=path)
        for i, p in enumerate(resumed.model.parameters()):
            for key in ("master", "exp_avg", "exp_avg_sq"):
                assert resumed.optimizer.state[p][key].is_pinned() == (i < pinned)
        torch.testing.assert_close(
            step(source), step(resumed), rtol=0, atol=0, check_device=False
        )
        source = resumed


def _check_master_resharding(
    root: Path, device: torch.device, moment_dtype: DType
) -> None:
    """Resume the same sub-BF16 update across replicas and uneven FSDP shards."""

    def state(fsdp: int) -> TrainingState:
        # ZeRO splits the columns, while FSDP splits rows unevenly.
        model = torch.nn.Linear(4, 5, bias=False, dtype=torch.bfloat16, device=device)
        torch.nn.init.ones_(model.weight)
        layout = Parallelism(num_gpus=2, fsdp=fsdp)
        return TrainingState(
            *training_optimizer(
                model,
                device,
                1e-3,
                parallelism=layout,
                optimizer=AdamWConfig(moment_dtype=moment_dtype),
                offload_optimizer_state=fsdp > 1,
            )
        )

    def update(job: TrainingState) -> None:
        job.optimizer.zero_grad(set_to_none=True)
        job.model(
            torch.ones(1, 4, dtype=torch.bfloat16, device=device)
        ).sum().backward()
        job.optimizer.step()
        job.step += 1

    def full(job: TrainingState) -> dict[str, torch.Tensor]:
        p = next(job.model.parameters())
        assert isinstance(job.optimizer, AdamW)
        job.optimizer.synchronize_offload()
        if job.optimizer.shards:
            master = job.optimizer.state[p]["master"]
            assert isinstance(master, DTensor) and master.to_local().numel() < p.numel()
        tensors = {}
        for name, t in {"weight": p, **job.optimizer.state[p]}.items():
            if (
                device.type == "cuda"
                and isinstance(p, DTensor)
                and name not in ("weight", "step")
            ):
                assert isinstance(t, DTensor) and t.to_local().is_pinned()
                assert t.device_mesh == p.device_mesh and t.placements == p.placements
                t = t.to(device)
            assert t.device == device
            tensors[name] = t.full_tensor() if isinstance(t, DTensor) else t
        assert tensors["exp_avg"].dtype == moment_dtype.as_torch()
        assert tensors["exp_avg_sq"].dtype == moment_dtype.as_torch()
        return tensors

    source = state(1)
    update(source)
    assert source.state_dict().keys() == {"model", "optimizer", "step"}
    assert torch.all(full(source)["weight"] == 1)
    assert torch.all(full(source)["master"] < 1)
    for degree in (2, 1):
        path = root / f"master-fsdp-{degree}-{moment_dtype}"
        dcp.save({"train": source}, checkpoint_id=path)
        resumed = state(degree)
        dcp.load({"train": resumed}, checkpoint_id=path)
        torch.testing.assert_close(full(source), full(resumed), atol=0, rtol=0)
        update(source)
        update(resumed)
        torch.testing.assert_close(full(source), full(resumed), atol=0, rtol=0)
        assert torch.all(full(resumed)["weight"] < 1)
        source = resumed


def _fsdp_resume(rank: int, root: Path) -> None:
    import torch.distributed as dist

    from loom.checkpoint import save_adapter

    dist.init_process_group(
        "gloo", init_method=(root / "store").as_uri(), rank=rank, world_size=2
    )
    try:
        for moment_dtype in (DType.FP32, DType.BF16):
            _check_master_resharding(root, torch.device("cpu"), moment_dtype)

        def state(*, sharded: bool) -> TrainingState:
            # Odd adapter ranks exercise uneven parameter and moment shards.
            model = build_test_gpt_oss(
                lora_adapters=[LoRAConfig(3, train_mlp=False, train_unembed=False)]
            )
            if sharded:
                Parallelism(num_gpus=2, fsdp=2).configure_fsdp(model)
            trainable = (p for p in model.parameters() if p.requires_grad)
            return TrainingState(model, AdamW(trainable, foreach=False))

        torch.manual_seed(319)
        original = state(sharded=True)
        with pytest.raises(ValueError, match="TrainingState"):
            save_adapter(
                original.model,
                root / "adapter",
                base_model_name_or_path="fixtures/seeded-base",
            )
        dcp.save({"train": original}, checkpoint_id=root / "initial")
        plain = state(sharded=False)
        dcp.load({"train": plain}, checkpoint_id=root / "initial")
        assert not original.optimizer.state and not plain.optimizer.state

        # The two ranks see identical examples, so the averaged gradient should
        # give the same update as a single copy of the unsharded model.
        batch = [Microbatch(torch.tensor([[1, 2, 3, 4]]), sr_seed=19)]
        for job in (plain, original):
            train_step(job.model, job.optimizer, batch)
            job.step += 1
        dcp.save({"train": plain}, checkpoint_id=root / "trained")
        resumed = state(sharded=True)
        dcp.load({"train": resumed}, checkpoint_id=root / "trained")
        assert resumed.step == 1
        for job in (original, resumed):
            train_step(job.model, job.optimizer, batch)
        for name, a in original.model.named_parameters():
            b = resumed.model.get_parameter(name)
            if name == "lm_head.weight":
                assert not isinstance(a, DTensor) and not isinstance(b, DTensor)
            else:
                assert isinstance(a, DTensor) and isinstance(b, DTensor)
                a, b = a.to_local(), b.to_local()
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def test_dcp_reshards_between_fsdp_and_plain_models(tmp_path: Path) -> None:
    run_cpu_workers(_fsdp_resume, tmp_path)
