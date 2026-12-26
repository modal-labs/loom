"""Native Stitch weight-sync integration for Loom trainers.

Requires ``stitch`` (install with ``pip install loom[stitch]``; full-weight FFT
also requires ``miles-gpu-delta``).

Usage (FFT)::

    from loom.stitch import LoomGpuDeltaSync

    sync = LoomGpuDeltaSync(
        model,
        control_url=os.environ["STITCH_CONTROL_URL"],
        hf_checkpoint="/checkpoints/Muse-Glimmer-1.5-30B",
        versions_dir="/versions/run-1",
        versions_volume="stitch-versions",
        process_group=gloo_pg,
    )
    inference_url = sync.start()
    for step in range(1, num_steps + 1):
        train_step()
        sync.publish(step)

Usage (Single-LoRA / Multi-LoRA)::

    from loom.stitch import LoomLoraSync, LoomMultiLoraSync
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
from torch import nn

from .export import (
    build_peft_adapter_config,
    iter_canonical_hf_buckets,
    iter_canonical_lora_buckets,
)

if TYPE_CHECKING:
    from stitch.sync import GpuDeltaSyncSession, LoraCodec, LoraSyncSession, UploadMode


def _require_stitch() -> Any:
    try:
        import stitch
    except ImportError as exc:
        raise ImportError(
            "loom.stitch requires the 'stitch' package (install with `pip install loom[stitch]`)"
        ) from exc
    return stitch


class LoomGpuDeltaSync:
    """Native full-weight FFT sync from a Loom model to a Stitch inference pool."""

    def __init__(
        self,
        model: nn.Module,
        *,
        control_url: str,
        hf_checkpoint: str | Path,
        versions_dir: str | Path,
        versions_volume: str | None = None,
        versions_prefix: str = "",
        upload_mode: UploadMode = "auto",
        process_group: dist.ProcessGroup | None = None,
        target_bucket_bytes: int = 256 << 20,
        buffer_size: int = 512 << 20,
        codec: str | None = None,
        initial_sync_codec: str | None = None,
        frame_bytes: int | None = None,
        keep_hf_base: bool | None = None,
        proxy_key: str | None = None,
        proxy_secret: str | None = None,
        timeout: float = 300.0,
    ) -> None:
        stitch = _require_stitch()
        self.model = model
        self._process_group = process_group
        self._target_bucket_bytes = target_bucket_bytes
        self._sync = stitch.GpuDeltaSync(
            control_url=control_url,
            hf_checkpoint=hf_checkpoint,
            versions_dir=versions_dir,
            versions_volume=versions_volume,
            versions_prefix=versions_prefix,
            upload_mode=upload_mode,
            process_group=process_group,
            buffer_size=buffer_size,
            codec=codec,
            initial_sync_codec=initial_sync_codec,
            frame_bytes=frame_bytes,
            keep_hf_base=keep_hf_base,
            proxy_key=proxy_key,
            proxy_secret=proxy_secret,
            timeout=timeout,
        )

    @property
    def inference_url(self) -> str | None:
        return self._sync.inference_url

    @property
    def start_id(self) -> str | None:
        return self._sync.start_id

    @property
    def head_version(self) -> int | None:
        return self._sync.head_version

    @property
    def sync(self) -> Any:
        return self._sync

    def _iter_buckets(self) -> Any:
        return iter_canonical_hf_buckets(
            self.model,
            plan=self._sync.plan,
            process_group=self._process_group,
            target_bucket_bytes=self._target_bucket_bytes,
        )

    def start(
        self,
        *,
        version: int = -1,
        publication: dict[str, Any] | None = None,
        capture_baseline: bool = True,
    ) -> str:
        """Initialize the canonical plan, optionally capture baseline, and start Stitch."""
        return self._sync.start(
            self._iter_buckets if capture_baseline else None,
            version=version,
            publication=publication,
        )

    def publish(self, version: int) -> GpuDeltaSyncSession:
        """Export owned canonical HF buckets, commit/upload, wait for barrier, and advance baseline."""
        with self._sync.publish(version) as session:
            for bucket in self._iter_buckets():
                session.submit_bucket(bucket)
        return session

    def report_steps(
        self, seconds: float, waited: float, consumed: int
    ) -> dict[str, Any]:
        return self._sync.report_steps(seconds, waited, consumed)

    def report_load(
        self,
        produced: int | None = None,
        *,
        held: float = 0.0,
        lifetime: float | None = None,
    ) -> dict[str, Any]:
        return self._sync.report_load(produced, held=held, lifetime=lifetime)

    def close(self) -> None:
        self._sync.close()


class LoomLoraSync:
    """Native single-LoRA sync from a Loom model to a Stitch inference pool."""

    def __init__(
        self,
        model: nn.Module,
        *,
        control_url: str,
        versions_dir: str | Path,
        lora_name: str = "stitch_lora",
        versions_volume: str | None = None,
        versions_prefix: str = "",
        upload_mode: UploadMode = "auto",
        codec: LoraCodec = "bpxz",
        keyframe_interval: int = 32,
        bpxz_min_bytes: int = 16 << 20,
        keep: int = 16,
        dtype: torch.dtype = torch.bfloat16,
        preserve_live_scale: bool = True,
        per_expert: bool | None = None,
        base_model_name_or_path: str | None = None,
        revision: str | None = None,
        process_group: dist.ProcessGroup | None = None,
        target_bucket_bytes: int = 64 << 20,
        proxy_key: str | None = None,
        proxy_secret: str | None = None,
        timeout: float = 300.0,
    ) -> None:
        stitch = _require_stitch()
        self.model = model
        self._dtype = dtype
        self._preserve_live_scale = preserve_live_scale
        self._per_expert = per_expert
        self._base_model_name_or_path = base_model_name_or_path
        self._revision = revision
        self._process_group = process_group
        self._target_bucket_bytes = target_bucket_bytes
        self._sync = stitch.LoraSync(
            control_url=control_url,
            versions_dir=versions_dir,
            lora_name=lora_name,
            versions_volume=versions_volume,
            versions_prefix=versions_prefix,
            upload_mode=upload_mode,
            codec=codec,
            keyframe_interval=keyframe_interval,
            bpxz_min_bytes=bpxz_min_bytes,
            keep=keep,
            process_group=process_group,
            proxy_key=proxy_key,
            proxy_secret=proxy_secret,
            timeout=timeout,
        )

    @property
    def inference_url(self) -> str | None:
        return self._sync.inference_url

    @property
    def start_id(self) -> str | None:
        return self._sync.start_id

    @property
    def head_version(self) -> int | None:
        return self._sync.head_version

    @property
    def sync(self) -> Any:
        return self._sync

    @property
    def lora_name(self) -> str:
        return self._sync.lora_name

    def start(
        self, *, version: int = -1, publication: dict[str, Any] | None = None
    ) -> str:
        return self._sync.start(version=version, publication=publication)

    def publish(
        self,
        version: int,
        *,
        slot: int = 0,
        force_keyframe: bool = False,
    ) -> LoraSyncSession:
        adapter_config = build_peft_adapter_config(
            self.model,
            slot=slot,
            base_model_name_or_path=self._base_model_name_or_path,
            revision=self._revision,
            preserve_live_scale=self._preserve_live_scale,
        )
        with self._sync.publish(
            version, adapter_config=adapter_config, force_keyframe=force_keyframe
        ) as session:
            for bucket in iter_canonical_lora_buckets(
                self.model,
                slot=slot,
                dtype=self._dtype,
                preserve_live_scale=self._preserve_live_scale,
                per_expert=self._per_expert,
                process_group=self._process_group,
                target_bucket_bytes=self._target_bucket_bytes,
            ):
                session.submit_bucket(bucket)
        return session

    def report_steps(
        self, seconds: float, waited: float, consumed: int
    ) -> dict[str, Any]:
        return self._sync.report_steps(seconds, waited, consumed)

    def report_load(
        self,
        produced: int | None = None,
        *,
        held: float = 0.0,
        lifetime: float | None = None,
    ) -> dict[str, Any]:
        return self._sync.report_load(produced, held=held, lifetime=lifetime)


class LoomMultiLoraSync:
    """Native multi-slot / multi-tenant LoRA sync from a Loom model to Stitch."""

    def __init__(
        self,
        model: nn.Module,
        *,
        control_url: str,
        adapters_dir: str | Path,
        adapters_volume: str | None = None,
        adapters_prefix: str = "",
        upload_mode: UploadMode = "auto",
        codec: LoraCodec = "bpxz",
        keyframe_interval: int = 32,
        bpxz_min_bytes: int = 16 << 20,
        keep: int = 2,
        dtype: torch.dtype = torch.bfloat16,
        preserve_live_scale: bool = True,
        per_expert: bool | None = None,
        base_model_name_or_path: str | None = None,
        revision: str | None = None,
        process_group: dist.ProcessGroup | None = None,
        target_bucket_bytes: int = 64 << 20,
        proxy_key: str | None = None,
        proxy_secret: str | None = None,
        timeout: float = 300.0,
    ) -> None:
        stitch = _require_stitch()
        self.model = model
        self._dtype = dtype
        self._preserve_live_scale = preserve_live_scale
        self._per_expert = per_expert
        self._base_model_name_or_path = base_model_name_or_path
        self._revision = revision
        self._process_group = process_group
        self._target_bucket_bytes = target_bucket_bytes
        self._sync = stitch.MultiLoraSync(
            control_url=control_url,
            adapters_dir=adapters_dir,
            adapters_volume=adapters_volume,
            adapters_prefix=adapters_prefix,
            upload_mode=upload_mode,
            codec=codec,
            keyframe_interval=keyframe_interval,
            bpxz_min_bytes=bpxz_min_bytes,
            keep=keep,
            process_group=process_group,
            proxy_key=proxy_key,
            proxy_secret=proxy_secret,
            timeout=timeout,
        )

    @property
    def inference_url(self) -> str | None:
        return self._sync.inference_url

    @property
    def start_id(self) -> str | None:
        return self._sync.start_id

    @property
    def sync(self) -> Any:
        return self._sync

    def start(self) -> str:
        return self._sync.start()

    def publish_adapter(
        self,
        adapter_id: str,
        version: int,
        *,
        slot: int,
        lora_name: str | None = None,
        snapshot: bool = False,
        force_keyframe: bool = False,
        keep: int | None = None,
    ) -> LoraSyncSession:
        adapter_config = build_peft_adapter_config(
            self.model,
            slot=slot,
            base_model_name_or_path=self._base_model_name_or_path,
            revision=self._revision,
            preserve_live_scale=self._preserve_live_scale,
        )
        with self._sync.publish_adapter(
            adapter_id,
            version,
            adapter_config=adapter_config,
            lora_name=lora_name,
            snapshot=snapshot,
            force_keyframe=force_keyframe,
            keep=keep,
        ) as session:
            for bucket in iter_canonical_lora_buckets(
                self.model,
                slot=slot,
                dtype=self._dtype,
                preserve_live_scale=self._preserve_live_scale,
                per_expert=self._per_expert,
                process_group=self._process_group,
                target_bucket_bytes=self._target_bucket_bytes,
            ):
                session.submit_bucket(bucket)
        return session

    def withdraw_adapter(
        self,
        adapter_id: str,
        *,
        lora_name: str | None = None,
        path: str | None = None,
    ) -> dict[str, Any]:
        return self._sync.withdraw_adapter(adapter_id, lora_name=lora_name, path=path)

    def report_steps(
        self, seconds: float, waited: float, consumed: int
    ) -> dict[str, Any]:
        return self._sync.report_steps(seconds, waited, consumed)

    def report_load(
        self,
        produced: int | None = None,
        *,
        held: float = 0.0,
        lifetime: float | None = None,
    ) -> dict[str, Any]:
        return self._sync.report_load(produced, held=held, lifetime=lifetime)
