"""Unit tests for loom.stitch (LoomGpuDeltaSync, LoomLoraSync, LoomMultiLoraSync)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from loom.export_test import _ToyMoEModel
from loom.layers.linear import attach_configured_lora
from loom.layers.lora_config import LoRAConfig
from loom.stitch import LoomLoraSync, LoomMultiLoraSync


def _start_mock_control(handler_fn: Any) -> tuple[ThreadingHTTPServer, str]:
    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self._handle("GET")

        def do_POST(self) -> None:
            self._handle("POST")

        def _handle(self, method: str) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else b""
            body = json.loads(raw) if raw else None
            status, payload = handler_fn(method, self.path, body)
            encoded = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_port}"


def test_loom_lora_and_multi_lora_sync_roundtrip(tmp_path: Path) -> None:
    pytest.importorskip("stitch")

    cfg0 = LoRAConfig(rank=4, alpha=8, train_attn=True, train_mlp=True)
    cfg1 = LoRAConfig(rank=4, alpha=16, train_attn=True, train_mlp=True)
    model = _ToyMoEModel(
        num_layers=2, hidden=16, inter=8, experts=4, expert_range=(0, 4)
    )
    attach_configured_lora(model, (cfg0, cfg1), expert_bank=True)
    for layer in model.toy_layers:
        layer.mlp.experts.attach_lora(
            (cfg0.rank, cfg1.rank), scales=(cfg0.scale, cfg1.scale)
        )
    model.lora_adapters = (cfg0, cfg1)

    events: list[tuple[str, str, dict[str, Any] | None]] = []

    def handler(
        method: str, path: str, body: dict[str, Any] | None
    ) -> tuple[int, dict[str, Any]]:
        events.append((method, path, body))
        if path == "/info":
            return 200, {
                "inference_url": "https://pool.modal.run",
                "capabilities": {"lora": True, "adapters": True},
            }
        if path == "/start":
            return 200, {"start_id": "sid-1", "inference_url": "https://pool.modal.run"}
        if path == "/versions":
            assert body is not None
            return 200, {"version": body["version"], "engines": {}}
        if path == "/adapters":
            assert body is not None
            return 200, {"seq": len(events), **body}
        return 404, {"detail": "not found"}

    server, url = _start_mock_control(handler)
    try:
        # 1. Single-LoRA via LoomLoraSync
        lora_dir = tmp_path / "lora_versions"
        lora_sync = LoomLoraSync(
            model,
            control_url=url,
            versions_dir=lora_dir,
            upload_mode="none",
            codec="safetensors",
        )
        assert lora_sync.start() == "https://pool.modal.run"
        sess = lora_sync.publish(1, slot=0)
        assert sess.publication == {
            "kind": "lora",
            "lora_name": "stitch_lora",
            "path": "v000001",
        }
        assert (lora_dir / "v000001" / "adapter_model.safetensors").is_file()
        cfg_json = json.loads(
            (lora_dir / "v000001" / "adapter_config.json").read_text()
        )
        assert cfg_json["r"] == 4 and cfg_json["lora_alpha"] == 4
        assert "self_attn.gate_proj" in cfg_json["target_modules"]
        assert "experts.gate_proj" in cfg_json["target_modules"]

        # 2. Multi-LoRA via LoomMultiLoraSync
        adapters_dir = tmp_path / "adapters"
        ml_sync = LoomMultiLoraSync(
            model,
            control_url=url,
            adapters_dir=adapters_dir,
            upload_mode="none",
            codec="safetensors",
        )
        assert ml_sync.start() == "https://pool.modal.run"
        s0 = ml_sync.publish_adapter(
            "tenant-0", 1, slot=0, lora_name="tenant-0@@inflight"
        )
        s1 = ml_sync.publish_adapter(
            "tenant-1", 1, slot=1, lora_name="tenant-1@@inflight"
        )
        assert (
            s0.publication is not None
            and s0.publication["lora_name"] == "tenant-0@@inflight"
        )
        assert (
            s1.publication is not None
            and s1.publication["lora_name"] == "tenant-1@@inflight"
        )
        ml_sync.withdraw_adapter("tenant-0", lora_name="tenant-0@@inflight")
        assert events[-1][2] is not None and events[-1][2]["withdrawn"] is True
    finally:
        server.shutdown()
        server.server_close()
