import subprocess
import sys
from pathlib import Path

import pytest

from loom.presets import get_preset


def test_preset_lookup_without_training_dependencies() -> None:
    script = """
from loom.models import PRESETS
from loom.presets import get_preset

for name, preset in PRESETS.items():
    assert get_preset(name) is get_preset(preset.checkpoint) is preset
    assert preset.name == name
    assert preset.max_context_length > 0
    assert preset.num_experts >= 0
"""
    subprocess.run(
        [sys.executable, "-ES", "-c", script],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )


def test_checkpoint_lookup() -> None:
    preset = get_preset("openai/gpt-oss-120b")
    assert preset.name == "gpt-oss-120b"
    assert preset.max_context_length == 131072
    assert preset.num_experts == 128
    assert get_preset("qwen3-4b").num_experts == 0
    with pytest.raises(ValueError, match="other/gpt-oss-120b"):
        get_preset("other/gpt-oss-120b")
