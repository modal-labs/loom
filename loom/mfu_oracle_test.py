"""Check useful FLOPs against the actual eager forward and backward."""

from __future__ import annotations

import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

from loom._testing import build_test_gpt_oss, small_muse_glimmer_config
from loom.flops import FlopBatch
from loom.layers.lora_config import LoRAConfig
from loom.models.muse_glimmer.model import MuseGlimmer


@pytest.mark.parametrize("architecture", ["gpt-oss", "muse-glimmer"])
@pytest.mark.parametrize(
    "config",
    [
        None,
        LoRAConfig(3),
        LoRAConfig(3, train_mlp=False, train_unembed=False),
        LoRAConfig(3, train_attn=False, train_unembed=False),
        LoRAConfig(3, train_attn=False, train_mlp=False),
    ],
    ids=["full", "all", "attention", "mlp", "head"],
)
def test_useful_flops_match_native_eager_trace(
    architecture: str, config: LoRAConfig | None
) -> None:
    torch.manual_seed(17)
    if architecture == "gpt-oss":
        model = build_test_gpt_oss(lora_adapters=[config] if config else None)
        model.model.config.sliding_window = 3
        model.model.layers[0].self_attn.sliding_window = 3
    else:
        model = MuseGlimmer(
            small_muse_glimmer_config(), device="cpu", dtype=torch.float32
        )
        if config:
            model.attach_adapters((config,))
    ids = torch.randint(model.vocab_size, (2, 7))
    # A length-7 causal mask hides 21 future pairs. A three-token window
    # masks another 1+2+3+4 pairs in the first layer.
    masked_pairs = [(31, 49), (21, 49)]
    with FlopCounterMode(display=False) as counter:
        hidden = model.forward_hidden(ids)
        loss = model.lm_head(hidden[:, :-1].contiguous()).sum()
        forward_ops = counter.get_flop_counts()
        loss.backward()
        all_ops = counter.get_flop_counts()

    def useful_work(counts: dict[str, dict[object, int]]) -> int:
        work = sum(counts["Global"].values())
        accounted_bmm = 0
        for scope, ops in counts.items():
            bmm = ops.get(torch.ops.aten.bmm, 0)
            if scope.endswith(".rotary_emb"):
                work -= bmm  # frequency generation is outside model matmul FLOPs
                accounted_bmm += bmm
            path = scope.split(".")
            if len(path) > 1 and path[-2] == "layers" and path[-1].isdigit():
                # In these eager reference blocks, projections, routers and
                # experts use mm/addmm. Only attention contractions use bmm.
                idx = int(path[-1])
                masked, total = masked_pairs[idx]
                # Remove masked pairs from the dense reference GEMMs.
                assert (bmm * masked) % total == 0
                work -= bmm * masked // total
                accounted_bmm += bmm
        assert accounted_bmm == counts["Global"][torch.ops.aten.bmm]
        return work

    estimate = model.flop_count(FlopBatch(lengths=(7, 7), lora=config))
    assert estimate.forward == useful_work(forward_ops)
    assert estimate.total == useful_work(all_ops)
    inference = model.flop_count(
        FlopBatch(lengths=(7, 7), lora=config, forward_only=True)
    )
    assert inference.forward == inference.total == estimate.forward
