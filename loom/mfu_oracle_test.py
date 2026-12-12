"""Count actual matmuls on a small implementation that skips masked attention work."""

import pytest
import torch
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

from loom.flops import estimate_model_flops
from loom.models import build_model


def prefix_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *, is_causal: bool
) -> torch.Tensor:
    assert is_causal
    rows = []
    for pos in range(query.shape[-2]):
        prefix = slice(None, pos + 1)
        scores = query[:, :, pos : pos + 1] @ key[:, :, prefix].transpose(-1, -2)
        probs = torch.softmax(scores * (query.shape[-1] ** -0.5), dim=-1)
        rows.append(probs @ value[:, :, prefix])
    return torch.cat(rows, dim=-2)


@pytest.mark.parametrize("name", ["tiny-dense", "tiny-moe"])
@pytest.mark.parametrize("rank", [0, 3])
def test_useful_flops_match_profiled_autograd(
    name: str, rank: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Execute only the valid attention pairs and next-token head rows. Ordinary
    # eager SDPA or a full logits tensor may evaluate additional masked positions.
    torch.manual_seed(17)
    model = build_model(name, lora_rank=rank)
    ids = torch.randint(model.vocab_size, (2, 7))
    with torch.no_grad():
        native = model(ids)[:, :-1]
    monkeypatch.setattr(F, "scaled_dot_product_attention", prefix_attention)
    with FlopCounterMode(display=False) as counter:
        logits = model.lm_head(model.forward_hidden(ids)[:, :-1])
        loss = F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten())
        forward = counter.get_total_flops()
        loss.backward()
        backward = counter.get_total_flops() - forward
    torch.testing.assert_close(logits, native)
    estimate = estimate_model_flops(model, [ids.size(1)] * ids.size(0))
    assert estimate.forward == forward
    assert estimate.backward == backward


@pytest.mark.parametrize("name", ["gpt-oss-tiny", "deepseek-v3-tiny"])
@pytest.mark.parametrize("rank", [0, 3])
def test_hf_useful_flops_match_native_eager_trace(name: str, rank: int) -> None:
    pytest.importorskip("transformers")
    torch.manual_seed(17)
    model = build_model(name, lora_rank=rank)
    ids = torch.randint(model.vocab_size, (2, 7))
    masked_pairs = []

    def inspect_mask(
        module: torch.nn.Module,
        args: tuple[torch.Tensor, ...],
        kwargs: dict[str, object],
    ) -> None:
        mask = kwargs["attention_mask"]
        masked_pairs.append((torch.count_nonzero(mask).item(), mask.numel()))

    for layer in model.model.layers:
        layer.self_attn.register_forward_pre_hook(inspect_mask, with_kwargs=True)
    if name == "gpt-oss-tiny":
        # Exercise both sliding-window and full attention at smoke-test lengths.
        model.model.config.sliding_window = 3
        model.model.layers[0].self_attn.sliding_window = 3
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
                # Native eager forms dense attention GEMMs. Use the actual HF
                # mask passed to that layer to remove its masked pairs.
                assert (bmm * masked) % total == 0
                work -= bmm * masked // total
                accounted_bmm += bmm
        assert accounted_bmm == counts["Global"][torch.ops.aten.bmm]
        return work

    estimate = estimate_model_flops(model, [7, 7])
    assert estimate.forward == useful_work(forward_ops)
    assert estimate.total == useful_work(all_ops)
