"""Image placement across document boundaries and the two decoder token orders."""

from __future__ import annotations

from dataclasses import replace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.distributed as dist

from .batch_order import order_adapter_microbatches
from .engine import Microbatch, PackedDocuments, _validate_inputs, prepare_microbatch
from .multimodal import ImageFeatures


def test_image_follows_document_across_sort_padding_and_cp() -> None:
    # The text document sorts first and grows from three to four tokens.
    # The image then straddles the boundary between two contiguous CP shards.
    image = ImageFeatures(
        features=torch.arange(12).float().reshape(6, 2),
        indices=torch.arange(1, 7),
        position_ids=torch.tensor(
            [
                [0, 1, 1, 1, 1, 1, 1, 4, 5],
                [0, 1, 1, 1, 2, 2, 2, 4, 5],
                [0, 1, 2, 3, 1, 2, 3, 4, 5],
            ]
        ),
    )
    batch = Microbatch(
        torch.tensor([[1, *([10] * 6), 2, 3, 4, 5, 6]]),
        packed=PackedDocuments.from_lengths((9, 3), "cpu"),
        adapter_slots=torch.tensor([1, 0]),
        images=(image, None),
    )
    (sorted_batch,), order = order_adapter_microbatches([batch], cp_alignment=4)
    assert order == [(1, 0)]
    group = MagicMock(spec=dist.ProcessGroup)
    counts = []
    for rank in range(2):
        with (
            patch.object(dist, "get_world_size", return_value=2),
            patch.object(dist, "get_rank", return_value=rank),
        ):
            local = prepare_microbatch(sorted_batch, group)
        data = local["images"]
        # Each rank embeds half the image, but full attention on rank 0 sees
        # the first and last three positions of the padded 12-token document.
        embeddings = torch.zeros(1, 8, 2)
        expected_rows = torch.zeros(1, 16, 2)
        expected_rows[0, 5:11] = image.features
        torch.testing.assert_close(
            data.inject(embeddings.clone()), expected_rows.chunk(2, 1)[rank]
        )
        columns = torch.tensor(
            [0, 3, 4, 5, 6, 13, 14, 15] if rank == 0 else [1, 2, 7, 8, 9, 10, 11, 12]
        )
        torch.testing.assert_close(
            data.inject(embeddings, zigzag=True), expected_rows[:, columns]
        )
        expected = torch.nn.functional.pad(image.position_ids, (0, 3)).chunk(4, dim=-1)
        torch.testing.assert_close(
            data.rotary_positions()[:, 0, 2:],
            torch.cat((expected[rank], expected[3 - rank]), dim=-1),
        )
        counts.append(int(local["target_mask"].sum()))
    assert sum(counts) == 4

    with pytest.raises(ValueError, match="within one document"):
        replace(batch, images=(replace(image, indices=image.indices + 3), None))
    model = MagicMock(spec=torch.nn.Module)
    model.lora_adapters = (object(), object())
    with pytest.raises(ValueError, match="Image features"):
        _validate_inputs(model, [batch], None)
    model.image_feature_width = 2
    model.image_token_id = 10
    _validate_inputs(model, [batch], None)
    with pytest.raises(ValueError, match="Image features"):
        _validate_inputs(
            model, [replace(batch, input_ids=batch.input_ids.clamp_max(9))], None
        )
