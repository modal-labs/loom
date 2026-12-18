"""Frozen Pixtral tower, including the channel-major patch merger."""

from __future__ import annotations

import json
from math import ceil

import torch
from torch import Tensor
from torch.nn import functional as F

from loom.multimodal import ImageFeatures

from ..vision import ExpandPlaceholder, ImageTower, VisionCheckpoint


def _area(x: Tensor, size: int) -> Tensor:
    """Resample the last axis by integrating fractional source-pixel coverage."""
    width = x.size(-1)
    if width == size:
        return x
    edges = torch.linspace(0, width, size + 1, dtype=torch.float64)
    left = edges.long().clamp_max(width - 1)
    prefix = F.pad(x.cumsum(-1, dtype=torch.float64), (1, 0))
    integral = prefix[..., left] + (edges - left) * x[..., left]
    return (integral.diff() * (size / width)).float()


def _area_linear(x: Tensor, size: int) -> Tensor:
    """OpenCV's INTER_AREA uses two neighbors on both axes if either grows."""
    width = x.size(-1)
    if width == size:
        return x
    scale = size / width
    dst = torch.arange(size, dtype=torch.float64)
    left = (dst * (1 / scale)).long()
    alpha = (dst + 1 - (left + 1).double() * scale).clamp_min(0).float().frac()
    return (1 - alpha) * x[..., left] + alpha * x[..., (left + 1).clamp_max(width - 1)]


def _pixels(rgb: Tensor, stride: int, limit: int) -> Tensor:
    _, h, w = rgb.shape
    # Match Tekken's division order at half-pixel boundaries. A one-pixel
    # rounding difference can add a whole row or column of image tokens.
    ratio = max(1.0, h / limit, w / limit)
    height, width = (stride * ceil(max(1, round(d / ratio)) / stride) for d in (h, w))
    x = rgb[:3].float()
    if rgb.size(0) == 4:
        x = (255 + (x - 255) * (rgb[3].float() / 255)).round()
    resize = _area_linear if height > h or width > w else _area
    x = resize(resize(x, width).mT, height).mT
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073])[:, None, None]
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711])[:, None, None]
    return (x / 255 - mean) / std


def _rotary(
    rows: int, cols: int, dim: int, theta: float, device: torch.device
) -> Tensor:
    pos = torch.arange(rows * cols, device=device)[:, None]
    freq = theta ** (-torch.arange(0, dim, 2, device=device).float() / dim)
    phase = torch.cat(((pos // cols) * freq[::2], (pos % cols) * freq[1::2]), -1)
    return torch.polar(torch.ones_like(phase), phase)


def build_vision(checkpoint: VisionCheckpoint, device: torch.device) -> ImageTower:
    c = json.loads(checkpoint.path("params.json").read_text())["vision_encoder"]
    token = c["image_token_id"]
    patch, merge = c["patch_size"], c["spatial_merge_size"]
    weights = checkpoint.load(
        (
            key
            for key in checkpoint.weight_map
            if key.startswith(
                (
                    "vision_encoder.",
                    "patch_merger.",
                    "pre_mm_projector_norm.",
                    "vision_language_adapter.",
                )
            )
        ),
        device,
    )

    def norm(x: Tensor, name: str) -> Tensor:
        weight = weights[name + ".weight"]
        return F.rms_norm(x, weight.shape, weight, 1e-5)

    def project(x: Tensor, name: str) -> Tensor:
        return F.linear(x, weights[name + ".weight"])

    def encode(rgb: Tensor, expand: ExpandPlaceholder) -> tuple[Tensor, ImageFeatures]:
        kernel = weights["vision_encoder.patch_conv.weight"]
        pixels = _pixels(rgb, patch * merge, c["max_image_size"]).to(kernel)
        grid = F.conv2d(pixels, kernel, stride=patch)
        channels, rows, cols = grid.shape
        x = norm(grid.flatten(1).T.contiguous(), "vision_encoder.ln_pre")
        heads = c["num_attention_heads"]
        dim = channels // heads
        rotation = _rotary(rows, cols, dim, c["rope_theta"], device)

        def rotate(x: Tensor) -> Tensor:
            pairs = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
            return torch.view_as_real(pairs * rotation).flatten(-2).to(x.dtype)

        for layer in range(c["num_hidden_layers"]):
            prefix = f"vision_encoder.transformer.layers.{layer}."
            a = norm(x, prefix + "attention_norm")
            q, k, v = (
                project(a, prefix + "attention.w" + name)
                .view(1, -1, heads, dim)
                .transpose(1, 2)
                for name in "qkv"
            )
            attn = F.scaled_dot_product_attention(rotate(q), rotate(k), v)
            x = x + project(attn[0].transpose(0, 1).flatten(1), prefix + "attention.wo")
            y = norm(x, prefix + "ffn_norm")
            ffn = prefix + "feed_forward."
            up = F.silu(project(y, ffn + "w1")) * project(y, ffn + "w3")
            x = x + project(up, ffn + "w2")

        x = norm(x, "pre_mm_projector_norm").T.reshape(channels, rows, cols)
        merged = F.unfold(x, kernel_size=merge, stride=merge).T
        y = project(merged, "patch_merger.merging_layer")
        y = F.gelu(project(y, "vision_language_adapter.w_in"), approximate="tanh")
        features = project(y, "vision_language_adapter.w_out")

        # Every row ends in a text delimiter, including the final image end.
        ids = expand(len(features) + rows // merge)
        separators = (
            (ids == token).nonzero().flatten()[cols // merge :: cols // merge + 1]
        )
        ids[separators] = c["image_break_token_id"]
        ids[separators[-1]] = c["image_end_token_id"]
        return ids, ImageFeatures.from_tokens(ids, features, token)

    return ImageTower(token, encode)
