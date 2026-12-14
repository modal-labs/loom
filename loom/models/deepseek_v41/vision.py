"""DeepSeek V4.1 still-image encoder, including the learned row delimiters."""

from __future__ import annotations

import math
from functools import partial

import torch
from torch import Tensor
from torch.nn import functional as F

from ..vision import ImageTower, VisionCheckpoint


def build_vision(checkpoint: VisionCheckpoint, device: torch.device) -> ImageTower:
    keys = (
        k
        for k in checkpoint.weight_map
        if k.startswith(("vision.", "aligner.", "image_"))
    )
    weights = checkpoint.load(keys, device)
    project = partial(
        encode_image, checkpoint.config["vision_config"], weights, device=device
    )
    return ImageTower.from_features(checkpoint.config["image_token_id"], project)


def _grid(height: int, width: int, config: dict) -> tuple[int, int]:
    """Fit the patch grid under the language token budget, counting delimiters."""
    patch, merge = config["patch_size"], config["downsample_ratio"]
    budget = config["max_image_tokens"] - 2  # Reserve start and end rows.
    up = max(1.0, math.sqrt(config["min_pixels"] / (height * width)))
    h, w = int(height * up), int(width * up)
    rows, cols = math.ceil(h / patch), math.ceil(w / patch)
    if math.ceil(rows / merge) * (math.ceil(cols / merge) + 1) <= budget:
        return rows, cols

    # Each row ends in a newline. Solve (h/w) * columns * (columns + 1) <= budget.
    aspect = h / w
    columns = math.sqrt(budget / aspect + 0.25) - 0.5
    if columns < 1:
        return (budget // 2) * merge, merge
    if columns * aspect < 1:
        return merge, (budget - 1) * merge
    stride = patch * merge
    ratio = min(int(columns) * stride / w, int(columns * aspect) * stride / h)
    return int(h * ratio / patch), int(w * ratio / patch)


def _patches(rgb: Tensor, config: dict) -> Tensor:
    """Aspect-preserving bicubic resize and gray padding, then channel-first patches."""
    h, w = rgb.shape[-2:]
    patch = config["patch_size"]
    rows, cols = _grid(h, w, config)
    height, width = rows * patch, cols * patch
    ratio = min(height / h, width / w)
    size = (max(1, round(h * ratio)), max(1, round(w * ratio)))
    scaled = F.interpolate(rgb[None, :3], size, mode="bicubic", antialias=True)[0]
    dy, dx = height - size[0], width - size[1]
    top, left = round(dy / 2), round(dx / 2)
    pixels = F.pad(scaled, (left, dx - left, top, dy - top), value=127)
    return F.pixel_unshuffle(pixels.float() / 127.5 - 1, patch).movedim(0, -1)


def _rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    real, imag = x.float().chunk(2, dim=-1)
    return torch.cat((real * cos - imag * sin, imag * cos + real * sin), -1).to(x.dtype)


@torch.no_grad()
def encode_image(
    config: dict, weights: dict[str, Tensor], rgb: Tensor, device: torch.device
) -> Tensor:
    """Return the decoder rows for a complete <｜deepseek_image｜> span."""
    patches = _patches(rgb[:3], config)
    h, w, _ = patches.shape

    def linear(x: Tensor, name: str) -> Tensor:
        return F.linear(x, weights[name + ".weight"], weights.get(name + ".bias"))

    def norm(x: Tensor, name: str) -> Tensor:
        return F.rms_norm(
            x.float(), (x.size(-1),), weights[name + ".weight"].float(), eps=1e-6
        ).to(x.dtype)

    x = linear(
        patches.flatten(0, 1).to(device=device, dtype=torch.bfloat16),
        "vision.patch_embed.proj",
    )
    heads = config["num_attention_heads"]
    dim = x.size(-1) // heads
    freq = 1 / (
        config["rope_theta"] ** (torch.arange(0, dim, 4, device=device).float() / dim)
    )
    index = torch.arange(h * w, device=device)
    coords = torch.stack((index // w, index % w), dim=1)
    angle = (coords[..., None] * freq).flatten(1)
    cos, sin = angle.cos(), angle.sin()
    for i in range(config["num_hidden_layers"]):
        block = f"vision.blocks.{i}."
        qkv = linear(norm(x, block + "norm1"), block + "attn.wqkv")
        q, k, v = qkv.view(1, h * w, 3, heads, dim).transpose(1, 3).unbind(2)
        attn = F.scaled_dot_product_attention(
            _rotate(q, cos, sin), _rotate(k, cos, sin), v
        )
        x = x + linear(attn.transpose(1, 2).reshape_as(x), block + "attn.wo")
        gate, up = linear(norm(x, block + "norm2"), block + "mlp.w1").chunk(2, -1)
        x = x + linear(F.silu(gate) * up, block + "mlp.w2")

    # The aligner sees each channel's 3×3 neighborhood in raster order.
    merge = config["downsample_ratio"]
    grid = norm(x, "vision.norm").T.reshape(-1, h, w)
    padded = F.pad(grid, (0, -w % merge, 0, -h % merge))
    tiles = F.pixel_unshuffle(padded, merge).flatten(1).T
    rows = linear(F.gelu(linear(tiles, "aligner.w1")), "aligner.w2")
    rows = rows.view(math.ceil(h / merge), math.ceil(w / merge), -1)
    newline = weights["image_newline"].expand(len(rows), 1, -1)
    body = torch.cat((rows, newline), 1).flatten(0, 1)
    return torch.cat((weights["image_start"][None], body, weights["image_end"][None]))
