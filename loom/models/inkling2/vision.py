"""Frozen Inkling 2 vision transformer and 2×2 patch projector."""

from __future__ import annotations

from functools import partial

import torch
from torch import Tensor
from torch.nn import functional as F

from ..vision import ImageTower, VisionCheckpoint
from .checkpoint import IMAGE_TOKEN_ID


def build_vision(checkpoint: VisionCheckpoint, device: torch.device) -> ImageTower:
    keys = (k for k in checkpoint.weight_map if k.startswith("model.visual."))
    weights = checkpoint.load(keys, device)
    project = partial(
        encode_image, checkpoint.config["vision_config"], weights, device=device
    )
    return ImageTower.from_features(IMAGE_TOKEN_ID, project)


def _patches(image: Tensor, patch: int, merge: int) -> Tensor:
    """Return the native patch grid in row-major order, with channels last."""
    channels, h, w = image.shape
    rgb = image[:3].float()
    if channels == 4:
        # The training processor composites transparency on an 8px checkerboard.
        y = torch.arange(h, device=image.device)[:, None] // 8
        x = torch.arange(w, device=image.device) // 8
        background = 204 - 51 * ((x + y) % 2)
        alpha = image[3].float() / 255
        rgb = torch.lerp(background.float(), rgb, alpha).round()
    stride = patch * merge
    rgb = F.pad(rgb, (0, -w % stride, 0, -h % stride), value=-1)
    # Preserve the BF16 rounding between the processor and the tower. Both
    # temporal frames are identical for a still, so the temporal mean is free.
    mean = rgb.new_tensor([0.48145466, 0.4578275, 0.40821073])[:, None, None]
    std = rgb.new_tensor([0.26862954, 0.2613026, 0.2757771])[:, None, None]
    x = ((rgb / 255 - mean) / std).bfloat16()
    pixels = (x * std.bfloat16() + mean.bfloat16()) * 2 - 1
    return (
        pixels.unfold(1, patch, patch).unfold(2, patch, patch).movedim(0, -1).flatten(2)
    )


def _positions(grid: Tensor, h: int, w: int) -> Tensor:
    """Separable half-pixel bilinear interpolation of the learned square grid."""

    def axis(length: int) -> Tensor:
        center = torch.arange(length, device=grid.device).float() + 0.5
        source = torch.arange(len(grid), device=grid.device).float() + 0.5
        distance = center[:, None] * (len(grid) / length) - source
        return F.normalize((1 - distance.abs()).clamp_min(0), p=1)

    return (
        torch.einsum("hi,wj,ijd->hwd", axis(h), axis(w), grid.float())
        .flatten(0, 1)
        .to(grid.dtype)
    )


def _phase(h: int, w: int, head_dim: int, device: torch.device) -> Tensor:
    """Adjacent rotary pairs encode horizontal, then vertical, one-based positions."""
    freq = 1 / (
        10000 ** (torch.arange(0, head_dim, 4, device=device).float() / head_dim)
    )
    rows = torch.arange(h * w, device=device)
    coords = torch.stack((rows % w, rows // w), dim=-1) + 1
    angles = (coords[..., None] * freq).flatten(1)
    angles = F.pad(angles, (0, 0, 1, 0))  # The class token has no rotation.
    return torch.polar(torch.ones_like(angles), angles)


def _layer(
    x: Tensor, weights: dict[str, Tensor], phase: Tensor, heads: int, eps: float
) -> Tensor:
    def linear(name: str, value: Tensor) -> Tensor:
        return F.linear(value, weights[name + ".weight"], weights[name + ".bias"])

    def norm(name: str, value: Tensor) -> Tensor:
        return F.layer_norm(
            value,
            (value.size(-1),),
            weights[name + ".weight"],
            weights[name + ".bias"],
            eps,
        )

    normalized = norm("ln_1", x)

    def project(name: str) -> Tensor:
        y = linear("self_attn." + name + "_proj", normalized)
        return y.view(1, len(y), heads, -1).transpose(1, 2)

    def rotate(y: Tensor) -> Tensor:
        z = torch.view_as_complex(y.float().unflatten(-1, (-1, 2)))
        return torch.view_as_real(z * phase).flatten(-2).to(y.dtype)

    attn = F.scaled_dot_product_attention(
        rotate(project("q")), rotate(project("k")), project("v")
    )
    x = x + weights["ls_1.gamma"] * linear(
        "self_attn.out_proj", attn.transpose(1, 2).reshape_as(x)
    )
    ff = F.gelu(linear("mlp.c_fc", norm("ln_2", x)))
    return x + weights["ls_2.gamma"] * linear("mlp.c_proj", ff)


@torch.no_grad()
def encode_image(
    config: dict, state: dict[str, Tensor], rgb: Tensor, device: torch.device
) -> Tensor:
    """Encode an RGB or RGBA image as one decoder embedding per padded 40×40 tile."""
    merge = config["adapter_merge_size"]
    patches = _patches(rgb, config["native_patch_size"], merge).to(device)
    h, w, _ = patches.shape

    def group(prefix: str) -> dict[str, Tensor]:
        prefix = "model.visual." + prefix
        return {
            k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)
        }

    heads = config["num_attention_heads"]
    eps = config["layer_norm_eps"]
    emb = group("backbone.embeddings.")
    size = config["posemb_grid_size"]
    grid = emb["position_embedding"].reshape(size, size, -1)
    # Include CLS in the patch GEMM to retain the checkpoint's BF16 rounding.
    pixels = F.pad(patches.flatten(0, 1), (0, 0, 1, 0))
    x = F.linear(pixels, emb["patch_embedding.weight"])
    x[0] = emb["class_embedding"] + emb["cls_position_embedding"]
    x[1:] += _positions(grid, h, w)
    norm = group("backbone.ln_pre.")
    x = F.layer_norm(x, (x.size(-1),), norm["weight"], norm["bias"], eps)
    phase = _phase(h, w, x.size(-1) // heads, device)
    for i in range(config["num_hidden_layers"]):
        x = _layer(x, group(f"backbone.layers.{i}."), phase, heads, eps)

    # Drop CLS and concatenate neighboring patches, top-left to bottom-right.
    tiles = x[1:].view(h // merge, merge, w // merge, merge, -1).transpose(1, 2)
    projected = F.gelu(
        F.linear(
            tiles.reshape((h * w) // merge**2, -1), state["model.visual.proj_in.weight"]
        )
    )
    return F.linear(projected, state["model.visual.proj_out.weight"])
