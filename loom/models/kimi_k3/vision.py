"""Frozen MoonViT for Kimi K2.6, K3 and K3.1 still images."""

from __future__ import annotations

import json
import math

import torch
from torch import Tensor
from torch.nn import functional as F

from ..vision import ImageTower, VisionCheckpoint


def build_vision(checkpoint: VisionCheckpoint, device: torch.device) -> ImageTower:
    return ImageTower.from_features(
        checkpoint.config["media_placeholder_token_id"], MoonViT(checkpoint, device)
    )


def _preprocess(rgb: Tensor, config: dict) -> Tensor:
    """Fit the patch budget, then pad on the bottom and right to whole merge groups."""
    _, h, w = rgb.shape
    p = config["patch_size"]
    side = p * config["patch_limit_on_one_side"]
    patches = max(1, w // p) * max(1, h // p)
    scale = min(1.0, side / max(w, h), math.sqrt(config["in_patch_limit"] / patches))
    bg = config.get("transparent_bg_config") if rgb.size(0) == 4 else None
    if scale < 1:
        h, w = max(1, int(h * scale)), max(1, int(w * scale))
        if bg:
            # Premultiply before filtering so hidden colors cannot bleed into edges.
            rgb = rgb.clone()
            rgb[:3] = (rgb[:3].float() * rgb[3] / 255).round().byte()
        rgb = F.interpolate(rgb[None], (h, w), mode="bicubic", antialias=True)[0]
        if bg:
            rgb[:3] = (
                (rgb[:3].float() * 255 / rgb[3].clamp_min(1)).clamp_max(255).byte()
            )

    # K3 composites transparent pixels on a checkerboard. K2 ignores alpha.
    if bg:
        size = bg["chessboard_square_size"]
        cells = torch.arange(h)[:, None] // size + torch.arange(w) // size
        colors = torch.where(
            cells % 2 == 0, bg["chessboard_white_value"], bg["chessboard_gray_value"]
        )
        alpha = rgb[3].float() / 255
        rgb = (alpha * rgb[:3] + (1 - alpha) * colors).byte()

    stride = p * config["merge_kernel_size"]
    pixels = F.pad(rgb[:3], (0, -w % stride, 0, -h % stride))
    mean = torch.tensor(config["image_mean"])[:, None, None]
    std = torch.tensor(config["image_std"])[:, None, None]
    return (pixels.float() / 255 - mean) / std


def _rotary(rows: int, cols: int, dim: int, device: torch.device) -> Tensor:
    # Each frequency rotates one adjacent pair for x, then another for y.
    i = torch.arange(rows * cols, device=device)
    xy = torch.stack((i % cols, i // cols), dim=-1)
    freq = 10000 ** (-torch.arange(0, dim, 4, device=device).float() / dim)
    phase = (xy[:, None, :] * freq[:, None]).flatten(1)
    return torch.polar(torch.ones_like(phase), phase)


class MoonViT:
    """A reusable inference-only tower with fused QKV in native checkpoint order."""

    def __init__(self, checkpoint: VisionCheckpoint, device: torch.device) -> None:
        self.config = checkpoint.config["vision_config"]
        self.processor = json.loads(
            checkpoint.path("preprocessor_config.json").read_text()
        )["media_proc_cfg"]
        self.v2 = self.config["mm_projector_type"] == "patchmergerv2"
        keys = (
            k
            for k in checkpoint.weight_map
            if k.startswith(("vision_tower.", "mm_projector."))
        )
        self.weights = checkpoint.load(keys, device)

    def _linear(self, x: Tensor, name: str) -> Tensor:
        bias = None if self.v2 else self.weights[name + ".bias"]
        return F.linear(x, self.weights[name + ".weight"], bias)

    def _norm(self, x: Tensor, name: str) -> Tensor:
        weight = self.weights[name + ".weight"]
        if self.v2:
            return F.rms_norm(x, weight.shape, weight)
        return F.layer_norm(x, weight.shape, weight, self.weights[name + ".bias"])

    @torch.no_grad()
    def __call__(self, rgb: Tensor) -> Tensor:
        c = self.config
        patch = "vision_tower.patch_embed."
        kernel = self.weights[patch + "proj.weight"]
        pixels = _preprocess(rgb, self.processor).to(kernel)
        x = F.conv2d(
            pixels,
            kernel,
            self.weights.get(patch + "proj.bias"),
            stride=c["patch_size"],
        )
        _, rows, cols = x.shape
        position = self.weights[patch + "pos_emb.weight"].permute(2, 0, 1)
        position = F.interpolate(
            position[None],
            (rows, cols),
            mode=c.get("pos_emb_interpolation_mode", "bicubic"),
        )[0]
        x = (x + position).flatten(1).T.contiguous()

        heads = c["vt_num_attention_heads"]
        dim = c.get("qkv_hidden_size", c["vt_hidden_size"]) // heads
        rotation = _rotary(rows, cols, dim, x.device)

        def rotate(x: Tensor) -> Tensor:
            pairs = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
            return torch.view_as_real(pairs * rotation).flatten(-2).to(x.dtype)

        for layer in range(c["vt_num_hidden_layers"]):
            block = f"vision_tower.encoder.blocks.{layer}."
            qkv = self._linear(self._norm(x, block + "norm0"), block + "wqkv")
            q, k, v = qkv.view(1, len(x), 3, heads, dim).transpose(1, 3).unbind(2)
            out = F.scaled_dot_product_attention(rotate(q), rotate(k), v)
            x = x + self._linear(out[0].transpose(0, 1).flatten(1), block + "wo")
            up = self._linear(self._norm(x, block + "norm1"), block + "mlp.fc0")
            x = x + self._linear(F.gelu(up, approximate="tanh"), block + "mlp.fc1")

        x = self._norm(x, "vision_tower.encoder.final_layernorm")
        # K2 normalizes each patch before merging. K3 normalizes projected rows.
        if not self.v2:
            x = self._norm(x, "mm_projector.pre_norm")
        h, w = c["merge_kernel_size"]
        x = x.view(rows // h, h, cols // w, w, -1).transpose(1, 2)
        x = self._linear(x.reshape(-1, h * w * x.size(-1)), "mm_projector.proj.0")
        x = self._linear(F.gelu(x), "mm_projector.proj.2")
        if self.v2:
            x = F.rms_norm(
                x,
                (x.size(-1),),
                self.weights["mm_projector.post_norm.weight"],
                c["projector_ln_eps"],
            )
        return x
