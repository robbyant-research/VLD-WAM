# SPDX-License-Identifier: Apache-2.0
"""Minimal LingBot-Vision ViT inference backbone.

Derived from Robbyant/lingbot-vision commit
151e46321bae4399f8568829f190c7bdec216b49 under Apache-2.0.
"""

import math
from functools import partial

import torch
import torch.nn.functional as F
from torch import nn


class PatchEmbed(nn.Module):
    def __init__(self, img_size, patch_size, embed_dim):
        super().__init__()
        self.img_size = (img_size, img_size)
        self.patch_size = (patch_size, patch_size)
        self.in_chans = 3
        self.proj = nn.Conv2d(3, embed_dim, patch_size, stride=patch_size)
        self.norm = nn.Identity()

    def forward(self, x):
        return self.proj(x).permute(0, 2, 3, 1)

    def reset_parameters(self):
        k = 1 / (self.in_chans * self.patch_size[0] ** 2)
        nn.init.uniform_(self.proj.weight, -math.sqrt(k), math.sqrt(k))
        nn.init.uniform_(self.proj.bias, -math.sqrt(k), math.sqrt(k))


class LayerScale(nn.Module):
    def __init__(self, dim, value):
        super().__init__()
        self.gamma = nn.Parameter(torch.empty(dim))
        self.init_values = value

    def reset_parameters(self):
        nn.init.constant_(self.gamma, self.init_values)

    def forward(self, x):
        return x * self.gamma


class Mlp(nn.Module):
    def __init__(self, dim, hidden_dim, bias):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim, bias=bias)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim, bias=bias)
        self.drop = nn.Dropout(0)

    def forward(self, x):
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class SwiGLUFFN(nn.Module):
    def __init__(self, dim, hidden_dim, bias):
        super().__init__()
        width = int(hidden_dim * 2 / 3)
        width += -width % 8
        self.w1 = nn.Linear(dim, width, bias=bias)
        self.w2 = nn.Linear(dim, width, bias=bias)
        self.w3 = nn.Linear(width, dim, bias=bias)

    def forward(self, x):
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class RopePositionEmbedding(nn.Module):
    def __init__(self, embed_dim, num_heads, base=100.0):
        super().__init__()
        self.base = base
        self.head_dim = embed_dim // num_heads
        self.dtype = torch.float32
        self.register_buffer(
            "periods",
            torch.empty(self.head_dim // 4, dtype=self.dtype),
            persistent=True,
        )
        self._init_weights()

    def _init_weights(self):
        indices = torch.arange(self.head_dim // 4, dtype=self.dtype)
        self.periods.data = self.base ** (2 * indices / (self.head_dim // 2))

    def forward(self, height, width):
        kwargs = {"device": self.periods.device, "dtype": self.dtype}
        y = torch.arange(0.5, height, **kwargs) / height
        x = torch.arange(0.5, width, **kwargs) / width
        coords = torch.stack(torch.meshgrid(y, x, indexing="ij"), dim=-1)
        coords = 2 * coords.flatten(0, 1) - 1
        angles = 2 * math.pi * coords[:, :, None] / self.periods[None, None]
        angles = angles.flatten(1).tile(2)
        return angles.sin(), angles.cos()


def _rotate_half(x):
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


class MaskedQKV(nn.Linear):
    def __init__(self, dim, bias):
        super().__init__(dim, dim * 3, bias=bias)
        if self.bias is not None:
            self.register_buffer("bias_mask", torch.empty_like(self.bias))

    def forward(self, x):
        bias = None
        if self.bias is not None:
            bias = self.bias * self.bias_mask.to(self.bias.dtype)
        return F.linear(x, self.weight, bias)


class SelfAttention(nn.Module):
    def __init__(self, dim, num_heads, qkv_bias, proj_bias):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = MaskedQKV(dim, qkv_bias)
        self.attn_drop = nn.Dropout(0)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(0)

    @staticmethod
    def _rope(x, sin, cos):
        dtype = x.dtype
        x = x.to(sin.dtype)
        return (x * cos + _rotate_half(x) * sin).to(dtype)

    def forward(self, x, rope):
        batch, tokens, dim = x.shape
        qkv = self.qkv(x).reshape(
            batch, tokens, 3, self.num_heads, dim // self.num_heads
        )
        query, key, value = torch.unbind(qkv, 2)
        query, key, value = [item.transpose(1, 2) for item in (query, key, value)]
        sin, cos = rope
        prefix = tokens - sin.shape[0]
        sin = sin[None, None]
        cos = cos[None, None]
        query = torch.cat(
            (query[:, :, :prefix], self._rope(query[:, :, prefix:], sin, cos)),
            dim=2,
        )
        key = torch.cat(
            (key[:, :, :prefix], self._rope(key[:, :, prefix:], sin, cos)),
            dim=2,
        )
        output = F.scaled_dot_product_attention(query, key, value)
        output = output.transpose(1, 2).reshape(batch, tokens, dim)
        return self.proj_drop(self.proj(output))


class Block(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        qkv_bias,
        proj_bias,
        ffn_bias,
        ffn_kind,
        layer_scale,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-5)
        self.attn = SelfAttention(dim, num_heads, qkv_bias, proj_bias)
        self.ls1 = LayerScale(dim, layer_scale)
        self.norm2 = nn.LayerNorm(dim, eps=1e-5)
        hidden_dim = dim * 4
        ffn = Mlp if ffn_kind == "mlp" else SwiGLUFFN
        self.mlp = ffn(dim, hidden_dim, ffn_bias)
        self.ls2 = LayerScale(dim, layer_scale)

    def forward(self, x, rope):
        x = x + self.ls1(self.attn(self.norm1(x), rope))
        return x + self.ls2(self.mlp(self.norm2(x)))


class LingBotVisionTransformer(nn.Module):
    def __init__(
        self,
        img_size,
        patch_size,
        embed_dim,
        depth,
        num_heads,
        qkv_bias,
        proj_bias,
        ffn_bias,
        ffn_layer,
        layerscale_init,
        n_storage_tokens,
        **_,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.n_blocks = depth
        self.patch_size = patch_size
        self.n_storage_tokens = n_storage_tokens
        self.patch_embed = PatchEmbed(img_size, patch_size, embed_dim)
        self.cls_token = nn.Parameter(torch.empty(1, 1, embed_dim))
        self.storage_tokens = nn.Parameter(torch.empty(1, n_storage_tokens, embed_dim))
        self.rope_embed = RopePositionEmbedding(embed_dim, num_heads)
        self.blocks = nn.ModuleList(
            [
                Block(
                    embed_dim,
                    num_heads,
                    qkv_bias,
                    proj_bias,
                    ffn_bias,
                    ffn_layer,
                    layerscale_init,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim, eps=1e-5)
        self.head = nn.Identity()
        self.mask_token = nn.Parameter(torch.empty(1, embed_dim))

    def init_weights(self):
        self.rope_embed._init_weights()
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.storage_tokens, std=0.02)
        nn.init.zeros_(self.mask_token)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            if isinstance(module, MaskedQKV) and module.bias is not None:
                module.bias_mask.fill_(1)
                width = module.out_features // 3
                module.bias_mask[width : 2 * width].fill_(0)
            if isinstance(module, LayerScale):
                module.reset_parameters()
        self.patch_embed.reset_parameters()

    def forward(self, pixels, is_training=False):
        patches = self.patch_embed(pixels)
        batch, height, width, _ = patches.shape
        patches = patches.flatten(1, 2)
        cls = self.cls_token + 0 * self.mask_token
        tokens = torch.cat(
            (
                cls.expand(batch, -1, -1),
                self.storage_tokens.expand(batch, -1, -1),
                patches,
            ),
            dim=1,
        )
        rope = self.rope_embed(height, width)
        for block in self.blocks:
            tokens = block(tokens, rope)
        normalized = self.norm(tokens)
        output = {
            "x_norm_clstoken": normalized[:, 0],
            "x_storage_tokens": normalized[:, 1 : 1 + self.n_storage_tokens],
            "x_norm_patchtokens": normalized[:, 1 + self.n_storage_tokens :],
        }
        return output if is_training else self.head(output["x_norm_clstoken"])


def _builder(embed_dim, depth, num_heads):
    return partial(
        LingBotVisionTransformer,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
    )


vit_small = _builder(384, 12, 6)
vit_base = _builder(768, 12, 12)
vit_large = _builder(1024, 24, 16)
vit_giant2 = _builder(1536, 40, 24)
