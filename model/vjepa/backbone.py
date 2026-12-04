# Adapted from facebookresearch/vjepa2, commit
# 204698b45b3712590f06245fbfba32d3be539812, app/vjepa_2_1/models/.
# Frozen ViT-L video path only; original parameter names are preserved.
# RoPE Q/K are cast back to V dtype for BF16 inference without autocast.
#
# MIT License
#
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""V-JEPA 2.1 ViT-L encoder, restricted to frozen video feature extraction."""

import torch
from torch import nn
from torch.nn import functional as F


def _rotate(x, positions):
    width = x.shape[-1]
    omega = torch.arange(width // 2, dtype=x.dtype, device=x.device)
    omega = 1.0 / 10000 ** (omega / (width / 2.0))
    angles = torch.einsum("n,f->nf", positions, omega)
    sin = angles.sin().repeat_interleave(2, dim=-1)
    cos = angles.cos().repeat_interleave(2, dim=-1)
    first, second = x.unflatten(-1, (-1, 2)).unbind(dim=-1)
    rotated = torch.stack((-second, first), dim=-1).flatten(-2)
    return x * cos + rotated * sin


class RoPEAttention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.axis_dim = 2 * ((dim // num_heads // 3) // 2)

    def forward(self, x, positions):
        batch, tokens, width = x.shape
        q, k, v = (
            self.qkv(x).unflatten(-1, (3, self.num_heads, -1)).permute(2, 0, 3, 1, 4)
        )

        def rotate_axes(tensor):
            axis = self.axis_dim
            parts = [
                _rotate(tensor[..., i * axis : (i + 1) * axis], pos)
                for i, pos in enumerate(positions)
            ]
            parts.append(tensor[..., 3 * axis :])
            return torch.cat(parts, dim=-1).to(v.dtype)

        output = F.scaled_dot_product_attention(
            rotate_axes(q),
            rotate_axes(k),
            v,
            dropout_p=0.0,
            is_causal=False,
        )
        return self.proj(output.transpose(1, 2).reshape(batch, tokens, width))


class MLP(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio, norm_eps):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=norm_eps)
        self.attn = RoPEAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, eps=norm_eps)
        self.mlp = MLP(dim, int(dim * mlp_ratio))

    def forward(self, x, positions):
        x = x + self.attn(self.norm1(x), positions)
        return x + self.mlp(self.norm2(x))


class PatchEmbed3D(nn.Module):
    def __init__(self, embed_dim, tubelet_size):
        super().__init__()
        kernel = (tubelet_size, 16, 16)
        self.proj = nn.Conv3d(3, embed_dim, kernel_size=kernel, stride=kernel)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class VisionTransformer(nn.Module):
    """Normalized final-layer [B,T/2*H/16*W/16,D] video tokens.

    Defaults match official ViT-L. Image tokenizer and intermediate norms are
    retained solely to load the complete official encoder state strictly.
    """

    def __init__(
        self, embed_dim=1024, depth=24, num_heads=16, mlp_ratio=4, norm_eps=1e-6
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_embed = PatchEmbed3D(embed_dim, 2)
        self.patch_embed_img = PatchEmbed3D(embed_dim, 1)
        self.blocks = nn.ModuleList(
            [Block(embed_dim, num_heads, mlp_ratio, norm_eps) for _ in range(depth)]
        )
        self.norms_block = nn.ModuleList(
            [nn.LayerNorm(embed_dim, eps=norm_eps) for _ in range(4)]
        )
        self.img_mod_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.video_mod_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))

    def forward(self, x):
        # Input validation belongs to VJepa21Teacher. Time/row/column order.
        _, _, frames, height, width = x.shape
        time, rows, columns = frames // 2, height // 16, width // 16
        ids = torch.arange(time * rows * columns, device=x.device)
        frame_ids = ids // (rows * columns)
        spatial_ids = ids - frame_ids * rows * columns
        row_ids = spatial_ids // columns
        column_ids = spatial_ids - row_ids * columns
        # Official RoPE uses a 16x16 reference grid, including 384 checkpoints.
        positions = (
            1.0 * frame_ids,
            1.0 * row_ids * 15 / (rows - 1),
            1.0 * column_ids * 15 / (columns - 1),
        )
        x = self.patch_embed(x) + self.video_mod_embed
        for block in self.blocks:
            x = block(x, positions)
        return self.norms_block[-1](x)
