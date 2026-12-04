# SPDX-License-Identifier: Apache-2.0
"""Encoder-only Wan2.2 TI2V-5B VAE.

Derived from Fast-WAM commit 45d8e1458921d83f8ad6cf9ce993d371208dabd0
and the native Wan2.2 VAE. Decoder and tiling code are intentionally omitted.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

CACHE_T = 2


class CausalConv3d(nn.Conv3d):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._padding = (
            self.padding[2],
            self.padding[2],
            self.padding[1],
            self.padding[1],
            2 * self.padding[0],
            0,
        )
        self.padding = (0, 0, 0)

    def forward(self, x, cache=None):
        padding = list(self._padding)
        if cache is not None and padding[4] > 0:
            x = torch.cat((cache.to(x.device), x), dim=2)
            padding[4] -= cache.shape[2]
        return super().forward(F.pad(x, padding))


class RMSNorm(nn.Module):
    def __init__(self, dim, images=True):
        super().__init__()
        shape = (dim, 1, 1) if images else (dim, 1, 1, 1)
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(shape))
        self.bias = 0.0

    def forward(self, x):
        return F.normalize(x, dim=1) * self.scale * self.gamma


class ResidualBlock(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.residual = nn.Sequential(
            RMSNorm(in_dim, images=False),
            nn.SiLU(),
            CausalConv3d(in_dim, out_dim, 3, padding=1),
            RMSNorm(out_dim, images=False),
            nn.SiLU(),
            nn.Dropout(0),
            CausalConv3d(out_dim, out_dim, 3, padding=1),
        )
        self.shortcut = (
            CausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()
        )

    def forward(self, x, cache, index):
        shortcut = self.shortcut(x)
        for layer in self.residual:
            if isinstance(layer, CausalConv3d):
                cached = x[:, :, -CACHE_T:].clone()
                if cached.shape[2] < 2 and cache[index[0]] is not None:
                    cached = torch.cat((cache[index[0]][:, :, -1:], cached), dim=2)
                x = layer(x, cache[index[0]])
                cache[index[0]] = cached
                index[0] += 1
            else:
                x = layer(x)
        return x + shortcut, cache, index


class AttentionBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.norm = RMSNorm(dim)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        identity = x
        batch, channels, time, height, width = x.shape
        x = rearrange(x, "b c t h w -> (b t) c h w")
        x = self.norm(x)
        query, key, value = (
            self.to_qkv(x)
            .reshape(batch * time, 1, channels * 3, -1)
            .permute(0, 1, 3, 2)
            .contiguous()
            .chunk(3, dim=-1)
        )
        x = F.scaled_dot_product_attention(query, key, value)
        x = x.squeeze(1).permute(0, 2, 1).reshape(batch * time, channels, height, width)
        x = self.proj(x)
        return rearrange(x, "(b t) c h w -> b c t h w", t=time) + identity


class AvgDown3D(nn.Module):
    def __init__(self, in_channels, out_channels, factor_t, factor_s):
        super().__init__()
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = factor_t * factor_s * factor_s
        self.group_size = in_channels * self.factor // out_channels

    def forward(self, x):
        pad_t = (-x.shape[2]) % self.factor_t
        x = F.pad(x, (0, 0, 0, 0, pad_t, 0))
        batch, channels, time, height, width = x.shape
        x = (
            x.view(
                batch,
                channels,
                time // self.factor_t,
                self.factor_t,
                height // self.factor_s,
                self.factor_s,
                width // self.factor_s,
                self.factor_s,
            )
            .permute(0, 1, 3, 5, 7, 2, 4, 6)
            .contiguous()
        )
        return x.view(
            batch,
            self.out_channels,
            self.group_size,
            time // self.factor_t,
            height // self.factor_s,
            width // self.factor_s,
        ).mean(dim=2)


class Downsample(nn.Module):
    def __init__(self, dim, temporal):
        super().__init__()
        self.mode = "downsample3d" if temporal else "downsample2d"
        self.resample = nn.Sequential(
            nn.ZeroPad2d((0, 1, 0, 1)),
            nn.Conv2d(dim, dim, 3, stride=2),
        )
        if temporal:
            self.time_conv = CausalConv3d(dim, dim, (3, 1, 1), stride=(2, 1, 1))

    def forward(self, x, cache, index):
        time = x.shape[2]
        x = rearrange(x, "b c t h w -> (b t) c h w")
        x = self.resample(x)
        x = rearrange(x, "(b t) c h w -> b c t h w", t=time)
        if self.mode == "downsample3d":
            if cache[index[0]] is None:
                cache[index[0]] = x.clone()
            else:
                cached = x[:, :, -1:].clone()
                x = self.time_conv(torch.cat((cache[index[0]][:, :, -1:], x), dim=2))
                cache[index[0]] = cached
            index[0] += 1
        return x, cache, index


class DownResidualBlock(nn.Module):
    def __init__(self, in_dim, out_dim, temporal, downsample):
        super().__init__()
        self.avg_shortcut = AvgDown3D(
            in_dim,
            out_dim,
            factor_t=2 if temporal else 1,
            factor_s=2 if downsample else 1,
        )
        modules = [ResidualBlock(in_dim, out_dim), ResidualBlock(out_dim, out_dim)]
        if downsample:
            modules.append(Downsample(out_dim, temporal))
        self.downsamples = nn.Sequential(*modules)

    def forward(self, x, cache, index):
        shortcut = x.clone()
        for module in self.downsamples:
            x, cache, index = module(x, cache, index)
        return x + self.avg_shortcut(shortcut), cache, index


class Encoder3d(nn.Module):
    def __init__(self, dim=160, z_dim=96):
        super().__init__()
        dims = [dim, dim, dim * 2, dim * 4, dim * 4]
        temporal = [False, True, True]
        self.conv1 = CausalConv3d(12, dim, 3, padding=1)
        self.downsamples = nn.Sequential(
            *[
                DownResidualBlock(
                    in_dim,
                    out_dim,
                    temporal[index] if index < len(temporal) else False,
                    index != 3,
                )
                for index, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:]))
            ]
        )
        self.middle = nn.Sequential(
            ResidualBlock(dims[-1], dims[-1]),
            AttentionBlock(dims[-1]),
            ResidualBlock(dims[-1], dims[-1]),
        )
        self.head = nn.Sequential(
            RMSNorm(dims[-1], images=False),
            nn.SiLU(),
            CausalConv3d(dims[-1], z_dim, 3, padding=1),
        )

    def forward(self, x, cache, index):
        cached = x[:, :, -CACHE_T:].clone()
        if cached.shape[2] < 2 and cache[index[0]] is not None:
            cached = torch.cat((cache[index[0]][:, :, -1:], cached), dim=2)
        x = self.conv1(x, cache[index[0]])
        cache[index[0]] = cached
        index[0] += 1
        for layer in self.downsamples:
            x, cache, index = layer(x, cache, index)
        for layer in self.middle:
            if isinstance(layer, ResidualBlock):
                x, cache, index = layer(x, cache, index)
            else:
                x = layer(x)
        for layer in self.head:
            if isinstance(layer, CausalConv3d):
                cached = x[:, :, -CACHE_T:].clone()
                if cached.shape[2] < 2 and cache[index[0]] is not None:
                    cached = torch.cat((cache[index[0]][:, :, -1:], cached), dim=2)
                x = layer(x, cache[index[0]])
                cache[index[0]] = cached
                index[0] += 1
            else:
                x = layer(x)
        return x, cache, index


def _count_convs(module):
    return sum(isinstance(item, CausalConv3d) for item in module.modules())


class WanVAEEncoder(nn.Module):
    """Original-checkpoint-compatible 48-channel Wan2.2 VAE encoder."""

    temperal_downsample = [False, True, True]

    def __init__(self, dim=160, z_dim=48):
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.encoder = Encoder3d(dim=self.dim, z_dim=self.z_dim * 2)
        self.conv1 = CausalConv3d(self.z_dim * 2, self.z_dim * 2, 1)

    def encode(self, video, scale=(0, 1)):
        video = rearrange(video, "b c f (h q) (w r) -> b (c r q) f h w", q=2, r=2)
        cache = [None] * _count_convs(self.encoder)
        outputs = []
        for chunk_index in range(1 + (video.shape[2] - 1) // 4):
            index = [0]
            start = 0 if chunk_index == 0 else 1 + 4 * (chunk_index - 1)
            end = 1 if chunk_index == 0 else 1 + 4 * chunk_index
            output, cache, index = self.encoder(video[:, :, start:end], cache, index)
            outputs.append(output)
        mean, _ = self.conv1(torch.cat(outputs, dim=2)).chunk(2, dim=1)
        if isinstance(scale[0], torch.Tensor):
            offset = scale[0].to(mean).view(1, self.z_dim, 1, 1, 1)
            gain = scale[1].to(mean).view(1, self.z_dim, 1, 1, 1)
            return (mean - offset) * gain
        return (mean - scale[0]) * scale[1]


def load_wan22_encoder(checkpoint):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and isinstance(state.get("model_state"), dict):
        state = state["model_state"]
    encoder_state = {
        key: value
        for key, value in state.items()
        if key.startswith("encoder.") or key.startswith("conv1.")
    }
    model = WanVAEEncoder()
    model.load_state_dict(encoder_state, strict=True)
    return model
