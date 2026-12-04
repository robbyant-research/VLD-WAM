"""Frozen FLUX.2 image-VAE teacher; no DiT, text encoder or decoder."""

import re
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from torch import nn
from torchvision import transforms

from model.preprocessing import (
    image_views,
    spatial_pair,
    teacher_image_transform,
    video_clips,
)

from .encoder import FluxVAEEncoder


def _diffusers_encoder_key(key):
    """Map native encoder keys to the official Diffusers VAE export schema."""
    key = key.replace("encoder.quant_conv.", "quant_conv.")
    key = key.replace("encoder.norm_out.", "encoder.conv_norm_out.")
    key = re.sub(r"encoder\.down\.(\d+)\.block\.", r"encoder.down_blocks.\1.resnets.", key)
    key = re.sub(r"encoder\.down\.(\d+)\.downsample\.", r"encoder.down_blocks.\1.downsamplers.0.", key)
    key = key.replace("nin_shortcut", "conv_shortcut")
    for index in (1, 2):
        key = key.replace(f"encoder.mid.block_{index}.", f"encoder.mid_block.resnets.{index - 1}.")
    if key.startswith("encoder.mid.attn_1."):
        key = key.replace("encoder.mid.attn_1.", "encoder.mid_block.attentions.0.")
        for old, new in (
            ("norm", "group_norm"),
            ("q", "to_q"),
            ("k", "to_k"),
            ("v", "to_v"),
            ("proj_out", "to_out.0"),
        ):
            key = key.replace(f"attentions.0.{old}.", f"attentions.0.{new}.")
    return key


def load_flux_encoder(checkpoint):
    """Strictly load native or Diffusers encoder/BN; skip decoder tensors."""
    model = FluxVAEEncoder()
    expected = model.state_dict()
    with safe_open(str(checkpoint), framework="pt", device="cpu") as handle:
        keys = set(handle.keys())
        diffusers = "quant_conv.weight" in keys
        sources = {
            key: _diffusers_encoder_key(key) if diffusers else key for key in expected
        }
        missing = sorted(key for key, source in sources.items() if source not in keys)
        skipped = {
            key
            for key in keys
            if key.startswith("decoder.")
            or (diffusers and key.startswith("post_quant_conv."))
        }
        unexpected = sorted(keys - set(sources.values()) - skipped)
        # Diffusers stores the native 1x1 attention convolutions as Linear weights.
        shapes = {
            key: tuple(handle.get_slice(source).get_shape())
            for key, source in sources.items()
            if source in keys
        }
        for key in shapes:
            if (
                diffusers
                and key.startswith("encoder.mid.attn_1.")
                and expected[key].ndim == 4
            ):
                shapes[key] += (1, 1)
        mismatched = {
            key: (shapes[key], tuple(value.shape))
            for key, value in expected.items()
            if key in shapes and shapes[key] != tuple(value.shape)
        }
        report = (
            f"FLUX.2 VAE checkpoint {checkpoint}: missing={missing}, "
            f"unexpected={unexpected}, mismatched={mismatched}; "
            f"format={'diffusers' if diffusers else 'native'}, skipped {len(skipped)} decoder keys"
        )
        print(report)
        if missing or unexpected or mismatched:
            raise RuntimeError(report)
        state = {
            key: handle.get_tensor(source).reshape(expected[key].shape)
            for key, source in sources.items()
        }
    model.load_state_dict(state, strict=True)
    return model


class FluxVisionTeacher(nn.Module):
    """Independent endpoint images -> detached row-major [sum(V),N,128].

    Inputs are uint8 RGB images [H,W,3] or clips [T,H,W,3], in sample/view
    order. Squares retain short-edge resize/center-crop; rectangles resize the
    full frame. Map [0,255] to [-1,1]. Native packed/BN-normalized latents
    retain encoder dtype/device. No temporal
    mixing, posterior sampling, language conditioning or additional scaling.
    The shared framework pools spatial tokens and creates validity masks.
    """

    feature_width = 128

    def __init__(self, config):
        super().__init__()
        checkpoint = config.get("checkpoint")
        if not checkpoint:
            raise ValueError("vision_teacher.checkpoint is required for FLUX.2")
        path = Path(str(checkpoint)).expanduser()
        if path.is_dir():
            candidates = (
                path / "ae.safetensors",
                path / "diffusion_pytorch_model.safetensors",
                path / "vae" / "diffusion_pytorch_model.safetensors",
            )
            path = next(
                (candidate for candidate in candidates if candidate.is_file()),
                candidates[0],
            )
        if not path.is_file():
            raise FileNotFoundError(f"Missing FLUX.2 VAE: {path}")
        self.input_size = spatial_pair(config.input_size, "FLUX.2 input_size")
        self.num_frames = int(config.num_frames)
        if any(side % 16 for side in self.input_size):
            raise ValueError("FLUX.2 input_size must be positive and divisible by 16")
        self.spatial_shape = tuple(side // 16 for side in self.input_size)
        if self.num_frames < 2:
            raise ValueError("FLUX.2 num_frames must be at least 2")
        self.encoder = load_flux_encoder(path)
        self.transform = teacher_image_transform(self.input_size, transforms.ToTensor())
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    def _tokens(self, frames):
        if any(
            frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype != np.uint8
            for frame in frames
        ):
            raise ValueError("FLUX.2 frames must be uint8 RGB [H,W,3]")
        parameter = next(self.encoder.parameters())
        pixels = torch.stack([self.transform(frame) for frame in frames]).mul(2).sub(1)
        latents = self.encoder.encode(pixels.to(parameter))
        expected = (len(frames), self.feature_width, *self.spatial_shape)
        if tuple(latents.shape) != expected:
            raise ValueError(f"Unexpected FLUX.2 latent shape: {tuple(latents.shape)}")
        return latents.flatten(2).transpose(1, 2).detach()

    @torch.no_grad()
    def encode_current_images(self, batch_images, view_counts):
        return self._tokens(image_views(batch_images, view_counts))

    @torch.no_grad()
    def derive_feature_pair(self, batch_videos, view_counts, derivation):
        if derivation not in ("diff", "goal"):
            raise NotImplementedError(f"Unsupported dynamics derivation: {derivation}")
        clips = video_clips(batch_videos, view_counts, self.num_frames)
        features = self._tokens(
            [frame for clip in clips for frame in (clip[0], clip[-1])]
        )
        current, future = features[0::2], features[1::2]
        target = future - current if derivation == "diff" else future
        return current.detach(), target.detach()
