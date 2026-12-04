"""V-JEPA 2 and 2.1 teachers with shared preprocessing and feature derivation."""

import math
from functools import partial
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from transformers import VJEPA2Model

from model.build import load_pretrained_model
from model.config import local_checkpoint_path
from model.preprocessing import image_views, spatial_pair, video_clips


class _VJepaFeatures:
    """Shared raw RGB interface; each version retains its native parameter paths."""

    def configure_teacher(self, config, processor):
        self.processor = processor
        self.input_size = spatial_pair(config.input_size, "V-JEPA input_size")
        patch_size = int(getattr(self.config, "patch_size", 16))
        if any(side % patch_size for side in self.input_size):
            raise ValueError("V-JEPA input_size must be divisible by patch_size")
        self.spatial_shape = tuple(side // patch_size for side in self.input_size)
        self.num_frames = int(config.num_frames)
        self.separate_forward = bool(config.get("separate_forward", True))
        self.tubelet_size = int(self.config.tubelet_size)
        self.feature_width = int(self.config.hidden_size)
        self.num_teacher_timesteps = math.ceil(self.num_frames / self.tubelet_size)

    def train(self, mode=True):
        return super().train(False)

    def _video_inputs(self, clips, *, static_current=False):
        full, current = [], []
        height, width = self.input_size
        processor_kwargs = {
            "return_tensors": "pt",
            "do_resize": True,
            "size": (
                {"shortest_edge": height}
                if height == width
                else {"height": height, "width": width}
            ),
            "do_center_crop": height == width,
            "crop_size": {"height": height, "width": width},
        }

        def process(clip):
            pixels = self.processor(videos=clip, **processor_kwargs)["pixel_values_videos"]
            if pixels.ndim != 5 or tuple(pixels.shape[-2:]) != self.input_size:
                raise ValueError("V-JEPA processor must return [B,T,3,H,W] at input_size")
            return pixels

        for clip in clips:
            clip = np.ascontiguousarray(clip.transpose(0, 3, 1, 2))
            padding = (-len(clip)) % self.tubelet_size
            if padding:
                clip = np.concatenate((clip, np.repeat(clip[-1:], padding, axis=0)), axis=0)
            full.append(process(clip))
            if static_current:
                current.append(process(np.repeat(clip[:1], self.tubelet_size, axis=0)))
        device = next(self.parameters()).device
        return (
            torch.cat(full, dim=0).to(device),
            torch.cat(current, dim=0).to(device) if current else None,
        )

    @torch.no_grad()
    def encode_current_images(self, batch_images, view_counts):
        clips = [
            np.repeat(image[None], self.tubelet_size, axis=0)
            for image in image_views(batch_images, view_counts)
        ]
        pixels, _ = self._video_inputs(clips)
        return self.get_vision_features(pixel_values_videos=pixels).detach()

    @torch.no_grad()
    def derive_feature_pair(self, batch_videos, view_counts, derivation):
        clips = video_clips(batch_videos, view_counts, self.num_frames, allow_endpoints=False)
        pixels, static = self._video_inputs(clips, static_current=True)
        features = self.get_vision_features(pixel_values_videos=pixels)
        if features.shape[1] % self.num_teacher_timesteps:
            raise ValueError("V-JEPA token count is not divisible by time")
        spatial_tokens = features.shape[1] // self.num_teacher_timesteps
        future = features[:, -spatial_tokens:]
        current = self.get_vision_features(pixel_values_videos=static)
        if current.shape != future.shape:
            raise ValueError("V-JEPA current and future grids must match")
        reference = current if self.separate_forward else features[:, :spatial_tokens]
        target = future - reference if derivation == "diff" else future
        return current.detach(), target.detach()


def _vjepa2_position_ids(hidden_states, masks=None, *, spatial_shape, num_heads):
    """HF 4.57's RoPE coordinates, using actual rows/columns instead of a square."""
    ids = (
        torch.arange(hidden_states.shape[1], device=hidden_states.device)
        if masks is None
        else masks.unsqueeze(1).repeat(1, num_heads, 1)
    )
    rows, columns = spatial_shape
    return ids // (rows * columns), (ids // columns) % rows, ids % columns


class VJepa2Teacher(_VJepaFeatures, VJEPA2Model):
    """HF V-JEPA 2 with rectangular RoPE and unchanged native square behavior."""

    def configure_teacher(self, config, processor):
        super().configure_teacher(config, processor)
        for layer in self.encoder.layer:
            if self.input_size[0] == self.input_size[1]:
                # Also restore the native method if this instance is reconfigured.
                layer.attention.__dict__.pop("get_position_ids", None)
            else:
                layer.attention.get_position_ids = partial(
                    _vjepa2_position_ids,
                    spatial_shape=self.spatial_shape,
                    num_heads=layer.attention.num_attention_heads,
                )


class VJepa21Teacher(_VJepaFeatures, nn.Module):
    """Final-layer tokens [V,T/2*H/16*W/16,D], time/row/column order.

    Inputs are normalized RGB [V,T,3,H,W], with even T >= 2. Both
    static observations and future clips use the video tokenizer. No masks
    or causal attention are applied inside this frozen encoder.
    """

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder.requires_grad_(False).eval()
        self.config = SimpleNamespace(tubelet_size=2, hidden_size=encoder.embed_dim)
        self.eval()

    @torch.no_grad()
    def get_vision_features(self, *, pixel_values_videos):
        x = pixel_values_videos
        if x.ndim != 5 or x.shape[2] != 3 or x.shape[1] < 2 or x.shape[1] % 2:
            raise ValueError("V-JEPA 2.1 requires [V,T,3,H,W] with even T >= 2")
        if min(x.shape[-2:]) < 32 or any(size % 16 for size in x.shape[-2:]):
            raise ValueError("V-JEPA 2.1 spatial sizes must be multiples of 16 and >= 32")
        parameter = next(self.encoder.parameters())
        features = self.encoder(x.permute(0, 2, 1, 3, 4).to(parameter))
        expected = x.shape[0], (x.shape[1] // 2) * (x.shape[3] // 16) * (x.shape[4] // 16), self.config.hidden_size
        if tuple(features.shape) != expected:
            raise ValueError(f"Unexpected V-JEPA 2.1 tokens: {features.shape}; expected {expected}")
        return features.detach()


def _load_vjepa21(config):
    """Load the official distilled ViT-L EMA encoder strictly, without a predictor."""
    from transformers import VJEPA2VideoProcessor

    from .backbone import VisionTransformer

    checkpoint = local_checkpoint_path(
        config.get("checkpoint"), name="vision_teacher.checkpoint (V-JEPA 2.1)", directory=True
    )
    weights = checkpoint / "vjepa2_1_vitl_dist_vitG_384.pt"
    if not weights.is_file():
        raise FileNotFoundError(f"Missing official V-JEPA 2.1 ViT-L weights: {weights}")
    input_size = spatial_pair(config.get("input_size", 256), "V-JEPA 2.1 input_size")
    if any(side < 32 or side % 16 for side in input_size):
        raise ValueError("V-JEPA 2.1 input_size must be a multiple of 16 and >= 32")
    encoder = VisionTransformer()
    state = torch.load(str(weights), map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(state, dict) or not isinstance(state.get("ema_encoder"), dict):
        raise ValueError("Official V-JEPA 2.1 ViT-L checkpoint must contain ema_encoder")
    cleaned = {}
    for key, value in state["ema_encoder"].items():
        name = key.removeprefix("module.").removeprefix("backbone.")
        if name in cleaned:
            raise ValueError(f"Duplicate V-JEPA 2.1 checkpoint key: {name}")
        cleaned[name] = value
    encoder.load_state_dict(cleaned, strict=True)
    processor = VJEPA2VideoProcessor(
        do_sample_frames=False,
        do_rescale=True,
        rescale_factor=1 / 255,
        do_normalize=True,
        image_mean=[0.485, 0.456, 0.406],
        image_std=[0.229, 0.224, 0.225],
    )
    return VJepa21Teacher(encoder), processor


def build_vjepa(config):
    """Load either official encoder behind one preprocessing/target interface."""
    if str(config.get("family", "")).lower() == "vjepa2_1":
        teacher, processor = _load_vjepa21(config)
    else:
        from transformers import AutoVideoProcessor

        checkpoint = local_checkpoint_path(
            config.get("checkpoint"), name="vision_teacher.checkpoint (V-JEPA 2)", directory=True
        )
        teacher = load_pretrained_model(VJepa2Teacher, checkpoint, local_files_only=True)
        processor = AutoVideoProcessor.from_pretrained(checkpoint, local_files_only=True)
    teacher.configure_teacher(config, processor)
    return teacher
