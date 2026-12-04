"""DINOv3 dense-feature teacher."""

import torch
import torch.nn as nn
from transformers import AutoImageProcessor, AutoModel

from model.build import load_pretrained_model
from model.config import local_checkpoint_path
from model.preprocessing import (
    image_views,
    spatial_pair,
    teacher_image_transform,
    video_clips,
)


class Dinov3VisionTeacher(nn.Module):
    def __init__(self, config):
        super().__init__()

        checkpoint = local_checkpoint_path(
            config.get("checkpoint"), name="vision_teacher.checkpoint (DINOv3)", directory=True
        )
        self.model = load_pretrained_model(AutoModel, checkpoint, local_files_only=True)
        self.processor = AutoImageProcessor.from_pretrained(checkpoint, local_files_only=True)
        self.input_size = spatial_pair(config.input_size, "DINOv3 input_size")
        self.num_frames = int(config.num_frames)
        self.feature_width = int(self.model.config.hidden_size)
        self.num_prefix_tokens = 1 + int(getattr(self.model.config, "num_register_tokens", 0))
        self.resize = teacher_image_transform(self.input_size)

    def _patch_tokens(self, frames):
        inputs = self.processor(
            images=[self.resize(frame) for frame in frames],
            do_resize=False,
            do_center_crop=False,
            return_tensors="pt",
        )
        parameter = next(self.model.parameters())
        pixels = inputs["pixel_values"].to(device=parameter.device, dtype=parameter.dtype)
        hidden = self.model(pixel_values=pixels, return_dict=True).last_hidden_state
        tokens = hidden[:, self.num_prefix_tokens :]
        patch_size = int(self.model.config.patch_size)
        self.spatial_shape = tuple(side // patch_size for side in pixels.shape[-2:])
        expected = self.spatial_shape[0] * self.spatial_shape[1]
        if tokens.shape[1:] != (expected, self.feature_width):
            raise ValueError(f"Unexpected DINOv3 patch shape: {tuple(tokens.shape)}")
        return tokens

    @torch.no_grad()
    def encode_current_images(self, batch_images, view_counts):
        return self._patch_tokens(image_views(batch_images, view_counts)).detach()

    @torch.no_grad()
    def derive_feature_pair(self, batch_videos, view_counts, derivation):
        """Return dense current tokens and the configured detached target."""
        clips = video_clips(batch_videos, view_counts, self.num_frames)
        frames = [frame for clip in clips for frame in (clip[0], clip[-1])]
        features = self._patch_tokens(frames)
        current, future = features[0::2], features[1::2]
        if derivation == "diff":
            target = future - current
        elif derivation == "goal":
            target = future
        else:
            raise NotImplementedError(f"Unsupported dynamics derivation: {derivation}")
        return current.detach(), target.detach()
