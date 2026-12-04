# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by [Jinhui YE / HKUST University] in [2025].

from typing import Optional

import torch
import torch.nn as nn
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from transformers.modeling_outputs import CausalLMOutputWithPast

from model.build import load_pretrained_model
from model.config import local_checkpoint_path
from model.preprocessing import image_views, teacher_image_transform, video_clips


class Qwen3VLInterface(nn.Module):
    """Qwen3-VL wrapper that owns model loading and multimodal prompt packing."""

    def __init__(self, config: Optional[dict] = None):
        """Load the configured Qwen3-VL model and processor."""
        super().__init__()
        checkpoint = local_checkpoint_path(
            config.get("checkpoint"), name="Qwen3-VL checkpoint", directory=True
        )

        self.model = load_pretrained_model(
            Qwen3VLForConditionalGeneration, checkpoint,
            attn_implementation=config.get("attn_implementation", "flash_attention_2"),
            dtype=torch.bfloat16,
            device_map=config.get("device_map", "cuda"),
            local_files_only=True,
        )
        self.processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
        self.processor.tokenizer.padding_side = "left"

        self.config = config

        # Expose the text width for both policy conditioning and teacher features.
        self.model.config.hidden_size = self.model.config.text_config.hidden_size

    def forward(self, **kwargs) -> CausalLMOutputWithPast:
        """Delegate a forward pass to the underlying Qwen3-VL model."""
        return self.model(**kwargs)

    def get_image_features(self, pixel_values, image_grid_thw):
        """Return one post-merger ``[N_i,D_text]`` tensor per input image."""
        return self.model.get_image_features(pixel_values, image_grid_thw)

    def forward_with_image_features(self, *, image_token_lengths=None, **kwargs):
        """Run Qwen once and return its per-image features."""
        image_grid_thw = kwargs.get("image_grid_thw")
        if image_grid_thw is None:
            raise ValueError("image_grid_thw is required to split image features")

        captured_image_tokens = []
        captured_output_tokens = []

        def capture_output_tokens(_module, _inputs, output):
            # Pinned Transformers 4.57 records decoder outputs in the outer
            # CausalLM hidden_states. The policy uses the final decoder output,
            # BEFORE text RMSNorm, not backbone.last_hidden_state.
            captured_output_tokens.append(output)

        def capture_image_tokens(_module, _inputs, output):
            captured_image_tokens.append(output)

        image_handle = self.model.visual.merger.register_forward_hook(capture_image_tokens)
        output_handle = self.model.model.language_model.layers[-1].register_forward_hook(capture_output_tokens)
        try:
            # Avoid unused vocabulary logits and generation caches.
            outputs = self.model.model(**kwargs, use_cache=False)
        finally:
            image_handle.remove()
            output_handle.remove()

        if len(captured_output_tokens) != 1 or not isinstance(captured_output_tokens[0], torch.Tensor):
            raise RuntimeError("Expected one Qwen decoder output token tensor")
        outputs.hidden_states = (captured_output_tokens[0],)
        if len(captured_image_tokens) != 1:
            raise RuntimeError(
                "Expected exactly one Qwen visual-merger output, got "
                f"{len(captured_image_tokens)}"
            )
        image_tokens = captured_image_tokens[0]
        if not isinstance(image_tokens, torch.Tensor) or image_tokens.ndim != 2:
            raise RuntimeError("Qwen visual merger must return [sum(N_image),D_text] features")

        merge_size = self.model.visual.spatial_merge_size
        split_sizes = (
            image_token_lengths
            if image_token_lengths is not None
            else (image_grid_thw.prod(dim=-1) // (merge_size**2)).tolist()
        )
        if sum(split_sizes) != image_tokens.shape[0]:
            raise RuntimeError(
                "Qwen image grids describe "
                f"{sum(split_sizes)} tokens but the merger returned "
                f"{image_tokens.shape[0]}"
            )
        return outputs, torch.split(image_tokens, split_sizes, dim=0)


class QwenVisionTeacher(Qwen3VLInterface):
    """Frozen Qwen image features with the same endpoint interface as other teachers."""

    def __init__(self, config):
        super().__init__(config)
        self.feature_width = int(self.model.config.hidden_size)
        self.num_frames = int(config.num_frames)
        self.transform = teacher_image_transform(config.input_size)

    def _features(self, frames, *, paired=False):
        inputs = self.processor.image_processor(
            images=[self.transform(frame) for frame in frames], return_tensors="pt"
        ).to(next(self.parameters()).device)
        pixels, grids = inputs["pixel_values"], inputs["image_grid_thw"]
        if tuple(grids.shape) != (len(frames), 3):
            raise ValueError("Qwen image grids do not match view counts")
        if paired and not torch.equal(grids[0::2], grids[1::2]):
            raise ValueError("Qwen current/future image grids must match within each view")
        spatial_shapes = grids[:, 1:] // self.model.visual.spatial_merge_size
        if not torch.equal(spatial_shapes, spatial_shapes[:1].expand_as(spatial_shapes)):
            raise ValueError("Qwen teacher images must share one spatial grid")
        self.spatial_shape = tuple(spatial_shapes[0].tolist())
        features, _ = self.get_image_features(pixels, grids)
        if len(features) != len(frames) or any(
            feature.ndim != 2 for feature in features
        ):
            raise ValueError("Qwen must return one [N,D] feature grid per image")
        return torch.stack(tuple(features))

    @torch.no_grad()
    def encode_current_images(self, batch_images, view_counts):
        return self._features(image_views(batch_images, view_counts)).detach()

    @torch.no_grad()
    def derive_feature_pair(self, batch_videos, view_counts, derivation):
        clips = video_clips(batch_videos, view_counts, self.num_frames)
        features = self._features(
            [frame for clip in clips for frame in (clip[0], clip[-1])], paired=True
        )
        current, future = features[0::2], features[1::2]
        target = future - current if derivation == "diff" else future
        return current.detach(), target.detach()
