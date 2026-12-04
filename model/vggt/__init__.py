"""Frozen VGGT-Omega endpoint teacher; public config family is ``vggt``."""

import logging
from pathlib import Path

import torch
from torch import nn
from torchvision import transforms

from model.preprocessing import (
    image_views,
    spatial_pair,
    teacher_image_transform,
    video_clips,
)

from .aggregator import Aggregator

logger = logging.getLogger(__name__)
ENCODER_FILENAMES = ["vggt_omega_1b_512.pt", "vggt_omega_1b_416_reproduce.pt"]


def _load_encoder(checkpoint):
    """Load an official Omega .pt payload, requiring complete encoder coverage."""
    path = Path(str(checkpoint)).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"VGGT-Omega checkpoint must be a local .pt file: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(payload, dict):
        raise TypeError("VGGT-Omega checkpoint must contain a state dict")
    state = {
        key.removeprefix("aggregator."): value
        for key, value in payload.items()
        if key.startswith("aggregator.")
    }
    ignored = [
        key
        for key in payload
        if key.startswith(("camera_head.", "dense_head.", "text_alignment_head."))
    ]
    unexpected_payload = sorted(
        set(payload)
        - set(ignored)
        - {key for key in payload if key.startswith("aggregator.")}
    )
    with torch.device("meta"):
        encoder = Aggregator(cached_layer_indices=(23,))
    expected = encoder.state_dict()
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(expected)) + unexpected_payload
    mismatched = [
        (
            key,
            tuple(state[key].shape)
            if isinstance(state[key], torch.Tensor)
            else type(state[key]).__name__,
            tuple(expected[key].shape),
        )
        for key in expected.keys() & state.keys()
        if not isinstance(state[key], torch.Tensor)
        or state[key].shape != expected[key].shape
    ]
    if missing or unexpected or mismatched:
        raise RuntimeError(
            f"VGGT-Omega checkpoint mismatch: missing={missing}, "
            f"unexpected={unexpected}, shape_mismatched={mismatched}"
        )
    encoder.load_state_dict(state, strict=True, assign=True)
    # These two buffers are intentionally absent from upstream checkpoints.
    dtype = next(encoder.parameters()).dtype
    encoder._resnet_mean = torch.tensor([0.485, 0.456, 0.406], dtype=dtype).reshape(1, 1, 3, 1, 1)
    encoder._resnet_std = torch.tensor([0.229, 0.224, 0.225], dtype=dtype).reshape(1, 1, 3, 1, 1)
    logger.info(
        "VGGT-Omega loaded %d encoder tensors; missing=[], unexpected=[], "
        "shape_mismatched=[]; skipped %d task-head tensors: %s",
        len(state),
        len(ignored),
        sorted({key.split(".")[0] for key in ignored}),
    )
    return encoder


class VGGTVisionTeacher(nn.Module):
    """RGB endpoints -> detached [sum(V_b),N,2048] final-layer grids.

    Raw clips are sample/view-major [T,H,W,3] uint8 RGB, in temporal order.
    Separate mode batches endpoints as [2*sum(V_b),1,3,H,W]; joint mode uses
    [sum(V_b),2,3,H,W]. Both execute the encoder once. Joint current features
    contain future context and must never become predictor observation inputs.
    """

    feature_width = 2048

    def __init__(self, config):
        super().__init__()
        self.separate_forward = bool(config.get("separate_forward", True))
        self.input_size = spatial_pair(config.input_size, "VGGT-Omega input_size")
        self.num_frames = int(config.num_frames)
        if any(side % 16 for side in self.input_size):
            raise ValueError("VGGT-Omega input_size must be positive and divisible by 16")
        self.spatial_shape = tuple(side // 16 for side in self.input_size)
        if self.num_frames < 2:
            raise ValueError("VGGT-Omega video supervision needs at least two frames")
        checkpoint = config.get("checkpoint")
        if not checkpoint:
            raise ValueError("vision_teacher.checkpoint is required for VGGT-Omega")
        checkpoint_dir = Path(str(checkpoint)).expanduser()
        filename = config.get("encoder_filename")
        candidates = [str(filename)] if filename is not None else ENCODER_FILENAMES
        encoder_path = next(
            (
                checkpoint_dir / name
                for name in candidates
                if (checkpoint_dir / name).is_file()
            ),
            None,
        )
        if encoder_path is None:
            raise FileNotFoundError(f"VGGT-Omega checkpoint not found in {checkpoint_dir}; tried {candidates}")
        self.encoder = _load_encoder(encoder_path)
        self.transform = teacher_image_transform(self.input_size, transforms.ToTensor())
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    def _encode(self, frames, sequence_length):
        parameter = next(self.encoder.parameters())
        pixels = torch.stack([self.transform(frame) for frame in frames]).to(
            device=parameter.device,
            dtype=parameter.dtype,
        )
        if len(frames) % sequence_length:
            raise ValueError("VGGT frame count must be divisible by sequence length")
        pixels = pixels.reshape(-1, sequence_length, 3, *self.input_size)
        layers, patch_start = self.encoder(pixels)
        tokens = layers[-1][:, :, patch_start:]
        expected = (
            len(frames) // sequence_length,
            sequence_length,
            self.spatial_shape[0] * self.spatial_shape[1],
            self.feature_width,
        )
        if tuple(tokens.shape) != expected:
            raise ValueError(f"VGGT patch shape {tuple(tokens.shape)} != {expected}")
        return tokens.detach()

    @torch.no_grad()
    def encode_current_images(self, batch_images, view_counts):
        return self._encode(image_views(batch_images, view_counts), 1)[:, 0]

    @torch.no_grad()
    def derive_feature_pair(self, batch_videos, view_counts, derivation):
        clips = video_clips(batch_videos, view_counts, self.num_frames)
        frames = [frame for clip in clips for frame in (clip[0], clip[-1])]
        features = self._encode(frames, 1 if self.separate_forward else 2)
        features = features.reshape(sum(view_counts), 2, features.shape[-2], self.feature_width)
        current, future = features[:, 0], features[:, 1]
        if derivation == "diff":
            target = future.float() - current.float()
        elif derivation == "goal":
            target = future.float()
        else:
            raise ValueError(f"Unsupported VGGT derivation: {derivation}")
        return current.detach(), target.detach()
