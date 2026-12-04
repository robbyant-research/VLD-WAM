"""Native Wan2.2 TI2V-5B VAE teacher."""

from pathlib import Path

import torch
import torch.nn as nn
from torchvision import transforms

from model.preprocessing import (
    image_views,
    spatial_pair,
    teacher_image_transform,
    video_clips,
)

from .encoder import load_wan22_encoder

VAE_FILENAME = "Wan2.2_VAE.pth"
WAN_LATENT_MEAN = (
    -0.2289,
    -0.0052,
    -0.1323,
    -0.2339,
    -0.2799,
    0.0174,
    0.1838,
    0.1557,
    -0.1382,
    0.0542,
    0.2813,
    0.0891,
    0.1570,
    -0.0098,
    0.0375,
    -0.1825,
    -0.2246,
    -0.1207,
    -0.0698,
    0.5109,
    0.2665,
    -0.2108,
    -0.2158,
    0.2502,
    -0.2055,
    -0.0322,
    0.1109,
    0.1567,
    -0.0729,
    0.0899,
    -0.2799,
    -0.1230,
    -0.0313,
    -0.1649,
    0.0117,
    0.0723,
    -0.2839,
    -0.2083,
    -0.0520,
    0.3748,
    0.0152,
    0.1957,
    0.1433,
    -0.2944,
    0.3573,
    -0.0548,
    -0.1681,
    -0.0667,
)
WAN_LATENT_STD = (
    0.4765,
    1.0364,
    0.4514,
    1.1677,
    0.5313,
    0.4990,
    0.4818,
    0.5013,
    0.8158,
    1.0344,
    0.5894,
    1.0901,
    0.6885,
    0.6165,
    0.8454,
    0.4978,
    0.5759,
    0.3523,
    0.7135,
    0.6804,
    0.5833,
    1.4146,
    0.8986,
    0.5659,
    0.7069,
    0.5338,
    0.4889,
    0.4917,
    0.4069,
    0.4999,
    0.6866,
    0.4093,
    0.5709,
    0.6065,
    0.6415,
    0.4944,
    0.5726,
    1.2042,
    0.5458,
    1.6887,
    0.3971,
    1.0600,
    0.3943,
    0.5537,
    0.5444,
    0.4089,
    0.7468,
    0.7744,
)


def build_wan_image_transform(input_size):
    """Retain square crop behavior and support full-frame rectangular inputs."""
    return teacher_image_transform(input_size, transforms.ToTensor())


class WanVisionTeacher(nn.Module):
    def __init__(self, config):
        super().__init__()
        checkpoint = config.get("checkpoint")
        if not checkpoint:
            raise ValueError("vision_teacher.checkpoint is required for Wan")
        vae_path = Path(str(checkpoint)).expanduser() / str(config.get("vae_filename", VAE_FILENAME))
        if not vae_path.is_file():
            raise FileNotFoundError(f"Missing native Wan VAE: {vae_path}")
        self.encoder = load_wan22_encoder(vae_path)
        self.feature_width = 48
        self.register_buffer("latent_mean", torch.tensor(WAN_LATENT_MEAN), persistent=False)
        self.register_buffer("latent_inverse_std", torch.tensor(WAN_LATENT_STD).reciprocal(), persistent=False)
        self.input_size = spatial_pair(config.input_size, "Wan input_size")
        self.num_frames = int(config.num_frames)
        if (self.num_frames - 1) % 4:
            raise ValueError("Wan num_frames must satisfy T = 1 + 4n")
        if any(side % 16 for side in self.input_size):
            raise ValueError("Wan input_size must be divisible by 16")
        self.spatial_shape = tuple(side // 16 for side in self.input_size)
        self.transform = build_wan_image_transform(self.input_size)

    def _videos(self, clips):
        parameter = next(self.encoder.parameters())
        videos = [
            torch.stack([self.transform(frame) for frame in clip], dim=1).mul(2).sub(1)
            for clip in clips
        ]
        return torch.stack(videos).to(device=parameter.device, dtype=parameter.dtype)

    @torch.no_grad()
    def encode_current_images(self, batch_images, view_counts):
        clips = [image[None] for image in image_views(batch_images, view_counts)]
        current_latents = self.encoder.encode(self._videos(clips), scale=(self.latent_mean, self.latent_inverse_std))
        expected_shape = (48, 1, *self.spatial_shape)
        if tuple(current_latents.shape[1:]) != expected_shape:
            raise ValueError(f"Unexpected Wan current latent shape {tuple(current_latents.shape)}")
        return current_latents[:, :, 0].flatten(2).transpose(1, 2).detach()

    @torch.no_grad()
    def derive_feature_pair(self, batch_videos, view_counts, derivation):
        """Use first/last latents from one encode; Wan's first frame is causal."""
        full_latents = self.encoder.encode(
            self._videos(video_clips(batch_videos, view_counts, self.num_frames, allow_endpoints=False)),
            scale=(self.latent_mean, self.latent_inverse_std),
        )
        expected_shape = 48, 1 + (self.num_frames - 1) // 4, *self.spatial_shape
        if tuple(full_latents.shape[1:]) != expected_shape:
            raise ValueError(
                f"Unexpected Wan full-clip latent shape {tuple(full_latents.shape)}; "
                f"expected [sum(V),{','.join(map(str, expected_shape))}]"
            )
        current = full_latents[:, :, 0]
        if derivation == "diff":
            targets = full_latents[:, :, -1] - current
        elif derivation == "goal":
            targets = full_latents[:, :, -1]
        else:
            raise NotImplementedError(f"Unsupported dynamics derivation: {derivation}")
        return current.flatten(2).transpose(1, 2).detach(), targets.flatten(2).transpose(1, 2).detach()
