# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Yuyang "Alice.L"
# Adapted for VLD-WAM; the MIT permission and disclaimer are in LICENSE.

"""Temporally consistent training augmentation after shared model preprocessing.

Recipe follows ImageWAM's VideoAugmentation (MIT):
https://github.com/yuyangalin/ImageWAM/blob/5d4a341/src/imagewam/datasets/lerobot/transforms/image.py
Inputs/outputs retain sample-major views of uint8 RGB [T,H,W,3]. Parameters
and pixel noise are shared over time. Views are ordered [primary, wrist, ...];
each wrist shares primary ColorJitter/gamma/exposure, with optional independent
geometry and noise following the primary augmentation gates.
"""

import math
from functools import partial

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T
from torchvision.transforms import functional as F
from torchvision.transforms._functional_tensor import _rgb2hsv


def _range(value, name, *, positive=False):
    if len(value) != 2:
        raise ValueError(f"{name} must contain two bounds")
    lo, hi = map(float, value)
    if not all(math.isfinite(x) for x in (lo, hi)) or lo > hi or (positive and lo <= 0):
        raise ValueError(f"Invalid {name}: {value}")
    return lo, hi


def _adjust_hue(frames, hue_factor):
    """Keep torchvision's float32 hue math, without expanding 18 RGB planes."""
    h, s, v = _rgb2hsv(frames).unbind(dim=-3)
    h = (h + hue_factor) % 1.0
    sector = torch.floor(h * 6.0)
    fraction = h * 6.0 - sector
    sector = sector.to(torch.long) % 6
    p = (v * (1.0 - s)).clamp(0.0, 1.0)
    q = (v * (1.0 - s * fraction)).clamp(0.0, 1.0)
    t = (v * (1.0 - s * (1.0 - fraction))).clamp(0.0, 1.0)
    choices = torch.stack((v, p, q, t), dim=-3)
    channels = torch.tensor(
        ((0, 2, 1, 1, 3, 0), (3, 0, 0, 2, 1, 1), (1, 1, 3, 0, 0, 2)),
        device=frames.device,
    )[:, sector].movedim(0, -3)
    return choices.gather(-3, channels)


class VideoAugmentation:
    """Weak: crop + ColorJitter; strong: noise/color branches + crop/rotation.

    Wrist shares the primary color stream. Optional wrist geometry/noise uses
    independent draws, with the same enabled transforms as the primary view.
    One-view samples use the primary recipe. Additional views each use the wrist recipe.

    Randomness uses the CPU torch RNG, seeded by the training process/DataLoader
    workers. No future pixels determine any transform applied to current input.
    Actions, state, ordering, padding masks and metadata are passed through.
    """

    def __init__(
        self,
        *,
        p=0.65,
        color_jitter=None,
        gamma_range=(0.8, 1.25),
        noise_std=0.015,
        crop_scale=(0.92, 1.0),
        rotation_degrees=8.0,
        exposure_ev=(-0.25, 0.25),
        recipe="strong",
        wrist_noise_crop_rot=False,
    ):
        if recipe not in {"strong", "weak"}:
            raise ValueError("augmentation recipe must be weak or strong")
        self.recipe = recipe
        if type(wrist_noise_crop_rot) is not bool:
            raise ValueError("wrist_noise_crop_rot must be a boolean")
        self.wrist_noise_crop_rot = wrist_noise_crop_rot
        self.p = float(p)
        self.noise_std = float(noise_std)
        self.rotation_degrees = float(rotation_degrees)
        if not math.isfinite(self.p) or not 0 <= self.p <= 1:
            raise ValueError("augmentation p must be in [0,1]")
        if any(
            not math.isfinite(x) or x < 0
            for x in (self.noise_std, self.rotation_degrees)
        ):
            raise ValueError("noise_std and rotation_degrees must be finite and nonnegative")
        self.gamma_range = _range(gamma_range, "gamma_range", positive=True)
        self.crop_scale = _range(crop_scale, "crop_scale", positive=True)
        if self.crop_scale[1] > 1:
            raise ValueError("crop_scale specifies retained side length and must be <= 1")
        self.exposure_ev = _range(exposure_ev, "exposure_ev")
        if recipe == "weak" and (
            self.noise_std
            or self.rotation_degrees
            or self.gamma_range != (1.0, 1.0)
            or self.exposure_ev != (0.0, 0.0)
        ):
            raise ValueError("weak requires noise/rotation/exposure disabled and gamma [1,1]")
        self.color_jitter = T.ColorJitter(
            **dict(
                color_jitter
                if color_jitter is not None
                else dict(brightness=0.3, contrast=0.3, saturation=0.25, hue=0.04)
            )
        )

    @staticmethod
    def _uniform(bounds):
        return float(torch.empty(()).uniform_(*bounds).item())

    def _sample_color_jitter(self):
        jitter = self.color_jitter
        return jitter.get_params(jitter.brightness, jitter.contrast, jitter.saturation, jitter.hue)

    @staticmethod
    def _apply_color_jitter(frames, params):
        # Match torchvision ColorJitter, including its sampled operation order.
        if params is None:
            return frames
        order, *factors = params
        transforms = (
            F.adjust_brightness,
            F.adjust_contrast,
            F.adjust_saturation,
            _adjust_hue,
        )
        for index in order:
            index = int(index)
            if factors[index] is not None:
                frames = transforms[index](frames, factors[index])
        return frames

    def _apply_color_stream(self, frames, params):
        if params is None:
            return frames
        jitter, gamma, exposure = params
        frames = self._apply_color_jitter(frames, jitter)
        frames = F.adjust_gamma(frames.clamp(0, 1), gamma)
        return frames * 2**exposure

    def _augment_view(self, video):
        """Return clip, shared color parameters, and the sampled noise gate."""
        frames = torch.from_numpy(np.ascontiguousarray(video)).permute(0, 3, 1, 2).float() / 255
        color_params = None
        if self.recipe == "weak":
            frames = self._crop(frames)
            color_params = self._sample_color_jitter()
            frames = self._apply_color_jitter(frames, color_params)
            return self._uint8(frames), (color_params, 1.0, 0.0), False
        # Compute fill from current only, before corruption or geometric transforms.
        fill = frames[0].mean(dim=(-2, -1)).tolist()
        branch = int(torch.randint(4, ()).item())  # noise, color, both, both
        if branch != 0:
            color_params = self._sample_color_jitter()
            frames = self._apply_color_jitter(frames, color_params)
            gamma = self._uniform(self.gamma_range)
            frames = F.adjust_gamma(frames.clamp(0, 1), gamma)
            exposure = self._uniform(self.exposure_ev)
            frames = frames * 2**exposure
            color_params = (color_params, gamma, exposure)
        if branch != 1 and self.noise_std:
            frames = frames + torch.randn((1, *frames.shape[1:])) * self.noise_std

        frames = self._crop(frames)
        frames = F.rotate(
            frames,
            self._uniform((-self.rotation_degrees, self.rotation_degrees)),
            interpolation=T.InterpolationMode.BILINEAR,
            fill=fill,
        )
        return self._uint8(frames), color_params, branch != 1 and self.noise_std > 0

    def _augment_wrist(self, video, color_params, noise_enabled):
        frames = torch.from_numpy(np.ascontiguousarray(video)).permute(0, 3, 1, 2).float() / 255
        fill = frames[0].mean(dim=(-2, -1)).tolist()
        if self.recipe == "weak":
            frames = self._crop(frames)
            frames = self._apply_color_stream(frames, color_params)
        else:
            frames = self._apply_color_stream(frames, color_params)
            if noise_enabled:
                # One independent noise field per view, shared across its frames.
                frames = frames + torch.randn((1, *frames.shape[1:])) * self.noise_std
            frames = self._crop(frames)
            if self.rotation_degrees:
                frames = F.rotate(
                    frames,
                    self._uniform((-self.rotation_degrees, self.rotation_degrees)),
                    interpolation=T.InterpolationMode.BILINEAR,
                    fill=fill,
                )
        return self._uint8(frames)

    @staticmethod
    def _uint8(frames):
        return (
            (frames.clamp(0, 1) * 255)
            .round()
            .to(torch.uint8)
            .permute(0, 2, 3, 1)
            .numpy()
        )

    def _crop(self, frames):
        if self.crop_scale == (1.0, 1.0):
            return frames
        height, width = frames.shape[-2:]
        scale = self._uniform(self.crop_scale)
        crop_h, crop_w = max(1, round(height * scale)), max(1, round(width * scale))
        top = int(torch.randint(height - crop_h + 1, ()).item())
        left = int(torch.randint(width - crop_w + 1, ()).item())
        frames = F.resized_crop(
            frames,
            top,
            left,
            crop_h,
            crop_w,
            [height, width],
            interpolation=T.InterpolationMode.BILINEAR,
            antialias=True,
        )
        return frames

    def __call__(self, examples):
        result = []
        for example in examples:
            videos = example["video"]
            if not videos:
                raise ValueError("Augmentation requires a primary view, optionally followed by wrist views")
            for video in videos:
                if (
                    not isinstance(video, np.ndarray)
                    or video.dtype != np.uint8
                    or video.ndim != 4
                    or video.shape[-1] != 3
                    or min(video.shape) <= 0
                ):
                    raise ValueError("Augmentation requires nonempty uint8 RGB videos [T,H,W,3]")
            enabled = self.p > 0 and torch.rand(()).item() < self.p
            if enabled:
                primary, color_params, noise_enabled = self._augment_view(videos[0])
                augmented = [primary]
                for video in videos[1:]:
                    if self.wrist_noise_crop_rot:
                        augmented.append(self._augment_wrist(video, color_params, noise_enabled))
                    elif color_params is None:
                        augmented.append(video)
                    else:
                        wrist = torch.from_numpy(np.ascontiguousarray(video))
                        wrist = wrist.permute(0, 3, 1, 2).float() / 255
                        augmented.append(self._uint8(self._apply_color_stream(wrist, color_params)))
                videos = augmented
            else:
                result.append(example)
                continue
            result.append(
                dict(
                    example,
                    video=videos,
                    image=[Image.fromarray(video[0]) for video in videos],
                )
            )
        return result


def collate_augmented(batch, *, collate_fn, augmentation, image_resize=None):
    examples = collate_fn(batch)
    if image_resize is not None:
        examples = image_resize.examples(examples)
    return augmentation(examples) if augmentation is not None else examples


def training_collate(collate_fn, config, image_resize=None):
    """Apply deterministic sizing before optional stochastic augmentation."""
    options = dict(config)
    enabled = options.pop("enabled", False)
    if type(enabled) is not bool:
        raise ValueError("video_augmentation.enabled must be a boolean")
    augmentation = VideoAugmentation(**options) if enabled else None
    if augmentation is None and image_resize is None:
        return collate_fn
    return partial(
        collate_augmented,
        collate_fn=collate_fn,
        augmentation=augmentation,
        image_resize=image_resize,
    )
