"""Vendored LingBot-Vision dense-feature teacher."""

import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms

from model.config import local_checkpoint_path
from model.preprocessing import image_views, spatial_pair, video_clips

from . import backbone

VARIANTS = {
    "small": ("vit_small", 384, True, "mlp"),
    "base": ("vit_base", 768, True, "mlp"),
    "large": ("vit_large", 1024, True, "mlp"),
    "giant": ("vit_giant2", 1536, False, "swiglu"),
}
ALIASES = {
    "s": "small",
    "vits": "small",
    "b": "base",
    "vitb": "base",
    "l": "large",
    "vitl": "large",
    "g": "giant",
    "vitg": "giant",
}


def _variant(value, checkpoint):
    value = str(value or "auto").lower().replace("-", "_")
    if value == "auto":
        tail = str(checkpoint).rstrip("/").split("/")[-1].lower()
        value = next((name for name in VARIANTS if tail.endswith(name)), "large")
    value = ALIASES.get(value, value)
    if value not in VARIANTS:
        raise ValueError(f"Unknown LingBot variant: {value}")
    return value


def _checkpoint(checkpoint, variant):
    path = local_checkpoint_path(checkpoint, name="vision_teacher.checkpoint (LingBot)")
    if path.is_file():
        return path
    filenames = ("model.pt", f"lbotv_vit_{variant}.pt")
    for name in filenames:
        if (path / name).is_file():
            return path / name
    raise FileNotFoundError(f"Missing LingBot weights in {path}; expected one of {filenames}")


def _state_dict(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("teacher", "model_state", "state_dict", "model", "backbone"):
        if isinstance(state, dict) and isinstance(state.get(key), dict):
            state = state[key]
            break
    state = {key.replace("_orig_mod.", ""): value for key, value in state.items()}
    prefixed = {
        key.removeprefix("backbone."): value
        for key, value in state.items()
        if key.startswith("backbone.")
    }
    return prefixed or state


def _load_backbone(checkpoint, variant):
    checkpoint_path = _checkpoint(checkpoint, variant)
    builder, width, qkv_bias, ffn = VARIANTS[variant]
    model = getattr(backbone, builder)(
        img_size=512,
        patch_size=16,
        layerscale_init=1e-5,
        qkv_bias=qkv_bias,
        proj_bias=True,
        ffn_bias=True,
        n_storage_tokens=4,
        norm_layer="layernormbf16",
        ffn_layer=ffn,
        mask_k_bias=True,
        pos_embed_rope_base=100.0,
        pos_embed_rope_normalize_coords="separate",
        pos_embed_rope_rescale_coords=2,
        pos_embed_rope_dtype="fp32",
        drop_path_rate=0.0,
    )
    model.init_weights()
    missing, unexpected = model.load_state_dict(_state_dict(checkpoint_path), strict=False)
    allowed = {"rope_embed.periods"} | {
        f"blocks.{index}.attn.qkv.bias_mask" for index in range(model.n_blocks)
    }
    if set(missing) - allowed or unexpected:
        raise RuntimeError(
            f"LingBot checkpoint mismatch: missing={missing[:5]}, "
            f"unexpected={unexpected[:5]}"
        )
    return model, width


class LingbotVisionTeacher(nn.Module):
    def __init__(self, config):
        super().__init__()
        checkpoint = config.get("checkpoint")
        if not checkpoint:
            raise ValueError("vision_teacher.checkpoint is required for LingBot")
        variant = _variant(config.get("variant", "auto"), checkpoint)
        self.backbone, self.feature_width = _load_backbone(checkpoint, variant)
        self.input_size = spatial_pair(config.input_size, "LingBot input_size")
        self.num_frames = int(config.num_frames)
        self.spatial_shape = tuple(
            side // self.backbone.patch_size for side in self.input_size
        )
        if any(side % self.backbone.patch_size for side in self.input_size):
            raise ValueError("LingBot input_size must be divisible by 16")
        self.transform = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize(
                    self.input_size[0]
                    if self.input_size[0] == self.input_size[1]
                    else self.input_size
                ),
                transforms.CenterCrop(self.input_size),
                transforms.ToTensor(),
                transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
            ]
        )

    def _prepare_pixels(self, frames):
        # Training collate already sizes RGB endpoints. Avoid re-entering PIL
        # and launching per-image CPU tensor operations for this common case.
        # Keep float32 division/subtraction order identical to ToTensor/Normalize.
        if torch.get_default_dtype() == torch.float32 and all(
            frame.dtype == np.uint8 and frame.shape == (*self.input_size, 3)
            for frame in frames
        ):
            pixels = np.stack(frames).transpose(0, 3, 1, 2).astype(np.float32, order="C")
            pixels /= np.float32(255)
            pixels -= np.asarray((0.485, 0.456, 0.406), dtype=np.float32)[None, :, None, None]
            pixels /= np.asarray((0.229, 0.224, 0.225), dtype=np.float32)[None, :, None, None]
            return torch.from_numpy(pixels)
        return torch.stack([self.transform(frame) for frame in frames])

    def _patch_tokens(self, frames):
        parameter = next(self.backbone.parameters())
        pixels = self._prepare_pixels(frames).to(device=parameter.device, dtype=parameter.dtype)
        tokens = self.backbone(pixels, is_training=True)["x_norm_patchtokens"]
        expected = (self.input_size[0] // self.backbone.patch_size) * (self.input_size[1] // self.backbone.patch_size)
        if tokens.shape[1:] != (expected, self.feature_width):
            raise ValueError(f"Unexpected LingBot patch shape: {tuple(tokens.shape)}")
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
