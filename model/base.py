"""Shared VLD lifecycle, frozen teachers, and tensor contracts."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf
from PIL import Image
from torchvision import transforms
from transformers import PretrainedConfig, PreTrainedModel

from model.build import build_framework, build_vision_teacher, validate_checkpoint_keys
from model.config import _replace_config_strings, read_model_config, validate_action_model_config
from model.preprocessing import ImageResize, spatial_pair
from model.qwen3_vl.model import Qwen3VLInterface

logger = logging.getLogger(__name__)


def pool_teacher_spatial_tokens(teacher_tokens: torch.Tensor, grid_size, *, source_hw=None):
    """Pool row-major [sum(V),H*W,D] to row-major [sum(V),Gh*Gw,D].

    Rectangular source grids must declare H,W; legacy square callers infer it.
    """
    if teacher_tokens.ndim != 3:
        raise ValueError("teacher_tokens must have shape [sum(V),N,D]")
    num_views, num_tokens, width = teacher_tokens.shape
    if source_hw is None:
        side = math.isqrt(num_tokens)
        source_hw = (side, side)
    source_hw = spatial_pair(source_hw, "teacher source grid")
    if source_hw[0] * source_hw[1] != num_tokens:
        raise ValueError(f"Teacher token count {num_tokens} does not match source grid {source_hw}")
    features = teacher_tokens.transpose(1, 2).reshape(num_views, width, *source_hw)
    pooled = F.adaptive_avg_pool2d(features.float(), spatial_pair(grid_size, "grid_size"))
    return pooled.to(teacher_tokens.dtype).flatten(2).transpose(1, 2)


def _energy_weighted_position_cosine_losses(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Return one target-energy-weighted position cosine loss per view."""
    if prediction.shape != target.shape or prediction.ndim != 3:
        raise ValueError("Cosine prediction/target must have matching [V,K,D] shapes")
    prediction = prediction.float()
    target = target.detach().float()
    position_loss = 1.0 - F.cosine_similarity(
        prediction,
        target,
        dim=-1,
        eps=eps,
    )
    target_energy = target.square().sum(dim=-1)
    return (target_energy * position_loss).sum(dim=-1) / (target_energy.sum(dim=-1).clamp_min(eps))


def energy_weighted_position_cosine_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Average per-position cosine loss using detached target energy as weight.

    Both tensors are ``[sum(V), K, D]``. Each view is reduced independently
    over its ``K`` spatial positions before averaging across views, so the loss
    is invariant to grid size and to a view-wide positive rescaling of target.
    """
    return _energy_weighted_position_cosine_losses(prediction, target, eps=eps).mean()


def pack_tokens(tokens: Sequence[torch.Tensor] | torch.Tensor, view_counts: Sequence[int]):
    """Group per-view [N_v,D] tokens into padded [B,N_max,D] plus a bool mask.

    A dense [sum(V),K,D] tensor is also accepted. Spatial grids must be flattened
    at the predictor boundary. Projection and position embeddings belong upstream.
    """
    if not view_counts or any(count <= 0 for count in view_counts):
        raise ValueError("Every sample must contain at least one view")
    if len(tokens) != sum(view_counts):
        raise ValueError("Token view count does not match view_counts")
    width = tokens[0].shape[-1]
    if any(
        token.ndim != 2 or token.shape[-1] != width or not len(token)
        for token in tokens
    ):
        raise ValueError("Every view must contain nonempty [N,D] tokens with one width")
    sequences, offset = [], 0
    for count in view_counts:
        sequences.append(torch.cat(tuple(tokens[offset : offset + count]), dim=0))
        offset += count
    packed = nn.utils.rnn.pad_sequence(sequences, batch_first=True)
    lengths = torch.tensor(
        [len(sequence) for sequence in sequences], device=packed.device
    )
    mask = torch.arange(packed.shape[1], device=packed.device)[None] < lengths[:, None]
    return packed, mask


def as_optional_tensor(value, *, device, dtype):
    """Convert raw state/batch data, copying read-only arrays before Torch wrapping."""
    if value is None:
        return None
    array = np.asarray(value)
    # MessagePack arrays can view immutable bytes. Torch cannot enforce NumPy's
    # read-only flag when sharing CPU storage, even if a device copy follows.
    if not array.flags.writeable:
        array = array.copy()
    return torch.as_tensor(array, device=device, dtype=dtype)


@dataclass(frozen=True)
class TeacherFeatures:
    """Pooled [sum(V),K,D_teacher] grids; absent outputs are None."""

    current: torch.Tensor | None
    target: torch.Tensor | None


@dataclass(frozen=True)
class TrainingBatch:
    """Validated raw samples; image/video views retain sample-major ordering."""

    examples: List[dict]
    images: list
    videos: list
    instructions: List[str]
    view_counts: tuple[int, ...]

    def tensor(self, key, *, device, dtype):
        return as_optional_tensor(
            [example[key] for example in self.examples],
            device=device,
            dtype=dtype,
        )


class QueryProjector(nn.Module):
    """Normalize ordered Qwen query features [sum(V),K,D_vlm]."""

    def __init__(self, num_grid_tokens, vlm_width):
        super().__init__()
        self.num_grid_tokens = num_grid_tokens
        self.norm = nn.LayerNorm(vlm_width)

    def forward(self, tokens):
        if tokens.ndim != 3 or tokens.shape[1:] != (self.num_grid_tokens, self.norm.normalized_shape[0]):
            raise ValueError("Qwen queries must match [sum(V),K,D_vlm]")
        return self.norm(tokens)


class VLDWAMBase(PreTrainedModel):
    """Shared teacher lifecycle and default Qwen conditioning for VLD policies."""

    def __init__(self, config):
        super().__init__(PretrainedConfig())
        self.config = config
        framework_config = config.framework
        self.image_resize = ImageResize.from_config(framework_config)
        self.image_resize_mode = self.image_resize.mode
        self.with_state = bool(config.datasets.action_data.get("with_state", False))

        teacher_config = framework_config.vision_teacher
        self.teacher_family = str(teacher_config.get("family", "")).lower()
        self.num_frames = int(teacher_config.num_frames)
        self.max_num_views = int(teacher_config.get("max_num_views", 2))
        self.teacher_input_size = spatial_pair(teacher_config.input_size, "vision_teacher.input_size")
        self.separate_forward = bool(teacher_config.get("separate_forward", True))
        self.current_obs_to_dit_input = bool(framework_config.action_model.get("current_obs_to_dit_input", True))
        self._build_vision_teacher(teacher_config)
        self.vision_teacher.requires_grad_(False)
        self.vision_teacher.eval()

        dynamics_config = framework_config.visual_dynamics
        self.grid_size = dynamics_config.get("grid_size", 4)
        self.dynamics_type = dynamics_config.get("derivation", "diff")
        if self.dynamics_type not in {"diff", "goal", "current"}:
            raise ValueError("visual_dynamics.derivation must be diff, goal or current")
        if self.dynamics_type == "current" and framework_config.name != "VLD_WAM_FF":
            raise ValueError("visual_dynamics.derivation: current is only supported by VLD_WAM_FF")
        self._build_conditioner(framework_config)

        action_config = framework_config.action_model
        validate_action_model_config(action_config, num_frames=self.num_frames)
        if self.with_state and int(action_config.get("state_dim", 0)) <= 0:
            raise ValueError("with_state requires a positive action_model.state_dim")
        self.repeated_diffusion_steps = int(action_config.get("repeated_diffusion_steps", 1))
        if self.repeated_diffusion_steps <= 0:
            raise ValueError("repeated_diffusion_steps must be positive")
        self._build_action_model(framework_config)
        self._configure_loss_weights(config)

    @classmethod
    def from_pretrained(cls, pretrained_checkpoint: str, config_path_replacements=None) -> "VLDWAMBase":
        """Restore the configured framework from a checkpoint."""
        checkpoint_path = Path(pretrained_checkpoint)
        model_config, _ = read_model_config(checkpoint_path)
        if config_path_replacements:
            model_config = _replace_config_strings(model_config, config_path_replacements)

        model_config = OmegaConf.create(model_config)
        model = build_framework(cfg=model_config)

        return model.load_checkpoint(checkpoint_path)

    def load_checkpoint(self, checkpoint_path, *, allow_unexpected=False):
        """Load exported weights into this configured model; keep fresh optimizer state."""
        checkpoint_path = Path(checkpoint_path).expanduser()
        checkpoint_state = torch.load(checkpoint_path, map_location="cpu")
        incompatible_keys = self.load_state_dict(checkpoint_state, strict=False)
        validate_checkpoint_keys(self, incompatible_keys, allow_unexpected=allow_unexpected)
        if incompatible_keys.unexpected_keys:
            logger.warning("Skipped checkpoint weights absent from this model: %s", incompatible_keys.unexpected_keys)
        if incompatible_keys.missing_keys:
            logger.info("Allowed missing frozen parameter keys: %s", set(incompatible_keys.missing_keys))

        return self

    def _build_conditioner(self, framework_config):
        vlm_config = framework_config.vlm
        self.vlm = Qwen3VLInterface(vlm_config)
        self.vlm_input_size = spatial_pair(vlm_config.input_size, "vlm.input_size")
        self.vlm_input_transform = (
            transforms.Resize(self.vlm_input_size)
            if self.image_resize_mode in {"force_resize", "gr1_crop_force_resize"}
            else transforms.Compose(
                [transforms.Resize(self.vlm_input_size[0]), transforms.CenterCrop(self.vlm_input_size)]
            )
        )
        self.vlm_width = int(self.vlm.model.config.hidden_size)
        grid_height, grid_width = spatial_pair(self.grid_size, "visual_dynamics.grid_size")
        self.num_grid_tokens = grid_height * grid_width
        # Register view markers before patch queries to retain the trained vocabulary.
        self.dynamics_view_token_strings = [
            f"<|dynamics_view_{view}|>" for view in range(self.max_num_views)
        ]
        self.dynamics_view_token_ids = self._register_dynamics_tokens(self.dynamics_view_token_strings)
        self.dynamics_view_text_prefixes = [
            f"Dynamics of view {view + 1}: " for view in range(self.max_num_views)
        ]
        self.dynamics_patch_token_strings = [
            f"<|dynamics_patch_{patch}|>" for patch in range(self.num_grid_tokens)
        ]
        self.dynamics_patch_token_ids = self._register_dynamics_tokens(self.dynamics_patch_token_strings)
        self.image_token_id = self._resolve_image_token_id()
        self.prompt = vlm_config.prompt
        self.dynamics_projector = QueryProjector(self.num_grid_tokens, self.vlm_width)

    def _check_rectangular_qwen_grid(self, qwen_inputs, view_counts):
        """Reject smart-resize changes to explicitly configured rectangular geometry."""
        if self.vlm_input_size[0] != self.vlm_input_size[1]:
            processor = self.vlm.processor.image_processor
            patch = processor.patch_size
            merge = processor.merge_size
            if any(side % (patch * merge) for side in self.vlm_input_size):
                raise ValueError(f"Rectangular Qwen input dimensions must be divisible by {patch * merge}")
            expected_grid = 1, self.vlm_input_size[0] // patch, self.vlm_input_size[1] // patch
            grids = qwen_inputs["image_grid_thw"].tolist()
            if len(grids) != sum(view_counts) or any(
                tuple(grid) != expected_grid for grid in grids
            ):
                raise ValueError(
                    "Qwen processor resized the configured rectangle; check processor pixel limits and input_size"
                )

    def _register_dynamics_tokens(self, token_strings: Sequence[str]) -> list[int]:
        tokenizer = self.vlm.processor.tokenizer
        vocabulary = tokenizer.get_vocab()
        missing_tokens = [token for token in token_strings if token not in vocabulary]
        if missing_tokens:
            tokenizer.add_tokens(missing_tokens, special_tokens=True)
        embedding_size = self.vlm.model.get_input_embeddings().weight.shape[0]
        if embedding_size < len(tokenizer):
            self.vlm.model.resize_token_embeddings(len(tokenizer))
        token_ids = tokenizer.convert_tokens_to_ids(list(token_strings))
        if any(token_id is None or token_id < 0 for token_id in token_ids):
            raise ValueError("Unable to resolve visual-dynamics token ids")
        if len(set(token_ids)) != len(token_ids):
            raise ValueError("Visual-dynamics tokens must map to distinct vocabulary ids")
        for token, token_id in zip(token_strings, token_ids):
            encoded = tokenizer.encode(token, add_special_tokens=False)
            if encoded != [token_id]:
                raise ValueError(f"Visual-dynamics token {token!r} is not atomic: {encoded}")
        return token_ids

    def _factorized_query(self, view_count: int) -> str:
        """Use an ordinal view prefix followed by the same row-major patch queries."""
        patch_query = "".join(self.dynamics_patch_token_strings)
        return "\n".join(
            self.dynamics_view_text_prefixes[view] + patch_query
            for view in range(view_count)
        )

    def _extract_query_states(
        self,
        input_ids,
        hidden_states,
        sample_index: int,
        view_count: int,
    ):
        """Extract each ordered group of row-major patch-token states."""
        expected_patches = torch.tensor(self.dynamics_patch_token_ids, device=input_ids.device, dtype=input_ids.dtype)
        sample_ids = input_ids[sample_index]
        starts = (
            sample_ids.eq(self.dynamics_patch_token_ids[0])
            .nonzero(as_tuple=False)
            .flatten()
            .tolist()
        )
        if len(starts) != view_count:
            raise ValueError(f"Sample {sample_index} must have {view_count} dynamics patch groups, got {len(starts)}")

        outputs = []
        for view_index, start in enumerate(starts):
            stop = start + self.num_grid_tokens
            actual_patches = sample_ids[start:stop]
            if not torch.equal(actual_patches, expected_patches):
                raise ValueError(
                    f"Sample {sample_index}, view {view_index} dynamics patch "
                    "tokens are missing or out of row-major order"
                )
            outputs.append(hidden_states[sample_index, start:stop])
        return outputs

    def _resolve_image_token_id(self) -> int:
        image_token_id = getattr(self.vlm.model.config, "image_token_id", None)
        if image_token_id is None:
            tokenizer = self.vlm.processor.tokenizer
            image_token_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
            if image_token_id == tokenizer.unk_token_id:
                raise ValueError("Qwen image placeholder token could not be resolved")
        return int(image_token_id)

    def _encode_condition(self, batch_images, instructions, view_counts):
        if len(batch_images) != len(instructions):
            raise ValueError(
                "images and instructions must have the same batch size, got "
                f"{len(batch_images)} and {len(instructions)}"
            )

        messages = []
        for images, instruction, view_count in zip(batch_images, instructions, view_counts):
            content = [
                {"type": "image", "image": self.vlm_input_transform(image)}
                for image in images
            ]
            prompt = self.prompt.replace("{instruction}", instruction)
            content.append({"type": "text", "text": prompt})
            query = self._factorized_query(view_count)
            messages.append(
                [
                    {"role": "user", "content": content},
                    {"role": "assistant", "content": [{"type": "text", "text": query}]},
                ]
            )

        qwen_inputs = self.vlm.processor.apply_chat_template(
            messages,
            tokenize=True,
            padding=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )

        self._check_rectangular_qwen_grid(qwen_inputs, view_counts)
        input_ids = qwen_inputs["input_ids"]
        image_lengths = (
            qwen_inputs["image_grid_thw"].prod(dim=-1)
            // self.vlm.model.visual.spatial_merge_size**2
        ).tolist()
        qwen_inputs = qwen_inputs.to(self.vlm.model.device)
        outputs, image_features = self.vlm.forward_with_image_features(
            image_token_lengths=image_lengths,
            **qwen_inputs,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
        )
        if len(image_features) != sum(view_counts):
            raise ValueError("Qwen merger image count does not match view counts")
        hidden_states = outputs.hidden_states[-1]

        dynamics_outputs = []
        image_offset = 0
        for sample_index, view_count in enumerate(view_counts):
            dynamics_outputs.extend(
                self._extract_query_states(
                    input_ids,
                    hidden_states,
                    sample_index,
                    view_count,
                )
            )

            image_mask = input_ids[sample_index].eq(self.image_token_id)
            if not image_mask.any():
                raise ValueError(f"Sample {sample_index} contains no Qwen image placeholder tokens")
            image_token_count = int(image_mask.sum().item())
            expected_tokens = sum(
                len(feature)
                for feature in image_features[image_offset : image_offset + view_count]
            )
            image_offset += view_count
            if image_token_count != expected_tokens:
                raise ValueError(
                    f"Sample {sample_index} has {image_token_count} image "
                    "placeholders but the captured visual merger returned "
                    f"{expected_tokens} tokens"
                )

        return self.dynamics_projector(torch.stack(dynamics_outputs, dim=0))

    def _build_action_model(self, framework_config):
        config = framework_config.action_model
        if (
            config.get("backend", "gr00t") != "gr00t"
            or config.get("architecture", "dynamics_action") != "dynamics_action"
        ):
            raise ValueError("FF/DENOISE require the GR00T dynamics_action policy")
        self.action_model = self._build_gr00t_head(config)
        self._build_policy_adapters(config)

    def _build_gr00t_head(self, config):
        raise NotImplementedError

    def _build_policy_adapters(self, config):
        """Project Qwen context and frozen current features to policy widths."""
        width = int(config.condition_width)
        self.dynamics_adapter = (
            nn.Identity()
            if self.vlm_width == width
            else nn.Linear(self.vlm_width, width)
        )
        self.observation_adapter = None
        if self.current_obs_to_dit_input:
            self.observation_adapter = nn.Sequential(
                nn.LayerNorm(self.teacher_width),
                nn.Linear(self.teacher_width, self.action_model.input_embedding_dim),
            )

    def _build_vision_teacher(self, teacher_config):
        self.vision_teacher = build_vision_teacher(teacher_config)
        self.teacher_width = int(self.vision_teacher.feature_width)

    @torch.no_grad()
    def _encode_teacher(self, view_counts, *, videos=None, images=None):
        """Encode and pool teacher grids through the common teacher interface."""
        if (videos is None) == (images is None):
            raise ValueError("Provide exactly one of videos or images")
        if self.image_resize_mode in {"force_resize", "gr1_crop_force_resize"}:
            # Preserve the complete RGB frame for every teacher consumer, with
            # identical geometry for current images and all clip timesteps.
            size = self.teacher_input_size[::-1]  # PIL expects W,H

            def resize(image):
                image = (
                    image if isinstance(image, Image.Image) else Image.fromarray(image)
                )
                return image.resize(size, Image.Resampling.BILINEAR)

            if images is not None:
                images = [[resize(image) for image in sample] for sample in images]
            else:
                videos = [
                    [
                        np.stack([np.asarray(resize(frame)) for frame in clip])
                        for clip in sample
                    ]
                    for sample in videos
                ]
        if images is not None:
            current = self.vision_teacher.encode_current_images(images, view_counts)
            target = None
        else:
            current, target = self.vision_teacher.derive_feature_pair(videos, view_counts, self.dynamics_type)
        source_hw = getattr(self.vision_teacher, "spatial_shape", None)

        def pool(tokens):
            return (
                pool_teacher_spatial_tokens(tokens, self.grid_size, source_hw=source_hw).detach()
                if tokens is not None
                else None
            )

        return TeacherFeatures(pool(current), pool(target))

    def _configure_loss_weights(self, config):
        weights = config.trainer.loss_weights
        self.action_weight = float(weights.action)
        self.latent_weight = float(weights.latent)

    def train(self, mode: bool = True):
        super().train(mode)
        self.vision_teacher.eval()
        return self

    def _validate_examples(self, examples):
        if not examples:
            raise ValueError("forward requires a non-empty robot batch")
        required = {"image", "video", "lang", "video_is_pad", "action", "action_is_pad"}
        if self.with_state:
            required.add("state")
        for sample_index, example in enumerate(examples):
            missing = required - example.keys()
            if missing:
                raise KeyError(f"Example {sample_index} is missing keys: {sorted(missing)}")
            view_count = len(example["image"])
            if len(example["video"]) != view_count:
                raise ValueError("Image and video view counts must match")
            if not 1 <= view_count <= self.max_num_views:
                raise ValueError(
                    f"Example {sample_index} has {view_count} views; expected "
                    f"1 to {self.max_num_views}"
                )
        has_states = ["state" in example for example in examples]
        if len(set(has_states)) != 1:
            raise ValueError("All examples must agree on state availability")
        return has_states[0]

    def _compute_smooth_l1_alignment_loss(self, prediction, target):
        """FP32 Smooth L1 on corresponding teacher-space [sum(V),K,D] tokens."""
        if prediction.shape != target.shape or prediction.ndim != 3:
            raise ValueError("Alignment prediction/target must have matching [V,K,D] shapes")
        return F.smooth_l1_loss(prediction.float(), target.detach().float())

    def _validate_observation_batch(self, batch_images, instructions):
        if not batch_images:
            raise ValueError("Inference requires a non-empty image batch")
        if len(batch_images) != len(instructions):
            raise ValueError("Image and instruction batch sizes must match")
        view_counts = tuple(len(images) for images in batch_images)
        for sample_index, view_count in enumerate(view_counts):
            if not 1 <= view_count <= self.max_num_views:
                raise ValueError(
                    f"Sample {sample_index} has {view_count} views; expected "
                    f"1 to {self.max_num_views}"
                )
        return view_counts

    def _resize_action_observations(self, images, videos=None):
        # Collated training diagnostics skip this shared raw-input transform.
        resize = self.image_resize
        return (
            (images, videos) if resize is None else resize.observations(images, videos)
        )
