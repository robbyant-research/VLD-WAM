"""Align action-DiT observation outputs to teacher dynamics; actions use flow matching."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from model.base import (
    TrainingBatch,
    VLDWAMBase,
    as_optional_tensor,
    energy_weighted_position_cosine_loss,
    pack_tokens,
)
from model.gr00t_dit.action_head import DynamicsFeedForwardActionHead, DynamicsPolicyInputs


@dataclass(frozen=True)
class DiTDynamicsTraining:
    """One robot batch, expanded only after Qwen/teacher computation."""

    batch: TrainingBatch
    inputs: DynamicsPolicyInputs
    target: torch.Tensor | None  # [sum(V),K,D_teacher]; None for the VLA baseline
    actions: torch.Tensor
    action_is_pad: torch.Tensor
    repeat: int


class VLD_WAM_FF(VLDWAMBase):
    """Predict teacher dynamics from observation tokens and learn action flow."""

    def _build_gr00t_head(self, config):
        self._configure_alignment_loss(self.config.framework.visual_dynamics)
        return DynamicsFeedForwardActionHead(config, self.teacher_width)

    def _policy_inputs(self, images, instructions, view_counts, current, state=None):
        queries = self._encode_condition(images, instructions, view_counts)
        if not torch.is_autocast_enabled(queries.device.type):
            queries = queries.to(dtype=self.action_model.dtype)
        condition = self.dynamics_adapter(queries)
        condition, condition_mask = pack_tokens(condition, view_counts)
        if self.current_obs_to_dit_input:
            expected = (sum(view_counts), self.num_grid_tokens, self.teacher_width)
            if current is None or current.shape != expected:
                raise ValueError(f"Teacher current features must have shape {expected}")
            observations, observation_mask = pack_tokens(current, view_counts)
            observations = self.observation_adapter(
                observations.to(device=condition.device, dtype=self.observation_adapter[1].weight.dtype)
            )
        else:
            observations = condition.new_empty(len(images), 0, self.action_model.input_embedding_dim)
            observation_mask = torch.zeros(len(images), 0, device=condition.device, dtype=torch.bool)
        state = as_optional_tensor(state, device=condition.device, dtype=observations.dtype)
        if state is not None and (
            self.action_model.state_encoder is None
            or state.ndim != 3
            or state.shape[0] != len(images)
            or state.shape[-1] != self.action_model.state_dim
        ):
            raise ValueError("State must match configured [B,N_state,D_state]")
        return DynamicsPolicyInputs(condition, condition_mask, observations, observation_mask, state)

    def _prepare_dit_training(self, examples):
        has_states = self._validate_examples(examples)
        batch = TrainingBatch(
            examples,
            [e["image"] for e in examples],
            [e["video"] for e in examples],
            [e["lang"] for e in examples],
            tuple(len(e["image"]) for e in examples),
        )
        current = target = None
        if self.current_obs_to_dit_input:
            if self.dynamics_type == "current":
                current = self._encode_teacher(batch.view_counts, images=batch.images).current
                target = current.detach()
            else:
                teacher = self._encode_teacher(batch.view_counts, videos=batch.videos)
                current, target = teacher.current, teacher.target
                if self.teacher_family == "vggt" and not self.separate_forward:
                    current = self._encode_teacher(batch.view_counts, images=batch.images).current
            if target is None:
                raise ValueError("Dynamics supervision requires a teacher target")
        inputs = self._policy_inputs(
            batch.images,
            batch.instructions,
            batch.view_counts,
            current,
            [e["state"] for e in examples] if has_states else None,
        )
        if target is not None:
            target = target.detach().to(device=inputs.condition.device)
            if target.shape != (sum(batch.view_counts), self.num_grid_tokens, self.teacher_width):
                raise ValueError("Teacher target must match current view/grid layout")
        actions = batch.tensor("action", device=inputs.condition.device, dtype=torch.float32)
        mask = batch.tensor("action_is_pad", device=inputs.condition.device, dtype=torch.bool)
        expected = len(examples), self.action_model.action_horizon, self.action_model.action_dim
        if actions.shape != expected or mask.shape != expected[:2]:
            raise ValueError(f"Actions must have shape {expected} and action_is_pad {expected[:2]}")
        repeat = self.repeated_diffusion_steps
        return DiTDynamicsTraining(
            batch,
            inputs.repeat(repeat),
            target,
            actions.repeat(repeat, 1, 1),
            mask.repeat(repeat, 1),
            repeat,
        )

    def _weighted_dit_losses(self, action_loss, dynamics_loss, dynamics_metrics):
        losses = dict(dynamics_metrics)
        if dynamics_loss is not None:
            losses.update(latent_loss=dynamics_loss * self.latent_weight, latent_loss_raw_metric=dynamics_loss.detach())
        if action_loss is not None:
            losses.update(action_loss=action_loss * self.action_weight, action_loss_raw_metric=action_loss.detach())
        return losses

    @torch.inference_mode()
    def predict_action(
        self,
        batch_images,
        instructions,
        state=None,
        batch_videos=None,
        *,
        observations_resized=False,
    ):
        """Current-only inference; optional eval videos never condition actions."""
        if not observations_resized:
            batch_images, _ = self._resize_action_observations(batch_images)
        view_counts = self._validate_observation_batch(batch_images, instructions)
        if self.with_state and state is None:
            raise ValueError("Action inference requires state when with_state is enabled")
        current = (
            self._encode_teacher(view_counts, images=batch_images).current
            if self.current_obs_to_dit_input
            else None
        )
        inputs = self._policy_inputs(batch_images, instructions, view_counts, current, state)
        actions = self.action_model.predict_action(inputs)
        return {"normalized_actions": actions.detach().float().cpu().numpy()}

    def _configure_alignment_loss(self, config):
        self.alignment_loss_type = config.get("loss_type", "hybrid")
        if self.alignment_loss_type not in {"smooth_l1", "cosine", "hybrid"}:
            raise ValueError("Dynamics loss_type must be smooth_l1, cosine, or hybrid")
        self.alignment_cosine_weight = float(config.get("cosine_loss_weight", 1.0))
        self.secondary_view_weight = float(config.get("secondary_view_weight", 1.0))
        if any(
            not math.isfinite(w) or w < 0
            for w in (self.alignment_cosine_weight, self.secondary_view_weight)
        ):
            raise ValueError("Dynamics cosine and secondary-view weights must be finite and nonnegative")

    def _view_weighted_alignment_loss(self, prediction, target, view_counts):
        """Reduce sample-major [sum(V),K,D] grids with primary:secondary = 1:w.

        Every non-primary view shares w. Single-view batches and w=1 preserve
        the original reduction. Nonuniform weighting requires uniform view
        counts; repeats retain sample-major order.
        """
        if self.secondary_view_weight == 1.0 or (
            view_counts and all(v == 1 for v in view_counts)
        ):
            return self._alignment_loss(prediction, target)
        if (
            not view_counts
            or len(set(view_counts)) != 1
            or view_counts[0] < 1
            or sum(view_counts) != len(prediction)
        ):
            raise ValueError("FF secondary_view_weight != 1 requires uniform valid view counts")
        num_views = view_counts[0]
        primary_weight = 1.0 / (1.0 + (num_views - 1) * self.secondary_view_weight)
        weights = (primary_weight,) + (self.secondary_view_weight * primary_weight,) * (num_views - 1)
        loss = prediction.new_zeros((), dtype=torch.float32)
        metrics = {}
        for view, weight in enumerate(weights):
            view_loss, components = self._alignment_loss(prediction[view::num_views], target[view::num_views])
            loss = loss + weight * view_loss
            for key, value in components.items():
                metrics[key] = metrics.get(key, 0.0) + weight * value
            metrics[f"latent_view_{view}_loss_raw_metric"] = view_loss.detach()
        return loss, metrics

    def _alignment_loss(self, prediction, target):
        metrics = {}
        loss = prediction.new_zeros((), dtype=torch.float32)
        if self.alignment_loss_type != "cosine":
            smooth_l1_loss = self._compute_smooth_l1_alignment_loss(prediction, target)
            loss = smooth_l1_loss
            metrics["latent_smooth_l1_loss_raw_metric"] = smooth_l1_loss.detach()
        if self.alignment_loss_type != "smooth_l1":
            cosine_loss = energy_weighted_position_cosine_loss(prediction, target)
            loss = loss + self.alignment_cosine_weight * cosine_loss
            metrics["latent_cosine_loss_raw_metric"] = cosine_loss.detach()
        return loss, metrics

    def _dynamics_alignment_loss(self, prepared, prediction):
        # Remove view padding and align all diffusion repeats together.
        per_view = torch.cat(
            [
                sample[: views * self.num_grid_tokens].reshape(views, self.num_grid_tokens, self.teacher_width)
                for sample, views in zip(prediction, prepared.batch.view_counts * prepared.repeat)
            ]
        )
        return self._view_weighted_alignment_loss(
            per_view,
            prepared.target.repeat(prepared.repeat, 1, 1),
            prepared.batch.view_counts * prepared.repeat,
        )

    def forward(self, examples, **kwargs):
        prepared = self._prepare_dit_training(examples)
        output = self.action_model(prepared.inputs, actions=prepared.actions, action_is_pad=prepared.action_is_pad)
        if prepared.target is None:
            return self._weighted_dit_losses(output.action_loss, None, {})
        loss, metrics = self._dynamics_alignment_loss(prepared, output.dynamics_prediction)
        return self._weighted_dit_losses(output.action_loss, loss, metrics)
