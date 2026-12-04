# SPDX-License-Identifier: Apache-2.0
# Adapted for VLD-WAM; upstream terms and notices are retained in LICENSE.
# Copyright 2025 NVIDIA Corp. and affiliates. All rights reserved.
# Modified by [Junqiu YU/ Fudan University] in [2025].
# Modification: [rm and add some connect adapter to match with starVLA, e.g., "rm "].
# Action repeat is inspired by CogACT.

"""Shared flow-matching action head and the FF/DENOISE dynamics objectives."""

from __future__ import annotations

from dataclasses import dataclass, fields

import torch
from torch import nn
from torch.distributions import Beta
from torch.nn import functional as F

from model.gr00t_dit.action_encoder import ActionEncoder
from model.gr00t_dit.transformer_denoise import DenoiseDiT
from model.gr00t_dit.transformer_ff import FFDiT


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        return self.layer2(F.relu(self.layer1(x)))


DIT_CONFIGS = {
    "DiT-B": {"input_embedding_dim": 768, "attention_head_dim": 64, "num_attention_heads": 12},
    "DiT-L": {"input_embedding_dim": 1536, "attention_head_dim": 48, "num_attention_heads": 32},
}


@dataclass(frozen=True)
class DynamicsPolicyInputs:
    """Padded inputs, sample-major; masks are bool, True means valid.

    Condition [B,N_q,D_condition], observations [B,N_obs,D_dit], optional
    normalized state [B,N_state,D_state].
    Observation tokens retain view-major,
    row-major teacher order, and N_obs is max(V_b) * grid_height * grid_width.
    """

    condition: torch.Tensor
    condition_mask: torch.Tensor
    observations: torch.Tensor
    observation_mask: torch.Tensor
    state: torch.Tensor | None = None

    def repeat(self, count: int) -> DynamicsPolicyInputs:
        if count == 1:
            return self
        repeated = {}
        for field in fields(self):
            value = getattr(self, field.name)
            repeated[field.name] = (
                value.repeat(count, *([1] * (value.ndim - 1)))
                if value is not None
                else None
            )
        return DynamicsPolicyInputs(**repeated)


@dataclass(frozen=True)
class DynamicsActionHeadOutput:
    """Unweighted losses and optional [B,N_obs,D_teacher] FF prediction."""

    action_loss: torch.Tensor | None = None
    dynamics_loss: torch.Tensor | None = None
    dynamics_prediction: torch.Tensor | None = None


@dataclass(frozen=True)
class _TokenOutputs:
    observations: torch.Tensor | None
    dynamics: torch.Tensor
    actions: torch.Tensor


class FlowmatchingDynamicsActionHead(nn.Module):
    """Shared parameter construction, token execution, and action sampling."""

    action_attend_dynamics = False

    def __init__(self, config, teacher_width):
        super().__init__()
        self.hidden_size = config.hidden_size
        model_type = config.get("type", config.get("action_model_type"))
        if model_type not in DIT_CONFIGS:
            raise ValueError(
                f"Unsupported action_model.type {model_type!r}; "
                f"expected one of {sorted(DIT_CONFIGS)}"
            )
        action_model_cfg = DIT_CONFIGS[model_type]

        self.input_embedding_dim = action_model_cfg["input_embedding_dim"]
        diffusion_model_cfg = {
            key: value
            for key, value in action_model_cfg.items()
            if key != "input_embedding_dim"
        }
        diffusion_model_cfg.update(dict(config.diffusion_model_cfg))
        diffusion_model_cfg["cross_attention_dim"] = config.condition_width
        output_dim = diffusion_model_cfg.get("output_dim")
        if output_dim != self.hidden_size:
            raise ValueError(
                "action_model.hidden_size must equal diffusion_model_cfg.output_dim "
                f"for the action decoder, got {self.hidden_size} and {output_dim}"
            )
        self.model = self._build_dit(diffusion_model_cfg)
        self.action_dim = config.action_dim
        self.action_horizon = config.action_horizon
        self.state_dim = config.state_dim
        self.cross_attention_dim = config.condition_width
        self.num_inference_timesteps = config.num_inference_timesteps
        if self.num_inference_timesteps <= 0:
            raise ValueError("num_inference_timesteps must be positive")

        self.state_encoder = (
            MLP(input_dim=config.state_dim, hidden_dim=self.hidden_size, output_dim=self.input_embedding_dim)
            if config.state_dim
            else None
        )

        self.action_encoder = ActionEncoder(action_dim=config.action_dim, hidden_size=self.input_embedding_dim)
        self.action_decoder = MLP(input_dim=self.hidden_size, hidden_dim=self.hidden_size, output_dim=self.action_dim)

        self.context_causal_action_attention = bool(config.get("context_causal_action_attention", False))
        if config.get("use_future_tokens", False):
            raise ValueError("Future-token action heads are not part of the released models")

        self.add_pos_embed = config.add_pos_embed
        if self.add_pos_embed:
            self.position_embedding = nn.Embedding(config.max_seq_len, self.input_embedding_dim)
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

        self.beta_dist = Beta(config.noise_beta_alpha, config.noise_beta_beta)
        self.num_timestep_buckets = config.num_timestep_buckets
        self.noise_s = config.noise_s
        self.config = config
        if not self.context_causal_action_attention:
            raise ValueError("FF and DENOISE require context_causal_action_attention=True")
        self.teacher_width = int(teacher_width)

    def sample_time(self, batch_size, device, dtype):
        sample = self.beta_dist.sample([batch_size]).to(device, dtype=dtype)
        return self.noise_s * (1 - sample)

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype

    def _run_dit(
        self,
        inputs,
        timesteps,
        *,
        noisy_actions=None,
        noisy_dynamics=None,
        **dit_kwargs,
    ):
        """Run [clean obs, clean state, noisy dynamics?, noisy actions?]."""
        parts = [inputs.observations]
        masks = [inputs.observation_mask]
        if inputs.state is not None:
            parts.append(self.state_encoder(inputs.state.to(dtype=self.dtype)))
            masks.append(torch.ones(inputs.state.shape[:2], device=timesteps.device, dtype=torch.bool))
        clean_length = sum(part.shape[1] for part in parts)
        dynamics_length = 0
        if noisy_dynamics is not None:
            parts.append(self.dynamics_encoder(noisy_dynamics.to(dtype=self.dtype), timesteps))
            masks.append(inputs.observation_mask)
            dynamics_length = noisy_dynamics.shape[1]
        action_start = clean_length + dynamics_length
        if noisy_actions is not None:
            action_tokens = self.action_encoder(noisy_actions.to(dtype=self.dtype), timesteps)
            if self.add_pos_embed:
                ids = torch.arange(action_tokens.shape[1], device=timesteps.device)
                action_tokens = action_tokens + self.position_embedding(ids)[None]
            parts.append(action_tokens)
            masks.append(torch.ones(noisy_actions.shape[:2], device=timesteps.device, dtype=torch.bool))
        tokens = torch.cat(parts, dim=1)
        valid = torch.cat(masks, dim=1)
        visible = torch.ones(tokens.shape[1], tokens.shape[1], device=tokens.device, dtype=torch.bool)
        visible[:clean_length, clean_length:] = False
        visible[clean_length:action_start, action_start:] = False
        if not self.action_attend_dynamics:
            visible[action_start:, clean_length:action_start] = False
        return self._dit_forward(
            hidden_states=tokens,
            encoder_hidden_states=inputs.condition,
            timestep=timesteps,
            attention_mask=visible[None] & valid[:, None, :],
            encoder_attention_mask=inputs.condition_mask,
            observation_length=inputs.observations.shape[1],
            clean_length=clean_length,
            action_start=action_start,
            **dit_kwargs,
        )

    def _training_time(self, inputs):
        t = self.sample_time(inputs.condition.shape[0], inputs.condition.device, torch.float32)
        return t[:, None, None], (t * self.num_timestep_buckets).long()

    @staticmethod
    def _noise_target(target, t):
        if target is None:
            return None, None
        target = target.detach().float()
        noise = torch.randn_like(target)
        return (1 - t) * noise + t * target, target - noise

    def _action_loss(self, output, velocity, action_is_pad):
        prediction = self.action_decoder(output.actions)
        loss = (prediction.float() - velocity).square().mean(dim=-1)
        if action_is_pad is None:
            return loss.mean()
        # Preserve equal weight per sample, independently of valid chunk length.
        valid = ~action_is_pad
        return ((loss * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1)).mean()

    def _run_inference_dit(self, inputs, timesteps, *, noisy_actions, noisy_dynamics, kv_cache=None):
        return self._run_dit(
            inputs,
            timesteps,
            noisy_actions=noisy_actions,
            noisy_dynamics=noisy_dynamics,
        )

    @torch.no_grad()
    def predict_action(self, inputs: DynamicsPolicyInputs, *, use_kv_cache=True):
        """Sample actions; reuse fixed FF context in eval when supported.

        Set use_kv_cache=False for the original execution path. Cache lifetime
        is one call; training and unsupported architectures retain that path.
        """
        batch = inputs.condition.shape[0]
        actions = torch.randn(batch, self.action_horizon, self.action_dim, device=inputs.condition.device)
        dynamics = (
            torch.randn(
                batch,
                inputs.observations.shape[1],
                self.teacher_width,
                device=actions.device,
            )
            if self.action_attend_dynamics
            else None
        )
        # Request-local only: never reuse conditioning from a previous observation.
        kv_cache = (
            []
            if (
                use_kv_cache
                and not self.training
                and not self.action_attend_dynamics
                and self.num_inference_timesteps > 1
                and type(self.model) is FFDiT
                and self.model.supports_kv_cache
            )
            else None
        )
        dt = 1.0 / self.num_inference_timesteps
        for step in range(self.num_inference_timesteps):
            timesteps = torch.full(
                (batch,),
                int(step * dt * self.num_timestep_buckets),
                device=actions.device,
                dtype=torch.long,
            )
            output = self._run_inference_dit(
                inputs,
                timesteps,
                noisy_actions=actions,
                noisy_dynamics=dynamics,
                kv_cache=kv_cache,
            )
            actions = actions + dt * self.action_decoder(output.actions).float()
            if dynamics is not None:
                dynamics = dynamics + dt * self.dynamics_decoder(output.dynamics).float()
        return actions


class DynamicsFeedForwardActionHead(FlowmatchingDynamicsActionHead):
    """Predict teacher dynamics from clean-observation DiT outputs; denoise actions."""

    def __init__(self, config, teacher_width):
        super().__init__(config, teacher_width)
        self.alignment_head = nn.Linear(self.hidden_size, self.teacher_width)

    def _build_dit(self, diffusion_model_cfg):
        return FFDiT(**diffusion_model_cfg)

    def _dit_forward(self, *, action_start, **kwargs):
        output = self.model(**kwargs)
        return _TokenOutputs(output.alignment_tokens, output.action_tokens[:, :0], output.action_tokens)

    def _run_inference_dit(self, inputs, timesteps, *, noisy_actions, noisy_dynamics, kv_cache=None):
        return self._run_dit(
            inputs,
            timesteps,
            noisy_actions=noisy_actions,
            noisy_dynamics=noisy_dynamics,
            return_alignment=False,
            kv_cache=kv_cache,
        )

    def forward(self, inputs, *, actions, action_is_pad=None):
        t, timesteps = self._training_time(inputs)
        noisy_actions, velocity = self._noise_target(actions, t)
        output = self._run_dit(inputs, timesteps, noisy_actions=noisy_actions)
        return DynamicsActionHeadOutput(
            action_loss=self._action_loss(output, velocity, action_is_pad),
            dynamics_prediction=(
                self.alignment_head(output.observations)
                if output.observations is not None
                else None
            ),
        )


def _masked_velocity_loss(prediction, target, valid):
    """FP32 per-token MSE, averaged over valid tokens (not padded slots)."""
    per_token = (prediction.float() - target.detach().float()).square().mean(dim=-1)
    return per_token.masked_fill(~valid, 0).sum() / valid.sum().clamp_min(1)


class DynamicsDenoisingActionHead(FlowmatchingDynamicsActionHead):
    """Naive joint teacher-dynamics/action velocity prediction, shared time."""

    def __init__(self, config, teacher_width):
        super().__init__(config, teacher_width)
        self.action_attend_dynamics = config.get("action_attend_dynamics", True)
        self.dynamics_encoder = ActionEncoder(self.teacher_width, self.input_embedding_dim)
        self.dynamics_decoder = MLP(self.hidden_size, self.hidden_size, self.teacher_width)

    def _build_dit(self, diffusion_model_cfg):
        return DenoiseDiT(**diffusion_model_cfg)

    def _dit_forward(self, *, observation_length, clean_length, action_start, **kwargs):
        dynamics, actions = self.model(
            observation_length=observation_length,
            clean_length=clean_length,
            action_start=action_start,
            **kwargs,
        )
        return _TokenOutputs(None, dynamics, actions)

    def forward(
        self,
        inputs,
        *,
        dynamics_target,
        actions,
        action_is_pad=None,
    ):
        t, timesteps = self._training_time(inputs)
        noisy_dynamics, dynamics_velocity = self._noise_target(dynamics_target, t)
        noisy_actions, action_velocity = self._noise_target(actions, t)
        output = self._run_dit(
            inputs,
            timesteps,
            noisy_actions=noisy_actions,
            noisy_dynamics=noisy_dynamics,
        )
        return DynamicsActionHeadOutput(
            action_loss=self._action_loss(output, action_velocity, action_is_pad),
            dynamics_loss=_masked_velocity_loss(
                self.dynamics_decoder(output.dynamics),
                dynamics_velocity,
                inputs.observation_mask,
            ),
        )
