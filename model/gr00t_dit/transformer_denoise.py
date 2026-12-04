# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted for VLD-WAM; upstream terms and notices are retained in LICENSE.
# Expert execution is derived from gr00t_dit/transformer_ff.py.

"""Denoising DiT using the existing FF expert transforms and checkpoint paths."""

import torch

from model.gr00t_dit.transformer_ff import FFDiT, _ExpertBlock


class DenoiseDiT(FFDiT):
    """[clean obs, clean state, noisy dynamics, noisy actions], in model dtype.

    Context experts own observations/dynamics; action experts own state/actions.
    Dynamics preserve the padded observation view/grid order. Boolean masks use
    True for visible/valid. Only noisy dynamics/actions are projected, at full
    depth, with time modulation even when clean-context modulation is disabled.
    """

    def forward(
        self,
        hidden_states,
        encoder_hidden_states,
        timestep,
        *,
        observation_length,
        clean_length,
        action_start,
        attention_mask,
        encoder_attention_mask,
    ):
        batch, length, width = hidden_states.shape
        if (
            width != self.inner_dim
            or not 0 <= observation_length <= clean_length <= action_start <= length
            or length == 0
        ):
            raise ValueError("DENOISE requires ordered clean/dynamics/action boundaries and DiT width")
        if attention_mask.dtype != torch.bool or attention_mask.shape != (batch, length, length):
            raise ValueError("DENOISE attention mask must be bool [B,N,N]")
        if (
            encoder_hidden_states.ndim != 3
            or encoder_hidden_states.shape[0] != batch
            or encoder_attention_mask.dtype != torch.bool
            or encoder_attention_mask.shape != encoder_hidden_states.shape[:2]
        ):
            raise ValueError("DENOISE condition mask must match [B,N_condition]")
        temb = self.timestep_encoder(timestep)
        timestep_mask = torch.arange(length, device=hidden_states.device) >= clean_length
        tokens = hidden_states.contiguous()
        # Pack experts as [obs, noisy dynamics | state, noisy actions].
        # Permute both attention-mask axes and time flags identically.
        if observation_length < clean_length < action_start:
            ids = torch.arange(length, device=tokens.device)
            order = torch.cat(
                (
                    ids[:observation_length],
                    ids[clean_length:action_start],
                    ids[observation_length:clean_length],
                    ids[action_start:],
                )
            )
            tokens = tokens[:, order].contiguous()
            attention_mask = attention_mask[:, order][:, :, order]
            timestep_mask = timestep_mask[order]
        dynamics_start = observation_length
        expert_boundary = observation_length + action_start - clean_length
        condition = dict(
            encoder_hidden_states=encoder_hidden_states.contiguous(),
            attention_mask=encoder_attention_mask,
        )
        for idx, block in enumerate(self.transformer_blocks):
            self_attention = idx % 2 == 1 and self.config.interleave_self_attention
            if isinstance(block, _ExpertBlock):
                tokens = block(
                    tokens,
                    observation_length=expert_boundary,
                    temb=temb,
                    self_attention=self_attention,
                    mask=attention_mask,
                    condition=condition,
                    timestep_mask=timestep_mask,
                )
            elif self_attention:
                tokens = block(
                    tokens,
                    attention_mask=attention_mask,
                    temb=temb,
                    timestep_mask=timestep_mask,
                )
            else:
                tokens = block(tokens, temb=temb, timestep_mask=timestep_mask, **condition)
        return (
            self._project(tokens[:, dynamics_start:expert_boundary], temb, noisy=True),
            self._project(tokens[:, action_start:], temb, action=True),
        )
