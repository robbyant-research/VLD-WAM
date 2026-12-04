# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted for VLD-WAM; upstream terms and notices are retained in LICENSE.
# Expert attention and output execution are derived from gr00t_dit/transformer.py.

"""Configurable shared DiT layers and visual/action experts with joint self-attention.

Clean visual/state tokens do not receive flow-time modulation. Actions read clean
features through causal attention; the teacher-space head supplies supervision only.
"""

from copy import deepcopy
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from model.gr00t_dit.transformer import DiT


@dataclass(frozen=True)
class FFDiTOutput:
    action_tokens: torch.Tensor  # [B,N_action,D_output], final depth
    alignment_tokens: torch.Tensor | None  # [B,N_obs,D_output], absent when not requested or no obs


def _attention_input(block, tokens, temb, timestep_mask=None):
    tokens = (
        block.norm1(tokens, temb, timestep_mask)
        if block.norm_type == "ada_norm"
        else block.norm1(tokens)
    )
    return block.pos_embed(tokens) if block.pos_embed is not None else tokens


def _finish_block(block, tokens, attention_output):
    if block.final_dropout is not None:
        attention_output = block.final_dropout(attention_output)
    tokens = tokens + attention_output
    return tokens + block.ff(block.norm3(tokens))


class _ExpertBlock(nn.Module):
    """Separate token transforms; MoT self-attention joins expert-projected Q/K/V.

    The context expert owns observations; the action expert owns state + actions.
    Both experts retain the common Qwen condition.
    Experts start from identical random weights, with independent parameter storage.
    """

    def __init__(self, block):
        super().__init__()
        self.context = block
        self.action = deepcopy(block)

    def forward(
        self,
        tokens,
        *,
        observation_length,
        temb,
        self_attention,
        mask,
        condition,
        timestep_mask=None,
    ):
        observations = tokens[:, :observation_length]
        controls = tokens[:, observation_length:]
        observation_time = (
            None if timestep_mask is None else timestep_mask[:observation_length]
        )
        control_time = (
            None if timestep_mask is None else timestep_mask[observation_length:]
        )
        if observation_length == 0:
            if self_attention:
                return self.action(tokens, attention_mask=mask, temb=temb, timestep_mask=control_time)
            return self.action(tokens, temb=temb, timestep_mask=control_time, **condition)
        if not self_attention:
            observations = self.context(observations, temb=temb, timestep_mask=observation_time, **condition)
            if controls.shape[1]:
                controls = self.action(controls, temb=temb, timestep_mask=control_time, **condition)
            return torch.cat((observations, controls), dim=1)

        observation_norm = _attention_input(self.context, observations, temb, observation_time)
        if not controls.shape[1]:
            return _finish_block(self.context, observations, self.context.attn1(observation_norm, attention_mask=mask))

        control_norm = _attention_input(self.action, controls, temb, control_time)
        experts = (self.context.attn1, self.action.attn1)
        norms = (observation_norm, control_norm)
        query, key, value = (
            torch.cat(
                [getattr(expert, projection)(x) for expert, x in zip(experts, norms)],
                dim=1,
            )
            for projection in ("to_q", "to_k", "to_v")
        )
        batch, length, width = query.shape
        heads = self.context.num_attention_heads
        head_width = self.context.attention_head_dim
        if width != heads * head_width:
            raise ValueError("Expert Q/K/V widths must match the common attention head layout")
        query, key, value = (
            x.reshape(batch, length, heads, head_width).transpose(1, 2)
            for x in (query, key, value)
        )
        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=mask[:, None],
            dropout_p=0.0,
        )
        attended = attended.transpose(1, 2).reshape(batch, length, width)
        observation_attention, control_attention = (
            expert.to_out[1](expert.to_out[0](x))
            for expert, x in zip(experts, (attended[:, :observation_length], attended[:, observation_length:]))
        )
        return torch.cat(
            (
                _finish_block(self.context, observations, observation_attention),
                _finish_block(self.action, controls, control_attention),
            ),
            dim=1,
        )


class FFDiT(DiT):
    """Align final visual features and predict action velocities.

    shared_layers=0 uses experts at every layer; shared_layers=num_layers shares
    all transformer blocks. A negative value counts backwards from the final depth:
    the paper's 16 blocks and -4 setting give 12 shared blocks and four expert blocks.
    Parameter names match training checkpoints; clean prefix K/V can be reused.
    """

    def __init__(self, *, shared_layers=-4, **dit_config):
        depth = dit_config.get("num_layers", 12)
        if type(depth) is not int or depth <= 1 or type(shared_layers) is not int:
            raise ValueError("DiT depth and shared_layers must be integers with depth > 1")
        shared_layers = depth + shared_layers if shared_layers < 0 else shared_layers
        if not 0 <= shared_layers <= depth:
            raise ValueError("Two-stream DiT requires 0 <= shared_layers <= num_layers")
        if (
            not dit_config.get("interleave_self_attention", False)
            or dit_config.get("positional_embeddings", "sinusoidal") is not None
            or dit_config.get("text_cross_attention_dim") is not None
        ):
            raise ValueError("Two-stream DiT requires interleaved attention and no separate position/text branch")
        super().__init__(**dit_config)
        self.shared_layers = shared_layers
        for idx in range(shared_layers, depth):
            self.transformer_blocks[idx] = _ExpertBlock(self.transformer_blocks[idx])
        self.action_output = nn.ModuleDict(
            {
                "norm": deepcopy(self.norm_out),
                "modulation": deepcopy(self.proj_out_1),
                "projection": deepcopy(self.proj_out_2),
            }
        )

    def _project(self, tokens, temb, *, action=False, noisy=False):
        if action:
            norm, modulation, projection = (
                self.action_output[k] for k in ("norm", "modulation", "projection")
            )
        else:
            norm, modulation, projection = self.norm_out, self.proj_out_1, self.proj_out_2
        if not action and not noisy:
            return projection(norm(tokens))
        shift, scale = modulation(F.silu(temb)).chunk(2, dim=1)
        return projection(norm(tokens) * (1 + scale[:, None]) + shift[:, None])

    @property
    def supports_kv_cache(self):
        """Clean-prefix reuse is enabled during evaluation."""
        return not self.training

    def _forward_cached(
        self,
        tokens,
        condition,
        temb,
        *,
        observation_length,
        clean_length,
        attention_mask,
        encoder_attention_mask,
        kv_cache,
    ):
        """Prefill on the first update, then execute action queries only.

        kv_cache is a caller-owned list of per-layer (K,V), scoped to one request.
        Self-attention stores clean keys; cross-attention stores condition keys.
        The caller must keep clean inputs/masks fixed and block clean->action reads.
        No module state or parameter paths are changed.
        """
        prefill = not kv_cache
        if not prefill and len(kv_cache) != len(self.transformer_blocks):
            raise ValueError("KV cache must contain one entry per DiT block")
        if not prefill:
            tokens = tokens[:, clean_length:].contiguous()
        time_mask = (
            torch.arange(tokens.shape[1], device=tokens.device) >= clean_length
            if prefill
            else None
        )

        def attend(attn, query, key, value, mask):
            batch, length, width = query.shape
            query, key, value = (
                x.reshape(batch, -1, attn.heads, width // attn.heads).transpose(1, 2)
                for x in (query, key, value)
            )
            mask = mask[:, None, None, :] if mask.ndim == 2 else mask[:, None]
            output = F.scaled_dot_product_attention(query, key, value, attn_mask=mask, dropout_p=0.0)
            output = output.transpose(1, 2).reshape(batch, length, width)
            return attn.to_out[1](attn.to_out[0](output))

        for idx, block in enumerate(self.transformer_blocks):
            expert = isinstance(block, _ExpertBlock)
            action = block.action if expert else block
            if prefill and expert:
                branches = (block.context, action)
                parts = (tokens[:, :observation_length], tokens[:, observation_length:])
                times = (time_mask[:observation_length], time_mask[observation_length:])
            else:
                branches, parts, times = (action,), (tokens,), (time_mask,)
            norms = [
                _attention_input(b, x, temb, t)
                for b, x, t in zip(branches, parts, times)
            ]
            if idx % 2:
                query, key, value = (
                    torch.cat(
                        [
                            getattr(b.attn1, projection)(x)
                            for b, x in zip(branches, norms)
                        ],
                        dim=1,
                    )
                    for projection in ("to_q", "to_k", "to_v")
                )
                if prefill:
                    kv_cache.append((key[:, :clean_length], value[:, :clean_length]))
                    mask = attention_mask
                else:
                    key, value = (
                        torch.cat((cached, current), dim=1)
                        for cached, current in zip(kv_cache[idx], (key, value))
                    )
                    mask = attention_mask[:, clean_length:]
                # MoT shares Q/K/V head geometry, but retains each expert's output projection.
                outputs, start = [], 0
                for branch, part in zip(branches, parts):
                    stop = start + part.shape[1]
                    outputs.append(
                        attend(
                            branch.attn1,
                            query[:, start:stop],
                            key,
                            value,
                            mask[:, start:stop],
                        )
                    )
                    start = stop
            else:
                outputs = []
                for branch, norm in zip(branches, norms):
                    attn = branch.attn1
                    key, value = (
                        (attn.to_k(condition), attn.to_v(condition))
                        if prefill
                        else kv_cache[idx]
                    )
                    if prefill and branch is action:
                        kv_cache.append((key, value))
                    outputs.append(attend(attn, attn.to_q(norm), key, value, encoder_attention_mask))
            tokens = torch.cat(
                [_finish_block(b, x, y) for b, x, y in zip(branches, parts, outputs)],
                dim=1,
            )
        actions = tokens[:, clean_length:] if prefill else tokens
        return FFDiTOutput(self._project(actions, temb, action=True), None)

    def forward(
        self,
        hidden_states,
        encoder_hidden_states,
        timestep,
        *,
        observation_length,
        clean_length,
        attention_mask,
        encoder_attention_mask,
        return_alignment=True,
        kv_cache=None,
    ):
        batch, length, width = hidden_states.shape
        if (
            width != self.inner_dim
            or not 0 <= observation_length <= clean_length <= length
            or length == 0
        ):
            raise ValueError("FF tokens require DiT width and ordered observation/clean/action boundaries")
        return_alignment = return_alignment and observation_length > 0
        if attention_mask.dtype != torch.bool or attention_mask.shape != (batch, length, length):
            raise ValueError("FF self-attention mask must be bool [B,N,N], True means visible")
        if (
            encoder_hidden_states.ndim != 3
            or encoder_hidden_states.shape[0] != batch
            or encoder_attention_mask.dtype != torch.bool
            or encoder_attention_mask.shape != encoder_hidden_states.shape[:2]
        ):
            raise ValueError("FF condition batch/mask must match [B,N_condition]")
        temb = self.timestep_encoder(timestep)
        if kv_cache is not None:
            if (
                not self.supports_kv_cache
                or torch.is_grad_enabled()
                or return_alignment
            ):
                raise ValueError("KV caching requires supported eval/no-grad action-only inference")
            return self._forward_cached(
                hidden_states,
                encoder_hidden_states,
                temb,
                observation_length=observation_length,
                clean_length=clean_length,
                attention_mask=attention_mask,
                encoder_attention_mask=encoder_attention_mask,
                kv_cache=kv_cache,
            )
        timestep_mask = torch.arange(length, device=hidden_states.device) >= clean_length
        tokens = hidden_states.contiguous()
        condition = dict(
            encoder_hidden_states=encoder_hidden_states.contiguous(),
            attention_mask=encoder_attention_mask,
        )
        for idx, block in enumerate(self.transformer_blocks):
            self_attention = idx % 2 == 1 and self.config.interleave_self_attention
            if isinstance(block, _ExpertBlock):
                tokens = block(
                    tokens,
                    observation_length=observation_length,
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
        return FFDiTOutput(
            action_tokens=self._project(tokens[:, clean_length:], temb, action=True),
            alignment_tokens=self._project(tokens[:, :observation_length], temb)
            if return_alignment
            else None,
        )
