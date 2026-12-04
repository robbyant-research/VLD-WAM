"""Flux-backed direct dynamics and future-image/action co-training policies."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from model.preprocessing import spatial_pair

from .dit import (
    Flux2,
    Klein4BParams,
    RMSNorm,
    apply_rope,
    load_flux_dit,
    timestep_embedding,
)

if TYPE_CHECKING:
    from model.gr00t_dit.action_head import DynamicsPolicyInputs


# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Yuyang "Alice.L"
# Derived from ImageWAM 5d4a341ed20a95cdb08f0293f3d44778b9a9e05a,
# src/imagewam/models/backbones/action_dit_flux2.py.
# Retains slim expert kernels; repository-local Flux imports and no checkpoint wrapper.


class SlimFlux2SelfAttention(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, attn_head_dim: int):
        super().__init__()
        from .dit import QKNorm

        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.attn_head_dim = int(attn_head_dim)
        self.attn_dim = self.num_heads * self.attn_head_dim
        self.qkv = nn.Linear(self.hidden_dim, 3 * self.attn_dim, bias=False)
        self.norm = QKNorm(self.attn_head_dim)
        self.proj = nn.Linear(self.attn_dim, self.hidden_dim, bias=False)


class SlimFlux2DoubleBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        attn_head_dim: int,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()
        from .dit import SiLUActivation

        self.hidden_size = int(hidden_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.attn_head_dim = int(attn_head_dim)
        self.attn_dim = self.num_heads * self.attn_head_dim
        self.mlp_hidden_dim = int(round(self.hidden_dim * float(mlp_ratio)))
        self.mlp_mult_factor = 2
        self.img_norm1 = nn.LayerNorm(self.hidden_dim, elementwise_affine=False, eps=1e-6)
        self.img_attn = SlimFlux2SelfAttention(self.hidden_dim, self.num_heads, self.attn_head_dim)
        self.img_norm2 = nn.LayerNorm(self.hidden_dim, elementwise_affine=False, eps=1e-6)
        self.img_mlp = nn.Sequential(
            nn.Linear(self.hidden_dim, self.mlp_hidden_dim * self.mlp_mult_factor, bias=False),
            SiLUActivation(),
            nn.Linear(self.mlp_hidden_dim, self.hidden_dim, bias=False),
        )

    def prepare_qkv(self, x: torch.Tensor, pe: torch.Tensor, mod_img):
        from einops import rearrange

        from .dit import apply_rope

        mod1, mod2 = mod_img
        mod1_shift, mod1_scale, mod1_gate = mod1
        mod2_shift, mod2_scale, mod2_gate = mod2
        x_mod = (1 + mod1_scale) * self.img_norm1(x) + mod1_shift
        qkv = self.img_attn.qkv(x_mod)
        q, k, v = rearrange(qkv, "B L (K H D) -> K B H L D", K=3, H=self.num_heads)
        q, k = self.img_attn.norm(q, k, v)
        q, k = apply_rope(q, k, pe)
        return {
            "q": q.transpose(1, 2).reshape(x.shape[0], x.shape[1], self.attn_dim),
            "k": k.transpose(1, 2).reshape(x.shape[0], x.shape[1], self.attn_dim),
            "v": v.transpose(1, 2).reshape(x.shape[0], x.shape[1], self.attn_dim),
            "residual_x": x,
            "mod2_shift": mod2_shift,
            "mod2_scale": mod2_scale,
            "mod1_gate": mod1_gate,
            "mod2_gate": mod2_gate,
        }

    def apply_post(self, mixed_attn_out: torch.Tensor, state: dict) -> torch.Tensor:
        x = state["residual_x"] + state["mod1_gate"] * self.img_attn.proj(mixed_attn_out)
        x = x + state["mod2_gate"] * self.img_mlp((1 + state["mod2_scale"]) * self.img_norm2(x) + state["mod2_shift"])
        return x


class SlimFlux2SingleBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        attn_head_dim: int,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()
        from .dit import QKNorm, SiLUActivation

        self.hidden_size = int(hidden_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.attn_head_dim = int(attn_head_dim)
        self.attn_dim = self.num_heads * self.attn_head_dim
        self.mlp_hidden_dim = int(round(self.hidden_dim * float(mlp_ratio)))
        self.mlp_mult_factor = 2
        self.linear1 = nn.Linear(
            self.hidden_dim,
            3 * self.attn_dim + self.mlp_hidden_dim * self.mlp_mult_factor,
            bias=False,
        )
        self.linear2 = nn.Linear(self.attn_dim + self.mlp_hidden_dim, self.hidden_dim, bias=False)
        self.norm = QKNorm(self.attn_head_dim)
        self.pre_norm = nn.LayerNorm(self.hidden_dim, elementwise_affine=False, eps=1e-6)
        self.mlp_act = SiLUActivation()

    def prepare_qkv(self, x: torch.Tensor, pe: torch.Tensor, mod):
        from einops import rearrange

        from .dit import apply_rope

        mod_shift, mod_scale, mod_gate = mod
        x_mod = (1 + mod_scale) * self.pre_norm(x) + mod_shift
        qkv, mlp = torch.split(
            self.linear1(x_mod),
            [3 * self.attn_dim, self.mlp_hidden_dim * self.mlp_mult_factor],
            dim=-1,
        )
        q, k, v = rearrange(qkv, "B L (K H D) -> K B H L D", K=3, H=self.num_heads)
        q, k = self.norm(q, k, v)
        q, k = apply_rope(q, k, pe)
        return {
            "q": q.transpose(1, 2).reshape(x.shape[0], x.shape[1], self.attn_dim),
            "k": k.transpose(1, 2).reshape(x.shape[0], x.shape[1], self.attn_dim),
            "v": v.transpose(1, 2).reshape(x.shape[0], x.shape[1], self.attn_dim),
            "mlp": mlp,
            "gate": mod_gate,
            "residual_x": x,
        }

    def apply_post(self, mixed_attn_out: torch.Tensor, state: dict) -> torch.Tensor:
        output = self.linear2(torch.cat((mixed_attn_out, self.mlp_act(state["mlp"])), dim=2))
        return state["residual_x"] + state["gate"] * output


class Flux2ActionHead(nn.Module):
    def __init__(self, hidden_dim: int, action_dim: int):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_dim, action_dim, bias=False)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_dim, 2 * hidden_dim, bias=False))

    def forward(self, x: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(vec).chunk(2, dim=-1)
        return self.linear((1 + scale[:, None, :]) * self.norm_final(x) + shift[:, None, :])


class ActionDiTFlux2(nn.Module):
    """Slim action expert with FLUX.2-compatible attention dimensions."""

    block_protocol = "flux2"

    def __init__(
        self,
        action_dim: int,
        hidden_dim: int = 1024,
        num_heads: int = 24,
        attn_head_dim: int = 128,
        num_layers_double: int = 5,
        num_layers_single: int = 20,
        mlp_ratio: float = 4.0,
        max_action_horizon: int = 64,
        use_gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        from .dit import MLPEmbedder, Modulation

        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.num_kv_heads = self.num_heads
        self.attn_head_dim = int(attn_head_dim)
        self.attn_dim = self.num_heads * self.attn_head_dim
        self.double_layers = int(num_layers_double)
        self.single_layers = int(num_layers_single)
        self.max_action_horizon = int(max_action_horizon)
        self.use_gradient_checkpointing = bool(use_gradient_checkpointing)

        self.action_encoder = nn.Linear(self.action_dim, self.hidden_dim)
        self.time_in = MLPEmbedder(in_dim=256, hidden_dim=self.hidden_dim, disable_bias=True)
        self.double_stream_modulation_img = Modulation(self.hidden_dim, double=True, disable_bias=True)
        self.single_stream_modulation = Modulation(self.hidden_dim, double=False, disable_bias=True)
        self.double_blocks = nn.ModuleList(
            [
                SlimFlux2DoubleBlock(
                    hidden_dim=self.hidden_dim,
                    num_heads=self.num_heads,
                    attn_head_dim=self.attn_head_dim,
                    mlp_ratio=mlp_ratio,
                )
                for _ in range(self.double_layers)
            ]
        )
        self.single_blocks = nn.ModuleList(
            [
                SlimFlux2SingleBlock(
                    hidden_dim=self.hidden_dim,
                    num_heads=self.num_heads,
                    attn_head_dim=self.attn_head_dim,
                    mlp_ratio=mlp_ratio,
                )
                for _ in range(self.single_layers)
            ]
        )
        self.head = Flux2ActionHead(self.hidden_dim, self.action_dim)

    @property
    def blocks(self):
        return list(self.double_blocks) + list(self.single_blocks)


def attention_mask(prefix_valid, future_valid, action_length):
    """Return [B,1,N,N]; no future->prefix->action information leak."""
    batch, prefix = prefix_valid.shape
    future = future_valid.shape[1]
    start = prefix + future
    total = start + action_length
    visible = torch.zeros(total, total, dtype=torch.bool, device=prefix_valid.device)
    visible[:prefix, :prefix] = True
    visible[prefix:start, :start] = True
    visible[start:, :prefix] = True
    visible[start:, start:] = True
    valid = torch.cat(
        (
            prefix_valid,
            future_valid,
            torch.ones(
                batch,
                action_length,
                dtype=torch.bool,
                device=prefix_valid.device,
            ),
        ),
        dim=1,
    )
    return visible[None, None] & valid[:, None, None, :]


def _flatten(x):
    return x.transpose(1, 2).flatten(2)


class FluxMoT(nn.Module):
    def __init__(self, visual, action, *, gradient_checkpointing=False):
        super().__init__()
        self.visual = visual
        self.action = action
        self.gradient_checkpointing = bool(gradient_checkpointing)
        if (
            len(visual.double_blocks),
            len(visual.single_blocks),
            visual.num_heads,
            visual.hidden_size // visual.num_heads,
        ) != (
            action.double_layers,
            action.single_layers,
            action.num_heads,
            action.attn_head_dim,
        ):
            raise ValueError("Flux/action experts must share depth, head count and head dimension")

    def _heads(self, x):
        return x.reshape(x.shape[0], x.shape[1], self.action.num_heads, self.action.attn_head_dim).transpose(1, 2)

    def _attention(self, q, k, v, mask):
        return _flatten(F.scaled_dot_product_attention(q, k, v, attn_mask=mask))

    def _mix(self, q, k, v, action_state, mask):
        if action_state is None:
            return self._attention(q, k, v, mask), None
        aq, ak, av = (self._heads(action_state[key]) for key in ("q", "k", "v"))
        mixed = self._attention(torch.cat((q, aq), 2), torch.cat((k, ak), 2), torch.cat((v, av), 2), mask)
        return mixed[:, : q.shape[2]], mixed[:, q.shape[2] :]

    def _double(
        self,
        index,
        img,
        txt,
        actions,
        *,
        img_pe,
        txt_pe,
        action_pe,
        visual_mod,
        action_mod,
        mask,
        cache,
    ):
        block = self.visual.double_blocks[index]
        q, k, v, pe, text_length, mods = block._prepare_qkv(
            img,
            txt,
            img_pe,
            txt_pe,
            visual_mod["double_img"],
            visual_mod["double_txt"],
        )
        q, k = apply_rope(q, k, pe)
        if cache is not None:
            cache.append((k, v))
        action_block = self.action.double_blocks[index]
        action_state = (
            action_block.prepare_qkv(actions, action_pe, action_mod["double"])
            if actions is not None
            else None
        )
        visual_out, action_out = self._mix(q, k, v, action_state, mask)
        img, txt = block._apply_residuals(
            img,
            txt,
            visual_out[:, text_length:],
            visual_out[:, :text_length],
            mods,
        )
        if actions is not None:
            actions = action_block.apply_post(action_out, action_state)
        return img, txt, actions

    def _single(
        self,
        index,
        stream,
        actions,
        *,
        pe,
        action_pe,
        visual_mod,
        action_mod,
        mask,
        cache,
    ):
        block = self.visual.single_blocks[index]
        q, k, v, mlp, gate = block._qkv(stream, visual_mod["single"])
        q, k = apply_rope(q, k, pe)
        if cache is not None:
            cache.append((k, v))
        action_block = self.action.single_blocks[index]
        action_state = (
            action_block.prepare_qkv(actions, action_pe, action_mod["single"])
            if actions is not None
            else None
        )
        visual_out, action_out = self._mix(q, k, v, action_state, mask)
        stream = block._out(stream, visual_out, mlp, gate)
        if actions is not None:
            actions = action_block.apply_post(action_out, action_state)
        return stream, actions

    def forward(
        self,
        img,
        txt,
        actions,
        *,
        img_pe,
        txt_pe,
        action_pe,
        visual_mod,
        action_mod,
        mask,
        cache=None,
    ):
        """Outputs image hidden states, action hidden states; optional prefix KV.

        ``cache`` is inference-only and must be populated without future/actions.
        Teacher-valued predictions are produced outside this execution path.
        """
        if cache is not None and (torch.is_grad_enabled() or actions is not None):
            raise ValueError("Prefix caching requires no_grad and no actions")
        use_ckpt = (
            self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        )
        for i in range(len(self.visual.double_blocks)):
            fn = partial(
                self._double,
                i,
                img_pe=img_pe,
                txt_pe=txt_pe,
                action_pe=action_pe,
                visual_mod=visual_mod,
                action_mod=action_mod,
                mask=mask,
                cache=cache,
            )
            img, txt, actions = (
                checkpoint(fn, img, txt, actions, use_reentrant=False)
                if use_ckpt
                else fn(img, txt, actions)
            )
        text_length = txt.shape[1]
        stream = torch.cat((txt, img), dim=1)
        pe = torch.cat((txt_pe, img_pe), dim=2)
        for i in range(len(self.visual.single_blocks)):
            fn = partial(
                self._single,
                i,
                pe=pe,
                action_pe=action_pe,
                visual_mod=visual_mod,
                action_mod=action_mod,
                mask=mask,
                cache=cache,
            )
            stream, actions = (
                checkpoint(fn, stream, actions, use_reentrant=False)
                if use_ckpt
                else fn(stream, actions)
            )
        return stream[:, text_length:], actions

    def cached_action(self, actions, *, action_pe, action_mod, cache, prefix_valid):
        if len(cache) != len(self.visual.double_blocks) + len(self.visual.single_blocks):
            raise ValueError("Incomplete Flux prefix KV cache")
        valid = torch.cat(
            (prefix_valid, torch.ones(actions.shape[:2], dtype=torch.bool, device=actions.device)), dim=1
        )
        mask = valid[:, None, None, :]
        blocks = list(self.action.double_blocks) + list(self.action.single_blocks)
        for i, (block, (k, v)) in enumerate(zip(blocks, cache)):
            if k.shape[2] != prefix_valid.shape[1] or v.shape != k.shape:
                raise ValueError("Flux prefix KV cache shape mismatch")
            mod = action_mod["double" if i < self.action.double_layers else "single"]
            state = block.prepare_qkv(actions, action_pe, mod)
            q, ak, av = (self._heads(state[key]) for key in ("q", "k", "v"))
            out = self._attention(q, torch.cat((k, ak), 2), torch.cat((v, av), 2), mask)
            actions = block.apply_post(out, state)
        return actions


def random_flux_dit(params=None, *, dtype=torch.bfloat16):
    """Initialize directly in final dtype, avoiding an intermediate FP32 4B model."""
    with torch.device("meta"):
        model = Flux2(params or Klein4BParams()).to(dtype=dtype)
    model.to_empty(device="cpu")
    for module in model.modules():
        if isinstance(module, nn.Linear):
            module.reset_parameters()
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.scale)
    return model


@dataclass(frozen=True)
class FluxPolicyOutput:
    action_loss: torch.Tensor | None
    dynamics_prediction: torch.Tensor | None
    visual_loss: torch.Tensor | None


def masked_mse(prediction, target, valid):
    """Equal sample weighting, averaging only valid scalar labels per sample."""
    target = target.detach().float()
    error = (prediction.float() - target).square()
    valid = valid.expand_as(error)
    return (error.masked_fill(~valid, 0).flatten(1).sum(1) / valid.flatten(1).sum(1).clamp_min(1)).mean()


class FluxDynamicsPolicy(nn.Module):
    """Common native Flux + slim action MoT for ``ff`` and ``denoise`` objectives.

    Inputs use DynamicsPolicyInputs semantics, except observations are *raw*
    frozen VAE tokens [B,max(V)*Gh*Gw,128], not projected GR00T embeddings. Native
    frozen text condition is [B,N,D_context], without a VLM adapter. Masks are bool.
    State [B,N_state,D_state] is normalized by the existing data consumer.

    Native time is noise fraction sigma: x_sigma=(1-sigma)*x+sigma*noise,
    velocity=noise-x. FF always uses visual sigma=0; action time is independent.
    Joint training samples independent visual/action sigma, as in ImageWAM.
    Both objectives deploy with clean current-only prefix KV and action Euler
    integration from sigma=1 to 0. No generated visual output feeds actions.
    """

    def __init__(self, config, *, grid_size, visual=None):
        super().__init__()
        self.objective = str(config.objective)
        if self.objective not in {"ff", "denoise"}:
            raise ValueError("Flux objective must be ff or denoise")
        self.grid_size = spatial_pair(grid_size, "Flux grid_size")
        self.action_dim = int(config.action_dim)
        self.action_horizon = int(config.action_horizon)
        self.state_dim = int(config.get("state_dim", 0))
        self.num_inference_timesteps = int(config.num_inference_timesteps)
        if (
            min(
                *self.grid_size,
                self.action_dim,
                self.action_horizon,
                self.num_inference_timesteps,
            )
            <= 0
        ):
            raise ValueError("Flux grid, action dimension/horizon and inference steps must be positive")
        self.noise_s = float(config.get("noise_s", 0.999))
        if not 0 < self.noise_s <= 1:
            raise ValueError("noise_s must be in (0,1]")
        self.beta = torch.distributions.Beta(
            float(config.get("noise_beta_alpha", 1.5)),
            float(config.get("noise_beta_beta", 1.0)),
        )
        pretrained = config.get("pretrained", True)
        if not isinstance(pretrained, bool):
            raise ValueError("action_model.pretrained must be true or false")
        if visual is None:
            # Visual initialization must not change action/state initialization
            # or the following training RNG stream in the scratch/pretrained pair.
            with torch.random.fork_rng(devices=[]):
                if pretrained:
                    if not config.get("checkpoint"):
                        raise ValueError("Pretrained Flux requires action_model.checkpoint")
                    visual = load_flux_dit(config.checkpoint)
                else:
                    visual = random_flux_dit()
        self.context_dim = visual.txt_in.in_features
        if visual.in_channels != 128:
            raise ValueError("Flux policy requires packed 128-channel VAE latents")
        action = ActionDiTFlux2(
            action_dim=self.action_dim,
            hidden_dim=int(config.get("hidden_size", 1024)),
            num_heads=visual.num_heads,
            attn_head_dim=visual.hidden_size // visual.num_heads,
            num_layers_double=len(visual.double_blocks),
            num_layers_single=len(visual.single_blocks),
            mlp_ratio=float(config.get("action_mlp_ratio", 4.0)),
            max_action_horizon=self.action_horizon,
        ).to(dtype=visual.img_in.weight.dtype)
        self.mot = FluxMoT(visual, action, gradient_checkpointing=config.get("gradient_checkpointing", False))
        self.state_encoder = (
            nn.Linear(self.state_dim, self.context_dim).to(dtype=self.dtype)
            if self.state_dim > 0
            else None
        )

    @property
    def dtype(self):
        return self.mot.visual.img_in.weight.dtype

    def _image_ids(self, batch, length, device, time):
        # View-major, row-major; horizontally tiled views, native 4-axis RoPE.
        rows, columns = self.grid_size
        if length % (rows * columns):
            raise ValueError("Observation token length must be max(V)*grid_height*grid_width")
        i = torch.arange(length, device=device)
        ids = torch.zeros(batch, length, 4, device=device, dtype=torch.float32)
        ids[..., 0] = time
        ids[..., 1] = (i // columns) % rows
        ids[..., 2] = (i // (rows * columns)) * columns + i % columns
        return ids

    def _prefix(self, inputs):
        if inputs.observations.ndim != 3 or inputs.observations.shape[-1] != 128:
            raise ValueError("Flux observations must be [B,max(V)*Gh*Gw,128]")
        if (
            inputs.condition.ndim != 3
            or inputs.condition.shape[-1] != self.context_dim
            or inputs.condition.shape[0] != inputs.observations.shape[0]
        ):
            raise ValueError("Flux condition must be [B,N,D_context]")
        for tokens, mask in ((inputs.observations, inputs.observation_mask), (inputs.condition, inputs.condition_mask)):
            if mask.dtype != torch.bool or mask.shape != tokens.shape[:2]:
                raise ValueError("Flux validity masks must be bool [B,N]")
        if not inputs.observation_mask.any(1).all():
            raise ValueError("Every Flux sample requires a current observation")
        condition, valid = inputs.condition.to(self.dtype), inputs.condition_mask
        if inputs.state is not None:
            if (
                self.state_encoder is None
                or inputs.state.ndim != 3
                or inputs.state.shape[0] != condition.shape[0]
                or inputs.state.shape[-1] != self.state_dim
            ):
                raise ValueError("Flux state must match [B,N_state,state_dim]")
            state_valid = torch.ones(inputs.state.shape[:2], dtype=torch.bool, device=valid.device)
            condition = torch.cat((condition, self.state_encoder(inputs.state.to(self.dtype))), 1)
            valid = torch.cat((valid, state_valid), 1)
        return condition, valid

    def _action_inputs(self, actions, sigma):
        if actions is None:
            return None, None, None
        expert = self.mot.action
        tokens = expert.action_encoder(actions.to(self.dtype))
        vec = expert.time_in(timestep_embedding(sigma.to(self.dtype), 256))
        single, _ = expert.single_stream_modulation(vec)
        mod = {"vec": vec, "double": expert.double_stream_modulation_img(vec), "single": single}
        ids = torch.zeros(actions.shape[0], actions.shape[1], 4, device=actions.device)
        ids[..., 0] = 2.0
        ids[..., 1] = torch.arange(actions.shape[1], device=actions.device)
        return tokens, self.mot.visual.pe_embedder(ids), mod

    def run(
        self,
        inputs: DynamicsPolicyInputs,
        *,
        noisy_actions=None,
        action_sigma=None,
        noisy_future=None,
        visual_sigma=None,
        future_valid=None,
        cache=None,
    ):
        """Predict native velocities (joint) or direct differences (FF).

        Future input is only a noisy training/sample state, never a condition.
        Returns (visual prediction, action velocity). Prefix caching skips heads.
        """
        condition, condition_valid = self._prefix(inputs)
        current = inputs.observations.to(self.dtype)
        batch, current_len, _ = current.shape
        if self.objective == "ff" and noisy_future is not None:
            raise ValueError("FF has no noisy future input")
        if noisy_future is not None and noisy_future.shape != current.shape:
            raise ValueError("Future endpoint must match current view/grid layout")
        if future_valid is not None and (
            noisy_future is None
            or future_valid.dtype != torch.bool
            or future_valid.shape != current.shape[:2]
        ):
            raise ValueError("future_valid must be bool [B,N_future] with a noisy future input")
        if future_valid is None:
            future_valid = (
                inputs.observation_mask
                if noisy_future is not None
                else inputs.observation_mask[:, :0]
            )
        else:
            future_valid = future_valid & inputs.observation_mask
        for name, value in (("visual_sigma", visual_sigma), ("action_sigma", action_sigma)):
            if value is not None and (
                value.shape != (batch,)
                or not torch.isfinite(value).all()
                or ((value < 0) | (value > 1)).any()
            ):
                raise ValueError(f"{name} must be finite [B] noise fractions in [0,1]")
        if noisy_actions is not None and (
            noisy_actions.shape != (batch, self.action_horizon, self.action_dim)
            or action_sigma is None
        ):
            raise ValueError("Noisy actions require configured shape and action_sigma")
        prefix_valid = torch.cat((condition_valid, inputs.observation_mask), 1)
        if cache is not None and noisy_future is not None:
            raise ValueError("Cannot cache a future-conditioned prefix")
        sigma = torch.zeros(batch, device=current.device, dtype=self.dtype)
        if self.objective == "denoise" and visual_sigma is not None:
            sigma = visual_sigma.to(self.dtype)
        visual = self.mot.visual
        vec = visual.time_in(timestep_embedding(sigma, 256))
        single, _ = visual.single_stream_modulation(vec)
        visual_mod = {
            "double_img": visual.double_stream_modulation_img(vec),
            "double_txt": visual.double_stream_modulation_txt(vec),
            "single": single,
        }
        image = (
            current
            if noisy_future is None
            else torch.cat((current, noisy_future.to(self.dtype)), 1)
        )
        ids = self._image_ids(batch, current_len, current.device, 10)
        if noisy_future is not None:
            ids = torch.cat((ids, self._image_ids(batch, current_len, current.device, 0)), 1)
        txt_ids = torch.zeros(batch, condition.shape[1], 4, device=current.device)
        txt_ids[..., 3] = torch.arange(condition.shape[1], device=current.device)
        actions, action_pe, action_mod = self._action_inputs(noisy_actions, action_sigma)
        mask = attention_mask(
            prefix_valid, future_valid, 0 if actions is None else actions.shape[1]
        )
        image, actions = self.mot(
            visual.img_in(image),
            visual.txt_in(condition),
            actions,
            img_pe=visual.pe_embedder(ids),
            txt_pe=visual.pe_embedder(txt_ids),
            action_pe=action_pe,
            visual_mod=visual_mod,
            action_mod=action_mod,
            mask=mask,
            cache=cache,
        )
        prediction = None
        if cache is None and (self.objective == "ff" or noisy_future is not None):
            target_hidden = (
                image[:, :current_len]
                if self.objective == "ff"
                else image[:, current_len:]
            )
            prediction = visual.final_layer(target_hidden, vec)
        action_prediction = (
            self.mot.action.head(actions, action_mod["vec"])
            if actions is not None
            else None
        )
        return prediction, action_prediction

    def _sigma(self, batch, device):
        # Preserve the existing action noise distribution, converted to native sigma.
        return 1 - self.noise_s * (1 - self.beta.sample((batch,)).to(device))

    @staticmethod
    def _noise(target, sigma):
        target = target.detach().float()
        noise = torch.randn_like(target)
        return (1 - sigma[:, None, None]) * target + sigma[:, None, None] * noise, noise - target

    def forward(
        self,
        inputs: DynamicsPolicyInputs,
        *,
        actions,
        action_is_pad=None,
        future_target=None,
        future_valid=None,
    ) -> FluxPolicyOutput:
        batch = inputs.observations.shape[0]
        device = inputs.observations.device
        action_sigma = self._sigma(batch, device)
        if actions.shape != (batch, self.action_horizon, self.action_dim):
            raise ValueError("Flux action target must match configured batch/horizon/dimension")
        noisy_actions, action_velocity = self._noise(actions, action_sigma)
        visual_sigma = (
            self._sigma(batch, device) if self.objective == "denoise" else None
        )
        if self.objective == "denoise" and future_target is None:
            raise ValueError("Joint Flux training requires detached future VAE endpoint targets")
        noisy_future, visual_velocity = (
            self._noise(future_target, visual_sigma)
            if self.objective == "denoise"
            else (None, None)
        )
        prediction, action_prediction = self.run(
            inputs,
            noisy_actions=noisy_actions,
            action_sigma=action_sigma,
            noisy_future=noisy_future,
            visual_sigma=visual_sigma,
            future_valid=future_valid,
        )
        valid = torch.ones_like(actions, dtype=torch.bool)
        if action_is_pad is not None:
            if (
                action_is_pad.dtype != torch.bool
                or action_is_pad.shape != actions.shape[:2]
            ):
                raise ValueError("Invalid action time padding mask")
            valid &= ~action_is_pad[:, :, None]
        action_loss = masked_mse(action_prediction, action_velocity, valid)
        visual_valid = inputs.observation_mask
        if future_valid is not None:
            visual_valid = visual_valid & future_valid
        visual_loss = (
            masked_mse(prediction, visual_velocity, visual_valid[:, :, None])
            if self.objective == "denoise"
            else None
        )
        return FluxPolicyOutput(
            action_loss, prediction if self.objective == "ff" else None, visual_loss
        )

    @torch.no_grad()
    def predict_action(self, inputs: DynamicsPolicyInputs) -> torch.Tensor:
        """One clean visual prefill, then action-only cached denoising."""
        cache = []
        self.run(inputs, cache=cache)
        _, condition_valid = self._prefix(inputs)
        prefix_valid = torch.cat((condition_valid, inputs.observation_mask), 1)
        batch = inputs.observations.shape[0]
        device = inputs.observations.device
        actions = torch.randn(batch, self.action_horizon, self.action_dim, device=device)
        dt = 1.0 / self.num_inference_timesteps
        for step in range(self.num_inference_timesteps):
            sigma = torch.full((batch,), 1 - step * dt, device=device)
            tokens, pe, mod = self._action_inputs(actions, sigma)
            tokens = self.mot.cached_action(
                tokens,
                action_pe=pe,
                action_mod=mod,
                cache=cache,
                prefix_valid=prefix_valid,
            )
            actions = actions - dt * self.mot.action.head(tokens, mod["vec"]).float()
        return actions
