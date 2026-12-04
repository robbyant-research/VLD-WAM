"""Flux MoT ablations with frozen native text/VAE encoders and no VLM."""

import math

import torch
from torch import nn

from model.base import as_optional_tensor, pack_tokens
from model.build import load_pretrained_model
from model.config import local_checkpoint_path
from model.flux.policy import FluxDynamicsPolicy
from model.gr00t_dit.action_head import DynamicsPolicyInputs
from model.preprocessing import spatial_pair
from model.vld_wam_ff import VLD_WAM_FF


class FluxTextEncoder(nn.Module):
    """Text -> [B,L,7680], concatenating Qwen3 hidden states 9/18/27.

    Matches BFL flux2/text_encoder.py at 50fe5162777813d869182b139e83b10743caef15.
    Returns detached features and a boolean token mask. No vision tower, visual
    inputs, learned queries, or trainable width-alignment adapter is constructed.
    """

    output_layers = (9, 18, 27)
    output_width = 7680

    def __init__(self, config):
        super().__init__()
        from transformers import AutoModelForCausalLM, AutoTokenizer

        checkpoint = local_checkpoint_path(
            config.get("checkpoint"), name="framework.text_encoder.checkpoint (Qwen3-4B)", directory=True
        )
        self.max_length = int(config.get("max_length", 512))
        if self.max_length <= 0:
            raise ValueError("text_encoder.max_length must be positive")
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        self.model = load_pretrained_model(
            AutoModelForCausalLM, checkpoint,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )
        cfg = self.model.config
        if (
            cfg.model_type != "qwen3"
            or cfg.hidden_size != 2560
            or cfg.num_hidden_layers < 27
        ):
            raise ValueError("Klein-4B requires the native Qwen3-4B text-only encoder")
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, instructions):
        if not instructions or any(not isinstance(text, str) for text in instructions):
            raise ValueError("Flux text encoder requires a nonempty batch of instruction strings")
        prompts = [
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for text in instructions
        ]
        encoded = self.tokenizer(
            prompts,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(next(self.model.parameters()).device)
        # Run the language backbone without allocating vocabulary logits.
        output = self.model.model(**encoded, output_hidden_states=True, use_cache=False)
        hidden = torch.cat(
            [output.hidden_states[index] for index in self.output_layers], dim=-1
        )
        return hidden.detach(), encoded.attention_mask.bool()


class VLD_WAM_FLUX(VLD_WAM_FF):
    """``objective: ff`` predicts differences; ``denoise`` denoises future endpoints.

    Frozen teacher targets stay outside the policy. Joint targets must use the
    native VAE grid (input_size/16), shared by FF and denoising comparisons.
    The inherited current-only inference API returns normalized action chunks.
    """

    def __init__(self, config):
        framework = config.framework
        action = framework.action_model
        dynamics = framework.visual_dynamics
        # Dataset input geometry alone does not configure a VLM.
        if set(framework.get("vlm") or {}) - {"input_size"}:
            raise ValueError("VLD_WAM_FLUX has no VLM; use framework.text_encoder for native Qwen3 text")
        if framework.get("text_encoder") is None:
            raise ValueError("VLD_WAM_FLUX requires the frozen native framework.text_encoder")
        if action.get("backend") != "flux" or action.get("architecture") != "mot":
            raise ValueError("VLD_WAM_FLUX requires backend: flux and architecture: mot")
        if framework.vision_teacher.family != "flux":
            raise ValueError("VLD_WAM_FLUX requires the frozen FLUX.2 VAE teacher")
        objective = action.get("objective")
        if objective not in {"ff", "denoise"}:
            raise ValueError("Flux objective must explicitly be ff or denoise")
        expected = "diff" if objective == "ff" else "goal"
        if dynamics.derivation != expected:
            raise ValueError(f"Flux {objective} requires derivation: {expected}")
        grid_hw = spatial_pair(dynamics.grid_size, "Flux grid_size")
        input_hw = spatial_pair(framework.vision_teacher.input_size, "Flux input_size")
        if tuple(side * 16 for side in grid_hw) != input_hw:
            raise ValueError("Flux ablations require native VAE grid_size=input_size/16 in both objectives")
        if not action.get("current_obs_to_dit_input", True):
            raise ValueError("Flux requires current VAE observations")
        if not action.get("context_causal_action_attention", True) or action.get("action_attend_dynamics", False):
            raise ValueError("Flux requires causal clean/action attention; actions cannot read noisy future tokens")
        if action.get("diffusion_model_cfg"):
            raise ValueError("diffusion_model_cfg belongs to GR00T; remove it for the native Flux backend")
        super().__init__(config)
        if objective == "ff":
            self._configure_alignment_loss(dynamics)

    def _build_conditioner(self, framework):
        """Use frozen native text features as policy context."""
        self.text_encoder = FluxTextEncoder(framework.text_encoder)
        self.num_grid_tokens = math.prod(spatial_pair(self.grid_size, "Flux grid_size"))

    def train(self, mode=True):
        super().train(mode)
        self.text_encoder.eval()
        return self

    def _build_action_model(self, framework):
        config = framework.action_model
        self.action_model = FluxDynamicsPolicy(config, grid_size=self.grid_size)
        if self.text_encoder.output_width != self.action_model.context_dim:
            raise ValueError("Native text width must match Flux context; no learned conditioning adapter")

    def _configure_loss_weights(self, config):
        weights = config.trainer.loss_weights
        self.action_weight = float(weights.action)
        if self.action_model.objective == "ff":
            self.latent_weight = float(weights.latent)
        else:
            self.video_weight = float(weights.video)
        visual_weight = (
            self.latent_weight
            if self.action_model.objective == "ff"
            else self.video_weight
        )
        if any(
            not math.isfinite(value) or value < 0
            for value in (self.action_weight, visual_weight)
        ):
            raise ValueError("Flux action/visual loss weights must be finite and nonnegative")

    def _policy_inputs(self, images, instructions, view_counts, current, state=None):
        if len(images) != len(instructions) or len(images) != len(view_counts):
            raise ValueError("Flux images, instructions and view_counts must have equal batch size")
        condition, condition_mask = self.text_encoder(instructions)
        if current is None or current.shape != (sum(view_counts), self.num_grid_tokens, self.teacher_width):
            raise ValueError("Flux current VAE tokens must retain actual view/grid ordering")
        observations, observation_mask = pack_tokens(current.detach(), view_counts)
        observations = observations.to(device=condition.device, dtype=self.action_model.dtype)
        state = as_optional_tensor(state, device=condition.device, dtype=self.action_model.dtype)
        return DynamicsPolicyInputs(condition, condition_mask, observations, observation_mask, state)

    def forward(self, examples, **kwargs):
        prepared = self._prepare_dit_training(examples)
        future_target = None
        future_valid = None
        if self.action_model.objective == "denoise":
            future_target, _ = pack_tokens(prepared.target, prepared.batch.view_counts)
            future_target = future_target.repeat(prepared.repeat, 1, 1)
            video_pad = prepared.batch.tensor("video_is_pad", device=future_target.device, dtype=torch.bool)
            if video_pad.ndim != 2 or video_pad.shape[1] not in (2, self.num_frames):
                raise ValueError("Flux video_is_pad must be [B,T], T=2 or configured num_frames")
            future_valid = prepared.inputs.observation_mask & (~video_pad[:, -1]).repeat(prepared.repeat)[:, None]
        output = self.action_model(
            prepared.inputs,
            actions=prepared.actions,
            action_is_pad=prepared.action_is_pad,
            future_target=future_target,
            future_valid=future_valid,
        )
        if self.action_model.objective == "ff":
            loss, metrics = self._dynamics_alignment_loss(prepared, output.dynamics_prediction)
            losses = self._weighted_dit_losses(output.action_loss, loss, metrics)
            losses["latent_loss_coefficient_metric"] = loss.detach().new_tensor(self.latent_weight)
        else:
            losses = {
                "video_loss": output.visual_loss * self.video_weight,
                "video_loss_raw_metric": output.visual_loss.detach(),
                "video_loss_coefficient_metric": output.visual_loss.detach().new_tensor(self.video_weight),
            }
            if output.action_loss is not None:
                losses.update(
                    action_loss=output.action_loss * self.action_weight,
                    action_loss_raw_metric=output.action_loss.detach(),
                )
        if output.action_loss is not None:
            losses["action_loss_coefficient_metric"] = output.action_loss.detach().new_tensor(self.action_weight)
        return losses
