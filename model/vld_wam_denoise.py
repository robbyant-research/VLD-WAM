"""Qwen-conditioned joint dynamics/action denoising baseline."""

from model.base import pack_tokens
from model.gr00t_dit.action_head import DynamicsDenoisingActionHead
from model.vld_wam_ff import VLD_WAM_FF


class VLD_WAM_DENOISE(VLD_WAM_FF):
    """Noise frozen teacher targets before projection; predict both velocities."""

    def _build_gr00t_head(self, action_config):
        if not action_config.get("current_obs_to_dit_input", True):
            raise ValueError("VLD_WAM_DENOISE requires current_obs_to_dit_input: true")
        return DynamicsDenoisingActionHead(action_config, self.teacher_width)

    def forward(self, examples, **kwargs):
        prepared = self._prepare_dit_training(examples)
        target, _ = pack_tokens(prepared.target, prepared.batch.view_counts)
        output = self.action_model(
            prepared.inputs,
            dynamics_target=target.repeat(prepared.repeat, 1, 1),
            actions=prepared.actions,
            action_is_pad=prepared.action_is_pad,
        )
        return self._weighted_dit_losses(
            output.action_loss,
            output.dynamics_loss,
            {"dynamics_velocity_loss_raw_metric": output.dynamics_loss.detach()},
        )
