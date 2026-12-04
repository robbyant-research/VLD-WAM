from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np

from evaluation.server.metadata import read_model_config, verify_server_checkpoint
from evaluation.server.client import WebsocketClientPolicy


class LiberoPolicyClient:
    def __init__(
        self,
        policy_ckpt_path,
        unnorm_key: Optional[str] = None,
        host="127.0.0.1",
        port=15084,
    ) -> None:
        self.unnorm_key = unnorm_key
        self.task_description = None
        config, statistics = read_model_config(policy_ckpt_path)
        self.with_state = config.get("datasets", {}).get("action_data", {}).get("with_state", False)
        if type(self.with_state) is not bool:
            raise ValueError("datasets.action_data.with_state must be a YAML boolean")

        (
            self.action_chunk_size,
            self.action_norm_stats,
            self.state_norm_stats,
            self.state_normalization,
            self.action_normalization,
        ) = self.get_policy_stats(self.unnorm_key, policy_ckpt_path=policy_ckpt_path)

        self.client = WebsocketClientPolicy(host, port)
        verify_server_checkpoint(self.client, policy_ckpt_path, config, statistics)

    def reset(self, task_description: str) -> None:
        self.task_description = task_description

    def close(self) -> None:
        self.client.close()

    def step(
        self,
        images,
        task_description: Optional[str] = None,
        state: Optional[np.ndarray] = None,
        step: int = 0,
    ) -> dict[str, dict[str, np.ndarray]]:
        """Return the current raw LIBERO action, refreshing the chunk when needed."""

        if task_description is not None:
            if task_description != self.task_description:
                self.reset(task_description)

        vla_input = {"batch_images": [images], "instructions": [self.task_description]}

        if self.with_state != (state is not None):
            raise ValueError("State availability must match checkpoint datasets.action_data.with_state")
        if self.with_state:
            state = self.normalize_state(
                state,
                state_norm_stats=self.state_norm_stats,
                normalization_mode=self.state_normalization,
            )
            vla_input["state"] = [state]  # add batch dim

        if step % self.action_chunk_size == 0:
            response = self.client.infer(vla_input)
            if not response.get("ok", False):
                raise RuntimeError(f"Policy inference failed: {response.get('error', response)}")
            normalized_actions = np.asarray(response["data"]["normalized_actions"])
            if (
                normalized_actions.ndim != 3
                or normalized_actions.shape[0] != 1
                or normalized_actions.shape[1] < self.action_chunk_size
                or normalized_actions.shape[2] != 7
            ):
                raise ValueError(f"Unexpected server actions shape {normalized_actions.shape}")
            normalized_actions = normalized_actions[0]
            self.raw_actions = self.unnormalize_actions(
                normalized_actions=normalized_actions,
                action_norm_stats=self.action_norm_stats,
                normalization_mode=self.action_normalization,
            )

        raw_actions = self.raw_actions[step % self.action_chunk_size][None]

        raw_action = {
            "world_vector": np.array(raw_actions[0, :3]),
            "rotation_delta": np.array(raw_actions[0, 3:6]),
            "open_gripper": np.array(raw_actions[0, 6:7]),  # range [0, 1]; 1 = open; 0 = close
        }

        return {"raw_action": raw_action}

    @staticmethod
    def unnormalize_actions(
        normalized_actions: np.ndarray,
        action_norm_stats: Dict[str, np.ndarray],
        normalization_mode: str = "min_max",
    ) -> np.ndarray:
        """Decode [T, 7] actions; the last binary gripper channel is unscaled."""
        actions = np.array(normalized_actions, copy=True)
        if actions.ndim != 2 or actions.shape[1] != 7:
            raise ValueError(f"Expected LIBERO actions with shape [T, 7], got {actions.shape}")
        finite = np.isfinite(actions)
        if not finite.all():
            invalid_indices = np.argwhere(~finite)
            raise ValueError(
                f"LIBERO normalized actions contain NaN/Inf: shape={actions.shape}, "
                f"nan_count={np.isnan(actions).sum()}, "
                f"inf_count={np.isinf(actions).sum()}, "
                f"first_invalid_indices [timestep, channel]={invalid_indices[:8].tolist()}"
            )
        mask = np.asarray(action_norm_stats.get("mask", [True] * 6 + [False]), dtype=bool)
        if mask.shape != (7,) or mask[6]:
            raise ValueError("LIBERO action statistics must leave the gripper unscaled")

        stat_names = {"min_max": ("min", "max"), "mean_std": ("mean", "std"), "q99": ("q01", "q99")}
        if normalization_mode not in stat_names:
            raise ValueError(f"Unsupported LIBERO action normalization: {normalization_mode!r}")
        low_name, high_name = stat_names[normalization_mode]
        low = np.asarray(action_norm_stats[low_name])
        high = np.asarray(action_norm_stats[high_name])
        if (
            low.shape != (7,)
            or high.shape != (7,)
            or not np.isfinite(low).all()
            or not np.isfinite(high).all()
        ):
            raise ValueError("LIBERO action statistics must have seven values per field")

        if normalization_mode in {"min_max", "q99"}:
            actions = np.clip(actions, -1, 1)
            decoded = 0.5 * (actions + 1) * (high - low) + low
            if normalization_mode == "q99":
                decoded = np.where(low == high, actions + low, decoded)
        else:
            decoded = actions * high + low

        actions[..., mask] = decoded[..., mask]
        actions[..., 6] = (actions[..., 6] >= 0.5).astype(actions.dtype)
        return actions

    @staticmethod
    def normalize_state(
        state: np.ndarray,
        state_norm_stats: Optional[Dict[str, np.ndarray]],
        normalization_mode: str,
    ) -> np.ndarray:
        """Normalize absolute pos(3)+axis-angle(3)+gripper-qpos(2)."""
        state = np.asarray(state)
        if normalization_mode == "none":
            return state
        stat_names = {"min_max": ("min", "max"), "mean_std": ("mean", "std"), "q99": ("q01", "q99")}
        if normalization_mode not in stat_names or state_norm_stats is None:
            raise ValueError(f"Invalid LIBERO state normalization: {normalization_mode!r}")
        low_name, high_name = stat_names[normalization_mode]
        state_low = np.asarray(state_norm_stats[low_name], dtype=state.dtype)
        state_high = np.asarray(state_norm_stats[high_name], dtype=state.dtype)
        if (
            state_low.ndim != 1
            or state_high.shape != state_low.shape
            or state.ndim == 0
            or state.shape[-1] != state_low.size
        ):
            raise ValueError(
                f"State shape {state.shape} is incompatible with statistics "
                f"shapes {state_low.shape} and {state_high.shape}"
            )
        normalized_state = np.array(state, copy=True)
        if normalization_mode == "mean_std":
            varying = state_high != 0
            normalized_state[..., varying] = (state[..., varying] - state_low[varying]) / state_high[varying]
        else:
            varying = state_low != state_high
            normalized_state[..., varying] = (
                2
                * (state[..., varying] - state_low[varying])
                / (state_high[varying] - state_low[varying])
                - 1
            )
            if normalization_mode == "q99":
                normalized_state[..., ~varying] = state[..., ~varying] - state_low[~varying]
            else:
                normalized_state[..., ~varying] = 0
            normalized_state = np.clip(normalized_state, -1, 1)
        return normalized_state

    @staticmethod
    def get_policy_stats(unnorm_key: str, policy_ckpt_path):
        """Load the action/state preprocessing contract selected for LIBERO."""
        policy_ckpt_path = Path(policy_ckpt_path)
        model_config, norm_stats = read_model_config(policy_ckpt_path)
        action_config = model_config["framework"]["action_model"]
        action_horizon = action_config["action_horizon"]
        action_execution = action_config.get("action_execution", action_horizon)
        if (
            type(action_horizon) is not int
            or type(action_execution) is not int
            or not 1 <= action_execution <= action_horizon
        ):
            raise ValueError(f"action_execution must be in [1, {action_horizon}], got {action_execution}")

        unnorm_key = LiberoPolicyClient._check_unnorm_key(norm_stats, unnorm_key)
        action_norm_stats = norm_stats[unnorm_key]["action"]
        action_data_config = model_config.get("datasets", {}).get("action_data", {})
        action_normalization = action_data_config.get("action_normalization", "min_max")
        if action_normalization not in {"min_max", "mean_std", "q99"}:
            raise ValueError(f"Unsupported LIBERO action normalization: {action_normalization!r}")
        state_normalization = action_data_config.get("state_normalization", "min_max")
        if state_normalization not in {"none", "min_max", "mean_std", "q99"}:
            raise ValueError(f"Unsupported LIBERO state normalization: {state_normalization!r}")
        state_norm_stats = None
        if (
            action_data_config.get("with_state", False)
            and state_normalization != "none"
        ):
            try:
                state_norm_stats = norm_stats[unnorm_key]["state"]
            except KeyError as exc:
                raise KeyError(f"Missing state statistics for normalization key {unnorm_key!r}") from exc

        return (
            action_execution,
            action_norm_stats,
            state_norm_stats,
            state_normalization,
            action_normalization,
        )

    @staticmethod
    def _check_unnorm_key(norm_stats, unnorm_key):
        """Select one dataset's normalization statistics."""
        if unnorm_key is None:
            assert len(norm_stats) == 1, (
                f"Your model was trained on more than one dataset, "
                f"please pass a `unnorm_key` from the following options to choose the statistics "
                f"used for un-normalizing actions: {norm_stats.keys()}"
            )
            unnorm_key = next(iter(norm_stats.keys()))

        assert unnorm_key in norm_stats, (
            f"The `unnorm_key` you chose is not in the set of available dataset statistics, "
            f"please choose from: {norm_stats.keys()}"
        )
        return unnorm_key
