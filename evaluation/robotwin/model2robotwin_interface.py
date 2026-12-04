"""NumPy-only policy boundary for native RoboTwin 2.0 observations."""

from __future__ import annotations

import numpy as np

from evaluation.server.metadata import model_max_num_views, read_model_config, verify_server_checkpoint

# Absolute qpos: left joints(6), gripper(1), right joints(6), gripper(1).
ACTION_DIM = 14
CAMERAS = ("head_camera", "left_camera", "right_camera")


def finite(value, shape, name):
    value = np.asarray(value, dtype=np.float32)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"{name}: expected finite {shape}, got {value.shape}")
    return value


def statistics(stats):
    mean = finite(stats["mean"], (ACTION_DIM,), "mean")
    std = finite(stats["std"], (ACTION_DIM,), "std")
    if np.any(std < 0):
        raise ValueError("Negative standard deviation")
    return mean, std


def normalize_state(state, stats):
    state = finite(state, (ACTION_DIM,), "state").copy()
    mean, std = statistics(stats)
    varying = std != 0
    # Match training Normalizer exactly, including its constant-column behavior.
    state[varying] = (state[varying] - mean[varying]) / std[varying]
    return state


def decode_actions(actions, stats):
    actions = np.asarray(actions, dtype=np.float32)
    if (
        actions.ndim != 2
        or actions.shape[1] != ACTION_DIM
        or not np.isfinite(actions).all()
    ):
        raise ValueError("Actions must be finite [H,14]")
    mean, std = statistics(stats)
    # No clipping, binarization, delta conversion, or extra IK: native qpos API.
    return actions * std + mean


def observation_images(observation, cameras=CAMERAS):
    result = []
    for camera in cameras:
        rgb = np.asarray(observation["observation"][camera]["rgb"])
        if (
            rgb.dtype != np.uint8
            or rgb.ndim != 3
            or rgb.shape[-1] != 3
            or min(rgb.shape) <= 0
        ):
            raise ValueError(f"{camera} must be nonempty uint8 RGB [H,W,3]")
        result.append(np.ascontiguousarray(rgb))
    return result


class RoboTwinPolicyClient:
    def __init__(self, checkpoint, host="127.0.0.1", port=18083, *, client=None):
        self.config, self.stats = read_model_config(checkpoint)
        action = self.config["framework"]["action_model"]
        data = self.config["datasets"]["action_data"]
        if (
            data.get("data_mix") != "robotwin_clean"
            or action["action_dim"] != ACTION_DIM
        ):
            raise ValueError("Expected a RoboTwin clean-only 14D joint checkpoint")
        num_views = model_max_num_views(self.config)
        if num_views not in (1, 3):
            raise ValueError("RoboTwin requires one head view or three real camera views")
        self.cameras = CAMERAS[:num_views]
        self.with_state = data.get("with_state", False)
        if type(self.with_state) is not bool:
            raise ValueError("with_state must be boolean")
        if self.with_state and action["state_dim"] != ACTION_DIM:
            raise ValueError("RoboTwin current state must be 14D")
        for key in ("state_normalization", "action_normalization"):
            if data.get(key) != "mean_std":
                raise ValueError(f"RoboTwin requires {key}=mean_std")
        self.horizon = action["action_horizon"]
        self.execution = action.get("action_execution", self.horizon)
        if (
            type(self.horizon) is not int
            or type(self.execution) is not int
            or not 1 <= self.execution <= self.horizon
        ):
            raise ValueError("Require integer 1 <= action_execution <= action_horizon")
        self.action_stats = self.stats["robotwin_aloha"]["action"]
        statistics(self.action_stats)
        mask = self.action_stats.get("mask")
        if mask != [True] * ACTION_DIM:
            raise ValueError("All 14 joint/gripper action columns must be normalized")
        self.state_stats = self.stats["robotwin_aloha"].get("state")
        if self.with_state:
            statistics(self.state_stats)
        if client is None:
            from evaluation.server.client import WebsocketClientPolicy

            client = WebsocketClientPolicy(host, port)
        self.client = client
        verify_server_checkpoint(client, checkpoint, self.config, self.stats)

    def action_chunk(self, observation, instruction):
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Missing episode instruction")
        payload = {"batch_images": [observation_images(observation, self.cameras)], "instructions": [instruction]}
        if self.with_state:
            payload["state"] = normalize_state(observation["joint_action"]["vector"], self.state_stats)[None, None, :]
        response = self.client.infer(payload)
        if not response.get("ok", False):
            raise RuntimeError(f"Policy server failed: {response.get('error', response)}")
        actions = finite(response["data"]["normalized_actions"], (1, self.horizon, ACTION_DIM), "normalized_actions")[0]
        return decode_actions(actions, self.action_stats)[: self.execution]

    def close(self):
        self.client.close()
