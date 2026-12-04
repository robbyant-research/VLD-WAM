"""GR-1 policy boundary; NumPy only, apart from sidecar/transport dependencies.

One current RGB view [256, 256, 3], current state and episode language enter
the client. The server receives B=1, V=1 and state [1, 1, 58/76], and returns
normalized actions [1, H, 29/47]. The client executes only the first E <= H
absolute joint targets. Wrist augmentation reads current world-frame palm poses;
its predicted poses never change the joint controller. No gripper binarization.
"""

from __future__ import annotations

import numpy as np

from evaluation.server.metadata import read_model_config, verify_server_checkpoint

from training.dataloader.lerobot.wrist_eef import JOINT_GROUPS, standardize_wrist_field, wrist_state_from_sim

IMAGE_KEY = "video.ego_view_bg_crop_pad_res256_freq20"
LANGUAGE_KEY = "annotation.human.coarse_action"
STAT_FIELDS = {"min_max": ("min", "max"), "q99": ("q01", "q99"), "mean_std": ("mean", "std")}


def finite_array(value, shape, name):
    array = np.asarray(value, dtype=np.float32)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite with shape {shape}, got {array.shape}")
    return array


def statistics_pair(stats, mode, width=29):
    if mode not in STAT_FIELDS:
        raise ValueError(f"Unsupported GR-1 normalization: {mode!r}")
    low_key, high_key = STAT_FIELDS[mode]
    low = finite_array(stats[low_key], (width,), low_key)
    high = finite_array(stats[high_key], (width,), high_key)
    if np.any(high < (0 if mode == "mean_std" else low)):
        raise ValueError(f"Invalid GR-1 {mode} statistics")
    return low, high


def normalize_state(state, stats, mode, *, augment_wrist_eef=False):
    """Encode current state: legacy [29]->[58/29], or wrist-augmented [47]->[76]."""
    if augment_wrist_eef:
        if mode != "sin_cos":
            raise ValueError("Wrist EEF state requires sin_cos")
        state = finite_array(state, (47,), "state")
        statistics_pair(stats, "mean_std", 47)
        wrist = state[29:].copy()
        normalized = standardize_wrist_field(state, stats)
        wrist[[0, 1, 2, 9, 10, 11]] = normalized[[29, 30, 31, 38, 39, 40]]
        joints = np.split(state[:29], np.cumsum([w for _, w in JOINT_GROUPS])[:-1])
        return np.concatenate(
            [part for q in joints for part in (np.sin(q), np.cos(q))] + [wrist]
        )
    state = finite_array(state, (29,), "state")
    if mode == "none":
        return state.copy()
    if mode == "sin_cos":
        joints = np.split(state, np.cumsum([width for _, width in JOINT_GROUPS])[:-1])
        return np.concatenate([part for q in joints for part in (np.sin(q), np.cos(q))])
    low, high = statistics_pair(stats, mode)
    normalized = state.copy()
    varying = high != (0 if mode == "mean_std" else low)
    if mode == "mean_std":
        normalized[varying] = (state[varying] - low[varying]) / high[varying]
    else:
        normalized[varying] = 2 * (state[varying] - low[varying]) / (high[varying] - low[varying]) - 1
        normalized[~varying] = state[~varying] - low[~varying] if mode == "q99" else 0
        normalized = np.clip(normalized, -1, 1)
    return normalized


def unnormalize_actions(actions, stats, mode, *, augment_wrist_eef=False):
    """Decode [H,29/47] absolute targets using checkpoint-owned GR1 statistics."""
    actions = np.asarray(actions, dtype=np.float32)
    width = 47 if augment_wrist_eef else 29
    if augment_wrist_eef and mode != "mean_std":
        raise ValueError("Wrist EEF actions require mean_std")
    if actions.ndim != 2 or actions.shape[1] != width or not np.isfinite(actions).all():
        raise ValueError(f"Expected finite GR-1 actions [H, {width}], got {actions.shape}")
    low, high = statistics_pair(stats, mode, width)
    if mode == "mean_std":
        # Invert training normalization, including constant dimensions.
        return actions * (high + (1e-8 if augment_wrist_eef else 0)) + low
    actions = np.clip(actions, -1, 1)
    decoded = (actions + 1) * 0.5 * (high - low) + low
    return np.where(high == low, actions + low, decoded) if mode == "q99" else decoded


def split_action(action):
    """[29/47] -> five joint vectors; wrist outputs never command extra IK."""
    action = np.asarray(action, np.float32)
    augmented = action.shape == (47,)
    action = finite_array(action, (47 if augmented else 29,), "action")
    parts = {}
    offset = 0
    for name, width in JOINT_GROUPS:
        parts[f"action.{name}"] = action[offset : offset + width].copy()
        offset += width
    return parts


def observation_image(observation):
    # The official wrapper already flips, crops, resizes and pads this image.
    image = np.asarray(observation[IMAGE_KEY])
    if image.shape != (256, 256, 3) or image.dtype != np.uint8:
        raise ValueError(f"{IMAGE_KEY} must be uint8 [256,256,3], got {image.shape}/{image.dtype}")
    return np.ascontiguousarray(image)


def observation_language(observation):
    language = observation[LANGUAGE_KEY]
    if not isinstance(language, str):
        raise ValueError("Expected one episode instruction string")
    prefix = "unlocked_waist: "
    if language.startswith(prefix):
        language = language[len(prefix) :]
    if not language.strip() or language.startswith("locked_waist:"):
        raise ValueError(f"Invalid GR1 arms-and-waist instruction: {language!r}")
    return language


class RoboCasaPolicyClient:
    def __init__(self, policy_ckpt_path, host="127.0.0.1", port=16083, *, client=None):
        self.config, self.statistics = read_model_config(policy_ckpt_path)
        action_config = self.config["framework"]["action_model"]
        data_config = self.config["datasets"]["action_data"]
        self.augment_wrist_eef = data_config.get("augment_wrist_eef", False)
        if type(self.augment_wrist_eef) is not bool:
            raise ValueError("augment_wrist_eef must be a YAML boolean")
        self.action_dim = 47 if self.augment_wrist_eef else 29
        if (
            data_config.get("data_mix") != "robocasa_gr1_24"
            or action_config["action_dim"] != self.action_dim
        ):
            raise ValueError("GR1 checkpoint action_dim does not match augment_wrist_eef")
        self.action_horizon = action_config["action_horizon"]
        self.action_execution = action_config.get("action_execution", self.action_horizon)
        if (
            type(self.action_horizon) is not int
            or type(self.action_execution) is not int
            or not 1 <= self.action_execution <= self.action_horizon
        ):
            raise ValueError("Require integer 1 <= action_execution <= action_horizon")
        self.with_state = data_config.get("with_state", False)
        if type(self.with_state) is not bool:
            raise ValueError("with_state must be a YAML boolean")
        self.state_normalization = data_config.get("state_normalization", "sin_cos")
        self.action_normalization = data_config.get("action_normalization", "min_max")
        self.action_stats = self.statistics["gr1"]["action"]
        if self.augment_wrist_eef and (
            self.state_normalization != "sin_cos"
            or self.action_normalization != "mean_std"
        ):
            raise ValueError("Wrist EEF checkpoint requires sin_cos state and mean_std action normalization")
        mask = np.asarray(self.action_stats.get("mask", [True] * self.action_dim))
        if mask.shape != (self.action_dim,) or not np.all(mask == True):  # noqa: E712
            raise ValueError("All GR1 action dimensions must be normalized")
        statistics_pair(self.action_stats, self.action_normalization, self.action_dim)
        self.state_stats = self.statistics["gr1"].get("state")
        if self.with_state:
            expected_width = normalize_state(
                np.zeros(self.action_dim),
                self.state_stats,
                self.state_normalization,
                augment_wrist_eef=self.augment_wrist_eef,
            ).size
            if action_config.get("state_dim") != expected_width:
                raise ValueError(f"state_dim must equal preprocessing width {expected_width}")
        # Import transport only after validating the checkpoint, without model dependencies.
        if client is None:
            from evaluation.server.client import WebsocketClientPolicy

            client = WebsocketClientPolicy(host, port)
        self.client = client
        verify_server_checkpoint(self.client, policy_ckpt_path, self.config, self.statistics)

    def close(self):
        self.client.close()

    def action_chunk(self, observation, *, sim=None):
        """Fresh current observation -> [E,29/47]; current-only state and images."""
        payload = {
            "batch_images": [[observation_image(observation)]],
            "instructions": [observation_language(observation)],
        }
        if self.with_state:
            state = np.concatenate(
                [
                    finite_array(
                        observation[f"state.{name}"], (width,), f"state.{name}"
                    )
                    for name, width in JOINT_GROUPS
                ]
            )
            if self.augment_wrist_eef:
                if sim is None:
                    raise ValueError("Wrist EEF state requires the current simulator state")
                state = np.concatenate((state, wrist_state_from_sim(sim)))
            payload["state"] = normalize_state(
                state,
                self.state_stats,
                self.state_normalization,
                augment_wrist_eef=self.augment_wrist_eef,
            )[None, None, :]
        response = self.client.infer(payload)
        if not response.get("ok", False):
            raise RuntimeError(f"Policy server failed: {response.get('error', response)}")
        actions = finite_array(
            response["data"]["normalized_actions"],
            (1, self.action_horizon, self.action_dim),
            "server normalized_actions",
        )[0]
        return unnormalize_actions(
            actions,
            self.action_stats,
            self.action_normalization,
            augment_wrist_eef=self.augment_wrist_eef,
        )[: self.action_execution]
