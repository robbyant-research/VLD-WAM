"""Simpler-Env policy boundary: one current RGB view, language, native 7D deltas.

Transport/sidecars are shared with other benchmarks. No training runtime or
simulator import is needed for decoding or temporal aggregation.
"""

from collections import deque

import numpy as np

from evaluation.server.metadata import read_model_config, verify_server_checkpoint

STAT_FIELDS = {"q99": ("q01", "q99"), "min_max": ("min", "max"), "mean_std": ("mean", "std")}


def statistics_pair(stats, mode):
    if mode not in STAT_FIELDS:
        raise ValueError(f"Unsupported Simpler-Env action normalization: {mode!r}")
    arrays = [np.asarray(stats[key], dtype=np.float64) for key in STAT_FIELDS[mode]]
    if any(a.shape != (7,) or not np.isfinite(a).all() for a in arrays):
        raise ValueError("Action statistics must contain finite 7D vectors")
    low, high = arrays
    if np.any(high[:6] < (0 if mode == "mean_std" else low[:6])):
        raise ValueError(f"Invalid {mode} action statistics")
    mask = np.asarray(stats.get("mask", [True] * 6 + [False]))
    if mask.shape != (7,) or not np.array_equal(mask, [True] * 6 + [False]):
        raise ValueError("Simpler-Env requires six normalized deltas and a binary gripper")
    return low, high


def unnormalize_actions(actions, stats, mode="q99"):
    """[H,7] -> native xyz/Euler deltas + open gripper in {0,1}.

    Invert training normalization, including q99 constant dimensions.
    """
    actions = np.asarray(actions, dtype=np.float64)
    if (
        actions.ndim != 2
        or actions.shape[0] == 0
        or actions.shape[1] != 7
        or not np.isfinite(actions).all()
    ):
        raise ValueError(f"Expected finite nonempty actions [H,7], got {actions.shape}")
    low, high = statistics_pair(stats, mode)
    decoded = actions.copy()
    if mode == "mean_std":
        decoded[:, :6] = actions[:, :6] * high[:6] + low[:6]
    else:
        values = np.clip(actions[:, :6], -1, 1)
        decoded[:, :6] = (values + 1) * 0.5 * (high[:6] - low[:6]) + low[:6]
        if mode == "q99":
            decoded[:, :6] = np.where(high[:6] == low[:6], values + low[:6], decoded[:, :6])
    decoded[:, 6] = actions[:, 6] > 0.5
    return decoded


class AdaptiveEnsembler:
    """Inherited VLA-JEPA cosine weighting, aligned at the current timestep."""

    def __init__(self, horizon, alpha=0.1):
        self.history = deque(maxlen=horizon)
        self.alpha = alpha

    def reset(self):
        self.history.clear()

    def ensemble_action(self, chunk):
        self.history.append(chunk.copy())
        count = len(self.history)
        predictions = np.stack(
            [p[i] for i, p in zip(range(count - 1, -1, -1), self.history)]
        )
        ref = predictions[-1]
        similarity = np.sum(predictions * ref, axis=1) / (
            np.linalg.norm(predictions, axis=1) * np.linalg.norm(ref) + 1e-7
        )
        logits = self.alpha * similarity
        weights = np.exp(logits - logits.max())
        weights /= weights.sum()
        return np.sum(weights[:, None] * predictions, axis=0)


class SimplerPolicyClient:
    def __init__(
        self,
        policy_ckpt_path,
        policy_setup,
        host="127.0.0.1",
        port=17083,
        *,
        action_mode="ensemble",
        ensemble_horizon=None,
        ensemble_alpha=0.1,
        action_scale=1.0,
        client=None,
    ):
        self.config, self.statistics = read_model_config(policy_ckpt_path)
        setups = {"widowx_bridge": ("oxe_bridge", 7, 1), "google_robot": ("oxe_rt1", 2, 10)}
        if policy_setup not in setups or action_mode not in {"ensemble", "chunk", "first"}:
            raise ValueError("Unsupported policy setup or action mode")
        self.policy_setup = policy_setup
        tag, default_horizon, self.sticky_repeat = setups[policy_setup]
        data = self.config["datasets"]["action_data"]
        model = self.config["framework"]["action_model"]
        if data.get("with_state", False):
            raise ValueError("Simpler-Env eval supports with_state:false only; simulator state is not OXE state")
        if model["action_dim"] != 7:
            raise ValueError("Simpler-Env requires action_dim:7")
        self.action_horizon = model["action_horizon"]
        self.action_execution = model.get("action_execution", self.action_horizon)
        if (
            type(self.action_horizon) is not int
            or type(self.action_execution) is not int
            or not 1 <= self.action_execution <= self.action_horizon
        ):
            raise ValueError("Require integer 1 <= action_execution <= action_horizon")
        # Historical windows remain 7/2 for sufficiently long checkpoints.
        # Shorter chunks only contain this many overlapping predictions.
        horizon = (
            min(default_horizon, self.action_horizon)
            if ensemble_horizon is None
            else ensemble_horizon
        )
        if (
            type(horizon) is not int
            or horizon < 1
            or (action_mode == "ensemble" and horizon > self.action_horizon)
        ):
            raise ValueError("ensemble_horizon must be within checkpoint action_horizon")
        if (
            not np.isfinite(ensemble_alpha)
            or not np.isfinite(action_scale)
            or action_scale <= 0
        ):
            raise ValueError("Require finite ensemble alpha and positive action scale")
        self.mode = action_mode
        self.ensembler = AdaptiveEnsembler(horizon, ensemble_alpha)
        self.action_scale = action_scale
        self.normalization = data.get("action_normalization", "q99")
        self.action_stats = self.statistics[tag]["action"]
        statistics_pair(self.action_stats, self.normalization)
        if client is None:
            from evaluation.server.client import WebsocketClientPolicy

            client = WebsocketClientPolicy(host, port)
        self.client = client
        verify_server_checkpoint(self.client, policy_ckpt_path, self.config, self.statistics)
        self.reset(None)

    def close(self):
        self.client.close()

    def reset(self, task_description):
        self.task_description = task_description
        self.ensembler.reset()
        self.pending = deque()
        self.previous_gripper = None
        self.sticky_gripper = 0.0
        self.sticky_remaining = 0

    def step(self, image, task_description=None):
        if task_description is not None and task_description != self.task_description:
            self.reset(task_description)
        image = np.asarray(image)
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError("Expected uint8 RGB [H,W,3]")
        if (
            not isinstance(self.task_description, str)
            or not self.task_description.strip()
        ):
            raise ValueError("Expected a nonempty task instruction")
        if not self.pending:
            response = self.client.infer({"batch_images": [[image]], "instructions": [self.task_description]})
            if not response.get("ok", False):
                raise RuntimeError(f"Policy inference failed: {response.get('error', response)}")
            chunk = np.asarray(response["data"]["normalized_actions"])
            if chunk.shape != (1, self.action_horizon, 7):
                raise ValueError(f"Unexpected server actions shape {chunk.shape}")
            chunk = unnormalize_actions(chunk[0], self.action_stats, self.normalization)
            if self.mode == "ensemble":
                self.pending.append(self.ensembler.ensemble_action(chunk))
            else:
                self.pending.extend(
                    chunk[: self.action_execution if self.mode == "chunk" else 1]
                )
        native = self.pending.popleft()
        raw = {
            "world_vector": native[:3].copy(),
            "rotation_delta": native[3:6].copy(),
            "open_gripper": native[6:7].copy(),
        }
        from transforms3d.euler import euler2axangle

        axis, angle = euler2axangle(*native[3:6])
        if self.policy_setup == "widowx_bridge":
            gripper = 2.0 * (native[6] > 0.5) - 1.0
        else:
            # Preserve inherited Google hysteresis: latch previous target only
            # when a >0.5 transition begins, repeat its relative command 10 ticks.
            if self.previous_gripper is None:
                self.previous_gripper = native[6]
            relative = self.previous_gripper - native[6]
            if abs(relative) > 0.5 and self.sticky_remaining == 0:
                self.previous_gripper = native[6]
                self.sticky_gripper = relative
                self.sticky_remaining = self.sticky_repeat
            gripper = self.sticky_gripper if self.sticky_remaining else relative
            if self.sticky_remaining:
                self.sticky_remaining -= 1
        return raw, {
            "world_vector": native[:3] * self.action_scale,
            "rot_axangle": np.asarray(axis) * angle * self.action_scale,
            "gripper": np.array([gripper]),
            "terminate_episode": np.array([0.0]),
        }
