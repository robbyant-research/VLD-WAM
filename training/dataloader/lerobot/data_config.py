# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted for VLD-WAM; upstream terms and notices are retained in LICENSE.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


from training.dataloader.lerobot.schema import ModalityConfig
from training.dataloader.lerobot.transforms.base import ComposedModalityTransform
from training.dataloader.lerobot.transforms.state_action import (
    GR1WristEEFTransform,
    StateActionSinCosTransform,
    StateActionToTensor,
    StateActionTransform,
)


def _modality_config(config, *, current_state=False):
    """Keep modality order fixed; joint datasets use current state/language only."""
    current_indices = [0] if current_state else config.observation_indices
    return {
        "video": ModalityConfig(delta_indices=config.observation_indices, modality_keys=config.video_keys),
        "state": ModalityConfig(delta_indices=current_indices, modality_keys=config.state_keys),
        "action": ModalityConfig(delta_indices=config.action_indices, modality_keys=config.action_keys),
        "language": ModalityConfig(delta_indices=current_indices, modality_keys=config.language_keys),
    }


class Libero4in1DataConfig:
    pause_filter_action_mode = "delta_eef"
    video_keys = ["video.primary_image", "video.wrist_image"]

    state_keys = [
        "state.x",
        "state.y",
        "state.z",
        "state.roll",
        "state.pitch",
        "state.yaw",
        "state.pad",
        "state.gripper",
    ]
    action_keys = [
        "action.x",
        "action.y",
        "action.z",
        "action.roll",
        "action.pitch",
        "action.yaw",
        "action.gripper",
    ]

    language_keys = ["annotation.human.action.task_description"]

    def __init__(
        self,
        observation_indices,
        action_indices,
        *,
        state_normalization="min_max",
        action_normalization="min_max",
    ):
        self.observation_indices = observation_indices
        self.action_indices = action_indices
        if state_normalization not in {"none", "min_max", "mean_std", "q99"}:
            raise ValueError(
                "LIBERO state_normalization must be 'none', 'min_max', "
                "'mean_std', or 'q99', "
                f"got {state_normalization!r}"
            )
        self.state_normalization = state_normalization
        if action_normalization not in {"min_max", "mean_std", "q99"}:
            raise ValueError(
                "LIBERO action_normalization must be 'min_max', 'mean_std', "
                f"or 'q99', got {action_normalization!r}"
            )
        self.action_normalization = action_normalization

    def modality_config(self):
        return _modality_config(self)

    def transform(self):
        # State contract: absolute EEF position (3), axis-angle rotation (3),
        # and gripper qpos (2); all eight dimensions use the selected mode.
        transforms = [StateActionToTensor(apply_to=self.state_keys)]
        if self.state_normalization != "none":
            transforms.append(
                StateActionTransform(
                    apply_to=self.state_keys,
                    normalization_modes={
                        key: self.state_normalization for key in self.state_keys
                    },
                )
            )

        # Normalize only the six continuous step-wise delta dimensions;
        # leave the binary gripper untouched.
        transforms.extend(
            [
                StateActionToTensor(apply_to=self.action_keys),
                StateActionTransform(
                    apply_to=self.action_keys,
                    normalization_modes={
                        key: self.action_normalization for key in self.action_keys[:6]
                    },
                ),
            ]
        )

        return ComposedModalityTransform(transforms=transforms)


class RoboCasaGR1DataConfig:
    """RoboCasa GR-1 active upper-body joint contract.

    The public LeRobot files store 44 joint slots. This config selects only
    the 29 simulator-controlled dimensions. State and action follow the
    GR00T GR-1 modality order before per-group state sin/cos encoding:

    ``left_arm(7), right_arm(7), left_hand(6), right_hand(6), waist(3)``.

    Raw state consists of 29 absolute joint values; the configured ``sin_cos``
    mode encodes them as 58 features before entering the policy. The 29D
    absolute-joint action target uses the same group order and keeps the
    dataset's absolute joint targets. Video may span a longer temporal window
    for dynamics supervision, while state and episode-level language are
    sampled only at the current step.
    """

    video_keys = ["video.ego_view"]
    state_keys = [
        "state.left_arm",
        "state.right_arm",
        "state.left_hand",
        "state.right_hand",
        "state.waist",
    ]
    action_keys = [
        "action.left_arm",
        "action.right_arm",
        "action.left_hand",
        "action.right_hand",
        "action.waist",
    ]
    pause_filter_action_mode = "absolute_joint"
    # Filter on native controlled joints; derived wrist features do not change it.
    pause_filter_action_keys = tuple(action_keys)

    language_keys = ["episode.remarks"]
    episode_language_key = "remarks"
    absolute_action_padding = "first_last"

    def __init__(
        self,
        observation_indices,
        action_indices,
        *,
        state_normalization="sin_cos",
        action_normalization="mean_std",
        augment_wrist_eef=False,
    ):
        self.augment_wrist_eef = augment_wrist_eef
        if augment_wrist_eef:
            from training.dataloader.lerobot.wrist_eef import JOINT_GROUPS, WRIST_GROUPS

            names = [name for name, _ in JOINT_GROUPS + WRIST_GROUPS]
            self.state_keys = [f"state.{name}" for name in names]
            self.action_keys = [f"action.{name}" for name in names]
            if state_normalization != "sin_cos" or action_normalization != "mean_std":
                raise ValueError("Wrist EEF requires sin_cos state and mean_std action normalization")
        self.observation_indices = observation_indices
        self.action_indices = action_indices
        if state_normalization not in {
            "none",
            "min_max",
            "mean_std",
            "q99",
            "sin_cos",
        }:
            raise ValueError(
                "RoboCasa GR-1 state_normalization must be 'none', 'min_max', "
                f"'mean_std', 'q99', or 'sin_cos', got {state_normalization!r}"
            )
        self.state_normalization = state_normalization
        if action_normalization not in {"mean_std", "min_max", "q99"}:
            raise ValueError(
                "RoboCasa GR-1 action_normalization must be 'mean_std', "
                f"'min_max', or 'q99', got {action_normalization!r}"
            )
        self.action_normalization = action_normalization

    def modality_config(self):
        return _modality_config(self, current_state=True)

    def transform(self):
        if self.augment_wrist_eef:
            return ComposedModalityTransform(
                transforms=[GR1WristEEFTransform(apply_to=self.state_keys + self.action_keys)]
            )
        transforms = [StateActionToTensor(apply_to=self.state_keys)]
        if self.state_normalization == "sin_cos":
            transforms.append(StateActionSinCosTransform(apply_to=self.state_keys))
        elif self.state_normalization != "none":
            transforms.append(
                StateActionTransform(
                    apply_to=self.state_keys,
                    normalization_modes={
                        key: self.state_normalization for key in self.state_keys
                    },
                )
            )
        transforms.extend(
            [
                StateActionToTensor(apply_to=self.action_keys),
                StateActionTransform(
                    apply_to=self.action_keys,
                    normalization_modes={
                        key: self.action_normalization for key in self.action_keys
                    },
                ),
            ]
        )
        return ComposedModalityTransform(transforms=transforms)


class OxeRT1DataConfig:
    """Fractal/RT-1 native delta actions; keep its statistics separate from Bridge."""

    pause_filter_action_mode = "delta_eef"

    video_keys = ["video.image"]
    state_keys = [
        "state.x",
        "state.y",
        "state.z",
        "state.rx",
        "state.ry",
        "state.rz",
        "state.rw",
        "state.gripper",
    ]
    action_keys = [
        "action.x",
        "action.y",
        "action.z",
        "action.roll",
        "action.pitch",
        "action.yaw",
        "action.gripper",
    ]
    language_keys = ["annotation.human.action.task_description"]

    def __init__(
        self,
        observation_indices,
        action_indices,
        *,
        state_normalization="q99",
        action_normalization="q99",
    ):
        self.observation_indices = observation_indices
        self.action_indices = action_indices
        if state_normalization not in {"none", "q99", "min_max", "mean_std"}:
            raise ValueError(f"Unsupported Simpler state_normalization: {state_normalization!r}")
        if action_normalization not in {"q99", "min_max", "mean_std"}:
            raise ValueError(f"Unsupported Simpler action_normalization: {action_normalization!r}")
        self.state_normalization = state_normalization
        self.action_normalization = action_normalization

    def modality_config(self):
        return _modality_config(self)

    def transform(self):
        transforms = [
            # state transforms
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes=(
                    {
                        key: (
                            "binary"
                            if key == "state.gripper"
                            else self.state_normalization
                        )
                        for key in self.state_keys
                    }
                    if self.state_normalization != "none"
                    else {}
                ),
            ),
            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes={
                    key: (
                        "binary"
                        if key == "action.gripper"
                        else self.action_normalization
                    )
                    for key in self.action_keys
                },
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)


class OxeBridgeDataConfig(OxeRT1DataConfig):
    """Bridge shares RT-1 preprocessing, with its own fields and statistics."""

    video_keys = ["video.image_0"]
    state_keys = [
        "state.x",
        "state.y",
        "state.z",
        "state.roll",
        "state.pitch",
        "state.yaw",
        "state.pad",
        "state.gripper",
    ]


class RoboTwinDataConfig:
    """Three real RGB views; current 14D qpos; future absolute qpos targets.

    Joint order: left arm(6), left gripper, right arm(6), right gripper.
    All 14 dimensions, including continuous grippers, use mean/std scaling.
    Targets at padded steps hold the last target and are loss-masked by loader.
    """

    video_key_indices = [0, 1, 2]
    video_keys = ["video.head", "video.left_wrist", "video.right_wrist"]
    state_keys = ["state.joints"]
    action_keys = ["action.joints"]
    language_keys = ["annotation.task"]
    absolute_action_padding = "first_last"
    pause_filter_action_mode = "absolute_joint"
    pause_filter_action_keys = ("action.joints",)

    def __init__(
        self,
        observation_indices,
        action_indices,
        *,
        state_normalization="mean_std",
        action_normalization="mean_std",
    ):
        if state_normalization != "mean_std" or action_normalization != "mean_std":
            raise ValueError("RoboTwin requires explicit mean_std state/action normalization")
        self.observation_indices = observation_indices
        self.action_indices = action_indices

    def modality_config(self):
        return _modality_config(self, current_state=True)

    def transform(self):
        keys = self.state_keys + self.action_keys
        return ComposedModalityTransform(
            transforms=[
                StateActionToTensor(apply_to=keys),
                StateActionTransform(
                    apply_to=keys, normalization_modes={key: "mean_std" for key in keys}
                ),
            ]
        )


ROBOT_TYPE_CONFIG_MAP = {
    "libero_franka": Libero4in1DataConfig,
    "robocasa_gr1": RoboCasaGR1DataConfig,
    "oxe_rt1": OxeRT1DataConfig,
    "oxe_bridge": OxeBridgeDataConfig,
    "robotwin_aloha": RoboTwinDataConfig,
}
