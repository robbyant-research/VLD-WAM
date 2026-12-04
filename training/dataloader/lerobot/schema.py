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


from enum import Enum

from numpydantic import NDArray
from pydantic import BaseModel, Field, field_serializer


class EmbodimentTag(Enum):
    ROBOTWIN_ALOHA = "robotwin_aloha"
    GR1 = "gr1"
    OXE_BRIDGE = "oxe_bridge"
    OXE_RT1 = "oxe_rt1"
    FRANKA = "franka"


# Robot type to embodiment tag mapping
ROBOT_TYPE_TO_EMBODIMENT_TAG = {
    "robotwin_aloha": EmbodimentTag.ROBOTWIN_ALOHA,
    "libero_franka": EmbodimentTag.FRANKA,
    "robocasa_gr1": EmbodimentTag.GR1,
    "oxe_bridge": EmbodimentTag.OXE_BRIDGE,
    "oxe_rt1": EmbodimentTag.OXE_RT1,
}


class ModalityConfig(BaseModel):
    """Ordered fields and temporal offsets relative to a sampled step."""

    delta_indices: list[int]
    modality_keys: list[str]


class RotationType(Enum):
    """Type of rotation representation"""

    AXIS_ANGLE = "axis_angle"
    QUATERNION = "quaternion"
    ROTATION_6D = "rotation_6d"
    MATRIX = "matrix"
    EULER_ANGLES_RPY = "euler_angles_rpy"
    EULER_ANGLES_RYP = "euler_angles_ryp"
    EULER_ANGLES_PRY = "euler_angles_pry"
    EULER_ANGLES_PYR = "euler_angles_pyr"
    EULER_ANGLES_YRP = "euler_angles_yrp"
    EULER_ANGLES_YPR = "euler_angles_ypr"


class LeRobotModalityField(BaseModel):
    original_key: str | None = None


class LeRobotStateActionMetadata(LeRobotModalityField):
    """A named slice of a raw LeRobot state/action column."""

    start: int
    end: int
    rotation_type: RotationType | None = None
    absolute: bool = True
    dtype: str = "float64"
    range: tuple[float, float] | None = None


class LeRobotStateMetadata(LeRobotStateActionMetadata):
    original_key: str | None = "observation.state"


class LeRobotActionMetadata(LeRobotStateActionMetadata):
    original_key: str | None = "action"


class LeRobotModalityMetadata(BaseModel):
    """Validate the field mappings read from meta/modality.json."""

    state: dict[str, LeRobotStateMetadata]
    action: dict[str, LeRobotActionMetadata]
    video: dict[str, LeRobotModalityField]
    annotation: dict[str, LeRobotModalityField] | None = None

    def get_key_meta(self, key: str) -> LeRobotModalityField:
        modality, _, name = key.partition(".")
        if modality not in {"state", "action", "video", "annotation"}:
            raise ValueError(f"Key: {key}, unexpected modality: {modality}")
        fields = getattr(self, modality)
        assert fields is not None, "Trying to get annotation metadata for a dataset with no annotations"
        if name not in fields:
            raise ValueError(
                f"Key: {key}, {modality} key {name} not found in metadata, "
                f"available {modality} keys: {fields.keys()}"
            )
        return fields[name]


class DatasetStatisticalValues(BaseModel):
    max: NDArray
    min: NDArray
    mean: NDArray
    std: NDArray
    q01: NDArray
    q99: NDArray

    @field_serializer("*", when_used="json")
    def serialize_ndarray(self, value: NDArray) -> list[float]:
        return value.tolist()


class DatasetStatistics(BaseModel):
    state: dict[str, DatasetStatisticalValues]
    action: dict[str, DatasetStatisticalValues]


class VideoMetadata(BaseModel):
    resolution: tuple[int, int]
    channels: int = Field(gt=0)
    fps: float = Field(gt=0)


class StateActionMetadata(BaseModel):
    absolute: bool
    rotation_type: RotationType | None = None
    shape: tuple[int, ...]
    continuous: bool


class DatasetModalities(BaseModel):
    video: dict[str, VideoMetadata]
    state: dict[str, StateActionMetadata]
    action: dict[str, StateActionMetadata]


class DatasetMetadata(BaseModel):
    """Validated modalities and normalization statistics for one embodiment."""

    statistics: DatasetStatistics
    modalities: DatasetModalities
    embodiment_tag: EmbodimentTag
