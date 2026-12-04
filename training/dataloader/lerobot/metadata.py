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

"""Load LeRobot modality metadata and assemble normalization contracts."""

from __future__ import annotations

import json

import numpy as np

from training.dataloader.lerobot.schema import (
    DatasetMetadata,
    EmbodimentTag,
    LeRobotModalityMetadata,
    LeRobotStateActionMetadata,
)

from .statistics import load_dataset_statistics, load_selected_statistics

LE_ROBOT_MODALITY_FILENAME = "meta/modality.json"
LE_ROBOT_INFO_FILENAME = "meta/info.json"


def read_modality_metadata(dataset) -> LeRobotModalityMetadata:
    """Get the metadata for the LeRobot dataset."""
    modality_meta_path = dataset.dataset_path / LE_ROBOT_MODALITY_FILENAME
    assert modality_meta_path.exists(), (
        f"Please provide a {LE_ROBOT_MODALITY_FILENAME} file in {dataset.dataset_path}"
    )
    with open(modality_meta_path, "r") as f:
        raw = json.load(f)
    if dataset.wrist_eef is not None:
        raw = dataset.wrist_eef.augment_metadata(raw)
    modality_meta = LeRobotModalityMetadata.model_validate(raw)
    return modality_meta


def load_metadata(dataset, embodiment_tag: EmbodimentTag) -> tuple[DatasetMetadata, LeRobotModalityMetadata, dict]:
    """Load the model metadata and its original LeRobot field/info mappings once."""
    simplified_modality_meta: dict[str, dict] = {}
    le_modality_meta = read_modality_metadata(dataset)
    for modality in ["state", "action"]:
        simplified_modality_meta[modality] = {}
        le_state_action_meta: dict[str, LeRobotStateActionMetadata] = getattr(le_modality_meta, modality)
        for subkey in le_state_action_meta:
            state_action_dtype = np.dtype(le_state_action_meta[subkey].dtype)
            if np.issubdtype(state_action_dtype, np.floating):
                continuous = True
            else:
                continuous = False
            simplified_modality_meta[modality][subkey] = {
                "absolute": le_state_action_meta[subkey].absolute,
                "rotation_type": le_state_action_meta[subkey].rotation_type,
                "shape": [le_state_action_meta[subkey].end - le_state_action_meta[subkey].start],
                "continuous": continuous,
            }
    le_info_path = dataset.dataset_path / LE_ROBOT_INFO_FILENAME
    assert le_info_path.exists(), f"Please provide a {LE_ROBOT_INFO_FILENAME} file in {dataset.dataset_path}"
    with open(le_info_path, "r") as f:
        le_info = json.load(f)
    simplified_modality_meta["video"] = {}
    for new_key in le_modality_meta.video:
        original_key = le_modality_meta.video[new_key].original_key
        if original_key is None:
            original_key = new_key
        le_video_meta = le_info["features"][original_key]
        height = le_video_meta["shape"][le_video_meta["names"].index("height")]
        width = le_video_meta["shape"][le_video_meta["names"].index("width")]
        try:
            channels = le_video_meta["shape"][le_video_meta["names"].index("channel")]
            fps = le_video_meta["video_info"]["video.fps"]
        except (ValueError, KeyError):
            channels = le_video_meta["info"]["video.channels"]
            fps = le_video_meta["info"]["video.fps"]
        simplified_modality_meta["video"][new_key] = {"resolution": [width, height], "channels": channels, "fps": fps}
    required_statistics_keys = set()
    for modality in (le_modality_meta.state, le_modality_meta.action):
        for subkey, subkey_meta in modality.items():
            required_statistics_keys.add(subkey_meta.original_key or subkey)
    selected_subset = dataset.episode_slice is not None and (
        dataset.episode_slice.start is not None
        or dataset.episode_slice.stop is not None
    )
    if selected_subset or dataset.wrist_eef is not None:
        le_statistics = load_selected_statistics(dataset, required_statistics_keys, le_info)
    else:
        le_statistics = load_dataset_statistics(dataset.dataset_path, required_statistics_keys)
    dataset_statistics = {}
    for our_modality in ["state", "action"]:
        dataset_statistics[our_modality] = {}
        for subkey in simplified_modality_meta[our_modality]:
            dataset_statistics[our_modality][subkey] = {}
            state_action_meta = le_modality_meta.get_key_meta(f"{our_modality}.{subkey}")
            assert isinstance(state_action_meta, LeRobotStateActionMetadata)
            le_modality = state_action_meta.original_key or subkey
            for stat_name in le_statistics[le_modality]:
                indices = np.arange(state_action_meta.start, state_action_meta.end)
                stat = np.array(le_statistics[le_modality][stat_name])
                dataset_statistics[our_modality][subkey][stat_name] = stat[indices].tolist()
    metadata = DatasetMetadata(
        statistics=dataset_statistics,
        modalities=simplified_modality_meta,
        embodiment_tag=embodiment_tag,
    )
    return (metadata, le_modality_meta, le_info)
