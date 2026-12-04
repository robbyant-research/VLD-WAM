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

"""LeRobot episode reading and deterministic mixed robot batches."""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from accelerate.logging import get_logger
from PIL import Image
from torch.utils.data import Dataset

from training.dataloader.lerobot.schema import DatasetMetadata, EmbodimentTag, LeRobotModalityMetadata
from training.dataloader.lerobot.transforms.base import ComposedModalityTransform
from training.dataloader.lerobot.video import get_frames_by_timestamps

from .indexing import load_episode_metadata, load_step_index, parse_episode_slice
from .metadata import load_metadata
from .schema import ModalityConfig
from .statistics import (
    get_used_modality_keys,
    merge_metadata,
    used_statistics,
    write_statistics,
)

logger = get_logger(__name__)
LE_ROBOT_TASKS_FILENAME = "meta/tasks.jsonl"


def safe_hash(input_tuple: tuple) -> int:
    """Stable 128-bit sampling seed from (epoch, sample index, configured seed)."""
    digest = hashlib.sha256(repr(input_tuple).encode("utf-8")).hexdigest()
    return int(digest, 16) & ((1 << 128) - 1)


class LeRobotSingleDataset(Dataset):
    """Read configured video, state, action and language windows from LeRobot episodes."""

    def __init__(
        self,
        dataset_path: Path | str,
        modality_configs: dict[str, ModalityConfig],
        embodiment_tag: str | EmbodimentTag,
        transforms: ComposedModalityTransform | None = None,
        delete_pause_frame: bool = False,
        pause_filter_action_mode: str | None = None,
        pause_filter_action_keys: Sequence[str] | None = None,
        video_key_indices: Sequence[int] | None = None,
        episode_language_key: str | None = None,
        episode_slice: int | str | None = None,
        absolute_action_padding: str = "zero",
        augment_wrist_eef: bool = False,
    ):
        """Initialize the dataset."""
        if not Path(dataset_path).exists():
            raise FileNotFoundError(f"Dataset path {dataset_path} does not exist")
        self.delete_pause_frame = delete_pause_frame
        self.pause_filter_action_mode = pause_filter_action_mode
        self.pause_filter_action_keys = (
            tuple(pause_filter_action_keys)
            if pause_filter_action_keys is not None
            else None
        )
        if delete_pause_frame and pause_filter_action_mode not in {"delta_eef", "absolute_joint"}:
            raise ValueError("Pause filtering requires an explicit delta_eef or absolute_joint action contract")
        self.video_key_indices = (
            tuple(video_key_indices) if video_key_indices is not None else None
        )
        self.episode_language_key = episode_language_key
        self.episode_slice_expression = episode_slice
        self.episode_slice = parse_episode_slice(episode_slice)
        if absolute_action_padding not in {"zero", "first_last"}:
            raise ValueError("absolute_action_padding must be 'zero' or 'first_last'")
        self.absolute_action_padding = absolute_action_padding
        self.modality_configs = modality_configs
        self.transforms = (
            transforms
            if transforms is not None
            else ComposedModalityTransform(transforms=[])
        )
        self._dataset_path = Path(dataset_path)
        self._dataset_name = self._dataset_path.name
        if isinstance(embodiment_tag, EmbodimentTag):
            self.tag = embodiment_tag.value
        else:
            self.tag = embodiment_tag
        self._episode_metadata = load_episode_metadata(self)
        self.wrist_eef = None
        if augment_wrist_eef:
            if self.tag != EmbodimentTag.GR1.value:
                raise ValueError("Wrist EEF replay requires GR1")
            from .wrist_eef import WristEEFReplay

            self.wrist_eef = WristEEFReplay(self.dataset_path, self._episode_metadata)
        (self._metadata, self._lerobot_modality_meta, self._lerobot_info_meta) = (
            load_metadata(self, EmbodimentTag(self.tag))
        )
        self._data_path_pattern = self.lerobot_info_meta["data_path"]
        self._video_path_pattern = self.lerobot_info_meta["video_path"]
        self._chunk_size = self.lerobot_info_meta["chunks_size"]
        self._episode_metadata_by_index = {
            int(episode["episode_index"]): episode for episode in self._episode_metadata
        }
        self._tasks = self._get_tasks()
        self.curr_traj_data = None
        self.curr_traj_id = None
        self._stacked_columns = {}
        (self._trajectory_ids, self._trajectory_lengths) = self._get_trajectories()
        self._trajectory_index_by_id = {
            trajectory_id: np.int64(index)
            for (index, trajectory_id) in enumerate(self._trajectory_ids)
        }
        self._modality_keys = self._get_modality_keys()
        self.video_key_indices = self._get_video_key_indices()
        self._delta_indices = self._get_delta_indices()
        self._all_steps = load_step_index(self)
        self.set_transforms_metadata(self.metadata)
        self.set_epoch(0)
        logger.info(f"Initialized dataset {self.dataset_name} with {embodiment_tag}")
        self._check_integrity()

    @property
    def dataset_path(self) -> Path:
        return self._dataset_path

    @property
    def metadata(self) -> DatasetMetadata:
        return self._metadata

    @property
    def trajectory_ids(self) -> np.ndarray:
        return self._trajectory_ids

    @property
    def trajectory_lengths(self) -> np.ndarray:
        """Episode lengths in the same order as trajectory_ids."""
        return self._trajectory_lengths

    @property
    def all_steps(self) -> list[tuple[int, int]]:
        """Valid (episode_index, start_frame) pairs in episode/frame order."""
        return self._all_steps

    @property
    def modality_keys(self) -> dict:
        return self._modality_keys

    @property
    def delta_indices(self) -> dict[str, np.ndarray]:
        """Temporal offsets for each configured modality field."""
        return self._delta_indices

    @property
    def dataset_name(self) -> str:
        return self._dataset_name

    @property
    def lerobot_modality_meta(self) -> LeRobotModalityMetadata:
        return self._lerobot_modality_meta

    @property
    def lerobot_info_meta(self) -> dict:
        return self._lerobot_info_meta

    @property
    def data_path_pattern(self) -> str:
        return self._data_path_pattern

    @property
    def video_path_pattern(self) -> str:
        return self._video_path_pattern

    @property
    def chunk_size(self) -> int:
        return self._chunk_size

    @property
    def tasks(self) -> pd.DataFrame:
        return self._tasks

    def _get_trajectories(self) -> tuple[np.ndarray, np.ndarray]:
        """Get the trajectories in the dataset."""
        trajectory_ids = []
        trajectory_lengths = []
        for episode in self._episode_metadata:
            trajectory_ids.append(episode["episode_index"])
            trajectory_lengths.append(episode["length"])
        return (np.array(trajectory_ids), np.array(trajectory_lengths))

    def _get_modality_keys(self) -> dict:
        """Get the modality keys for the dataset.
        The keys are the modality names, and the values are the keys for each modality.
        See property `modality_keys` for the expected format.
        """
        modality_keys = defaultdict(list)
        for modality, config in self.modality_configs.items():
            modality_keys[modality] = config.modality_keys
        return modality_keys

    def _get_delta_indices(self) -> dict[str, np.ndarray]:
        """Restructure the delta indices to use modality.key as keys instead of just the modalities."""
        delta_indices: dict[str, np.ndarray] = {}
        for config in self.modality_configs.values():
            for key in config.modality_keys:
                delta_indices[key] = np.array(config.delta_indices)
        return delta_indices

    def _get_video_key_indices(self) -> tuple[int, ...]:
        keys = self.modality_keys["video"]
        indices = self.video_key_indices
        if indices is None:
            if len(keys) > 2:
                raise ValueError(
                    f"Dataset {self.dataset_name!r} exposes {len(keys)} video keys but does not define video_key_indices"
                )
            indices = tuple(range(len(keys)))
        if not indices or any(index < 0 or index >= len(keys) for index in indices):
            raise ValueError(f"Invalid video_key_indices {indices} for {len(keys)} video keys")
        return indices

    def _get_tasks(self) -> pd.DataFrame:
        """Get the tasks for the dataset."""
        tasks_path = self.dataset_path / LE_ROBOT_TASKS_FILENAME
        with open(tasks_path, "r") as f:
            tasks = [json.loads(line) for line in f]
        df = pd.DataFrame(tasks)
        return df.set_index("task_index")

    def _check_integrity(self):
        """Use the config to check if the keys are valid and detect silent data corruption."""
        ERROR_MSG_HEADER = f"Error occurred in initializing dataset {self.dataset_name}:\n"
        for modality_config in self.modality_configs.values():
            for key in modality_config.modality_keys:
                if key.startswith("episode."):
                    expected_key = (
                        None
                        if self.episode_language_key is None
                        else f"episode.{self.episode_language_key}"
                    )
                    if key != expected_key:
                        raise ValueError(
                            ERROR_MSG_HEADER
                            + f"Episode language key {key!r} does not match episode_language_key={self.episode_language_key!r}"
                        )
                    continue
                try:
                    self.lerobot_modality_meta.get_key_meta(key)
                except Exception as e:
                    raise ValueError(ERROR_MSG_HEADER + f"Unable to find key {key} in modality metadata:\n{e}")

    def set_transforms_metadata(self, metadata: DatasetMetadata):
        """Set the metadata for the transforms. This is useful for transforms that need to know the metadata, such as the normalization values."""
        self.transforms.set_metadata(metadata)

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.all_steps)

    def __str__(self) -> str:
        """Get the description of the dataset."""
        return f"{self.dataset_name} ({len(self)} steps)"

    def __getitem__(self, index: int) -> dict:
        """Get the data for a single step in a trajectory."""
        (trajectory_id, base_index) = self.all_steps[index]
        data = self.get_step_data(trajectory_id, base_index)
        images = []
        for video_key in self.modality_keys["video"]:
            image = data[video_key][0]
            image = Image.fromarray(image, mode="RGB")
            images.append(image)
        language = data[self.modality_keys["language"][0]][0]
        action = []
        for action_key in self.modality_keys["action"]:
            action.append(data[action_key])
        action = np.concatenate(action, axis=1)
        return dict(action=action, image=images, language=language)

    def get_step_data(self, trajectory_id: int, base_index: int) -> dict:
        """Get the RAW data for a single step in a trajectory. No transforms are applied."""
        data = {}
        self.curr_traj_data = self.get_trajectory_data(trajectory_id)
        for modality in self.modality_keys:
            for key in self.modality_keys[modality]:
                data[key] = self.get_data_by_modality(trajectory_id, modality, key, base_index)
        return data

    def get_trajectory_data(self, trajectory_id: int) -> pd.DataFrame:
        """Keep one decoded parquet trajectory per dataset worker."""
        if self.curr_traj_id != trajectory_id or self.curr_traj_data is None:
            parquet_path = self.dataset_path / self.data_path_pattern.format(
                episode_chunk=self.get_episode_chunk(trajectory_id),
                episode_index=trajectory_id,
            )
            assert parquet_path.exists(), f"Parquet file not found at {parquet_path}"
            data = (
                self.wrist_eef.read(parquet_path)
                if self.wrist_eef
                else pd.read_parquet(parquet_path)
            )
            self.curr_traj_data = data
            self.curr_traj_id = trajectory_id
            self._stacked_columns.clear()
        return self.curr_traj_data

    def get_trajectory_index(self, trajectory_id: int) -> int:
        """Look up the selected-episode position without scanning every episode."""
        try:
            return self._trajectory_index_by_id[trajectory_id]
        except KeyError:
            trajectory_indices = np.where(self.trajectory_ids == trajectory_id)[0]
            raise ValueError(
                f"Error finding trajectory index for {trajectory_id}, found trajectory_indices={trajectory_indices!r}"
            )

    def get_episode_chunk(self, ep_index: int) -> int:
        """Get the chunk index for an episode index."""
        return ep_index // self.chunk_size

    def retrieve_data_and_pad(
        self,
        array: np.ndarray,
        step_indices: np.ndarray,
        max_length: int,
        padding_strategy: str = "first_last",
    ) -> np.ndarray:
        """Gather a temporal window, with zero or endpoint padding outside the episode."""
        front_padding_indices = step_indices < 0
        end_padding_indices = step_indices >= max_length
        padding_positions = np.logical_or(front_padding_indices, end_padding_indices)
        raw_data = array[step_indices[~padding_positions]]
        assert isinstance(raw_data, np.ndarray), f"type(raw_data)={type(raw_data)!r}"
        if raw_data.ndim == 1:
            expected_shape = (len(step_indices),)
        else:
            expected_shape = (len(step_indices), *array.shape[1:])
        # Keep float64 padding/output to preserve the original normalization numerics.
        output = np.zeros(expected_shape)
        output[~padding_positions] = raw_data
        if padding_positions.any():
            if padding_strategy == "first_last":
                front_padding_data = array[0]
                end_padding_data = array[-1]
                output[front_padding_indices] = front_padding_data
                output[end_padding_indices] = end_padding_data
            elif padding_strategy == "zero":
                output[padding_positions] = 0
            else:
                raise ValueError(f"Invalid padding strategy: {padding_strategy}")
        return output

    def get_video_path(self, trajectory_id: int, key: str) -> Path:
        chunk_index = self.get_episode_chunk(trajectory_id)
        original_key = self.lerobot_modality_meta.video[key].original_key
        if original_key is None:
            original_key = key
        video_filename = self.video_path_pattern.format(
            episode_chunk=chunk_index,
            episode_index=trajectory_id,
            video_key=original_key,
        )
        return self.dataset_path / video_filename

    def get_video(self, trajectory_id: int, key: str, base_index: int) -> np.ndarray:
        """Get the video frames for a trajectory by a base index."""
        step_indices = self.delta_indices[key] + base_index
        trajectory_index = self.get_trajectory_index(trajectory_id)
        step_indices = np.maximum(step_indices, 0)
        step_indices = np.minimum(step_indices, self.trajectory_lengths[trajectory_index] - 1)
        assert key.startswith("video."), (f"Video key must start with 'video.', got {key}")
        key = key.replace("video.", "")
        video_path = self.get_video_path(trajectory_id, key)
        assert self.curr_traj_data is not None, (f"No data found for trajectory_id={trajectory_id!r}")
        assert "timestamp" in self.curr_traj_data.columns, (f"No timestamp found in trajectory_id={trajectory_id!r}")
        timestamp: np.ndarray = self.curr_traj_data["timestamp"].to_numpy()
        video_timestamp = timestamp[step_indices]
        return get_frames_by_timestamps(video_path.as_posix(), video_timestamp)

    def get_state_or_action(self, trajectory_id: int, modality: str, key: str, base_index: int) -> np.ndarray:
        """Get state/action values as ``[T, D]`` in configured temporal order."""
        step_indices = self.delta_indices[key] + base_index
        trajectory_index = self.get_trajectory_index(trajectory_id)
        max_length = self.trajectory_lengths[trajectory_index]
        assert key.startswith(modality + "."), (f"{key} must start with {modality + '.'}, got {key}")
        key = key.replace(modality + ".", "")
        le_state_or_action_cfg = getattr(self.lerobot_modality_meta, modality)
        le_key = le_state_or_action_cfg[key].original_key
        if le_key is None:
            le_key = key
        assert self.curr_traj_data is not None, (f"No data found for trajectory_id={trajectory_id!r}")
        assert le_key in self.curr_traj_data.columns, (f"No {le_key} found in trajectory_id={trajectory_id!r}")
        if le_key not in self._stacked_columns:
            self._stacked_columns[le_key] = np.stack(self.curr_traj_data[le_key])
        data_array = self._stacked_columns[le_key]
        assert data_array.ndim == 2, (f"Expected 2D array, got key {le_key} is{data_array.shape} array")
        field = le_state_or_action_cfg[key]
        if not 0 <= field.start < field.end <= data_array.shape[1]:
            raise ValueError(f"Invalid field bounds for {modality}.{key}: {field.start}:{field.end}")
        data_array = data_array[:, field.start : field.end]
        state_or_action_cfg = getattr(self.metadata.modalities, modality)[key]
        return self.retrieve_data_and_pad(
            array=data_array,
            step_indices=step_indices,
            max_length=max_length,
            padding_strategy=self.absolute_action_padding
            if modality == "action" and state_or_action_cfg.absolute
            else "zero",
        )

    def get_language(self, trajectory_id: int, key: str, base_index: int) -> list[str]:
        """Get the language annotation data for a trajectory by step indices."""
        step_indices = self.delta_indices[key] + base_index
        if key.startswith("episode."):
            if self.episode_language_key is None:
                raise ValueError(
                    f"Episode language key {key!r} was requested without episode_language_key configuration"
                )
            expected_key = f"episode.{self.episode_language_key}"
            if key != expected_key:
                raise ValueError(f"Episode language key {key!r} does not match {expected_key!r}")
            episode = self._episode_metadata_by_index[int(trajectory_id)]
            language = episode[self.episode_language_key]
            return [language] * len(step_indices)
        assert self.curr_traj_data is not None, (f"No data found for trajectory_id={trajectory_id!r}")
        trajectory_index = self.get_trajectory_index(trajectory_id)
        max_length = self.trajectory_lengths[trajectory_index]
        step_indices = np.maximum(step_indices, 0)
        step_indices = np.minimum(step_indices, max_length - 1)
        assert key.startswith("annotation."), (f"Language key must start with 'annotation.', got {key}")
        subkey = key.replace("annotation.", "")
        annotation_meta = self.lerobot_modality_meta.annotation
        assert annotation_meta is not None, f"Annotation metadata is None for {subkey}"
        assert subkey in annotation_meta, (
            f"Annotation key {subkey} not found in metadata, available annotation keys: {annotation_meta.keys()}"
        )
        subkey_meta = annotation_meta[subkey]
        original_key = subkey_meta.original_key
        if original_key is None:
            original_key = key
        task_indices = self.curr_traj_data[original_key].to_numpy()[step_indices]
        return self.tasks.loc[task_indices]["task"].tolist()

    def get_data_by_modality(self, trajectory_id: int, modality: str, key: str, base_index: int):
        """Read one configured modality field at a temporal start."""
        if modality == "video":
            return self.get_video(trajectory_id, key, base_index)
        elif modality == "state" or modality == "action":
            return self.get_state_or_action(trajectory_id, modality, key, base_index)
        elif modality == "language":
            return self.get_language(trajectory_id, key, base_index)
        else:
            raise ValueError(f"Invalid modality: {modality}")

    def save_dataset_statistics(self, save_path: Path | str, format: str = "json") -> None:
        """Export configured fields in the same order as the model input tensors."""
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        (action_keys, state_keys) = get_used_modality_keys(self.modality_keys)
        statistics = used_statistics(self.metadata, action_keys, state_keys)
        statistics["num_transitions"] = len(self)
        statistics["num_trajectories"] = len(self.trajectory_ids)
        save_path = write_statistics({self.tag: statistics}, save_path, format)
        logger.info(f"Single dataset statistics saved to: {save_path}")


class LeRobotMixtureDataset(Dataset):
    """Sample weighted datasets deterministically and assemble normalized model inputs."""

    def __init__(
        self,
        data_mixture: Sequence[tuple[LeRobotSingleDataset, float]],
        mode: str,
        balance_dataset_weights: bool = True,
        step_sampling: str = "uniform_steps",
        with_state: bool = False,
        seed: int = 42,
        max_retries: int = 10,
        metadata_config: dict | None = None,
    ):
        """Initialize the mixture dataset."""
        datasets: list[LeRobotSingleDataset] = []
        dataset_sampling_weights: list[float] = []
        for dataset, weight in data_mixture:
            if len(dataset) == 0:
                logger.info(f"Warning: Skipping empty dataset {dataset.dataset_name}")
                continue
            datasets.append(dataset)
            dataset_sampling_weights.append(weight)
        if len(datasets) == 0:
            raise ValueError("No valid datasets found in the mixture. All datasets are empty.")
        self.datasets = datasets
        if step_sampling != "uniform_steps":
            raise ValueError(f"Unsupported step_sampling {step_sampling!r}; expected 'uniform_steps'")
        if max_retries <= 0:
            raise ValueError("max_retries must be positive")
        self.max_retries = max_retries
        self.seed = seed
        self.mode = mode
        self.with_state = with_state
        self._dataset_lengths = np.array([len(dataset) for dataset in self.datasets])
        logger.info(f"Dataset lengths: {self._dataset_lengths}")
        self._dataset_sampling_weights = np.asarray(dataset_sampling_weights)
        if self._dataset_sampling_weights.dtype.kind not in "fiu":
            raise ValueError("Dataset sampling weights must be real numbers")
        if self._dataset_sampling_weights.dtype.kind in "iu":
            self._dataset_sampling_weights = self._dataset_sampling_weights.astype(np.float64)
        if not np.isfinite(self._dataset_sampling_weights).all() or np.any(self._dataset_sampling_weights <= 0):
            raise ValueError("Dataset sampling weights must be finite and positive")
        if balance_dataset_weights:
            self._dataset_sampling_weights *= self._dataset_lengths
        weights_sum = self._dataset_sampling_weights.sum()
        if not np.isfinite(weights_sum) or weights_sum <= 0:
            raise ValueError("Dataset sampling weight sum must be finite and positive")
        self._dataset_sampling_weights /= weights_sum
        if np.any(self._dataset_sampling_weights == 0):
            raise ValueError("Dataset sampling weights underflowed during normalization")
        self._primary_dataset_indices = np.array(dataset_sampling_weights) == 1.0
        if not np.any(self._primary_dataset_indices):
            logger.info(f"Warning: No dataset with weight 1.0 found. Original weights: {dataset_sampling_weights}")
            max_weight = max(dataset_sampling_weights)
            self._primary_dataset_indices = np.array(dataset_sampling_weights) == max_weight
            logger.info(f"Using datasets with maximum weight {max_weight} as primary: {self._primary_dataset_indices}")
        self._length = int((self.dataset_lengths / self.dataset_sampling_weights)[self.primary_dataset_indices].max())
        self.set_epoch(0)
        self.update_metadata(metadata_config or {"percentile_mixing_method": "min_max"})

    @property
    def dataset_lengths(self) -> np.ndarray:
        return self._dataset_lengths

    @property
    def dataset_sampling_weights(self) -> np.ndarray:
        return self._dataset_sampling_weights

    @property
    def primary_dataset_indices(self) -> np.ndarray:
        return self._primary_dataset_indices

    def __str__(self) -> str:
        dataset_descriptions = []
        for dataset, weight in zip(self.datasets, self.dataset_sampling_weights):
            dataset_description = {"Dataset": str(dataset), "Sampling weight": float(weight)}
            dataset_descriptions.append(dataset_description)
        return json.dumps({"Mixture dataset": dataset_descriptions}, indent=2)

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def sample_step(self, index: int) -> tuple[LeRobotSingleDataset, int, int]:
        """Sample a dataset, then sample uniformly over all of its valid steps."""
        seed = (
            index if self.mode != "train" else safe_hash((self.epoch, index, self.seed))
        )
        rng = np.random.default_rng(seed)
        dataset_index = rng.choice(len(self.datasets), p=self.dataset_sampling_weights)
        dataset = self.datasets[dataset_index]
        single_step_index = rng.choice(len(dataset.all_steps))
        (trajectory_id, base_index) = dataset.all_steps[single_step_index]
        return (dataset, trajectory_id, base_index)

    def __getitem__(self, index: int) -> dict:
        """Get the data for a single trajectory and start index."""
        for attempt in range(self.max_retries):
            try:
                (dataset, trajectory_name, step) = self.sample_step(index)
                data = dataset.transforms(dataset.get_step_data(trajectory_name, step))
                video_keys = dataset.modality_keys["video"]
                video_key_indices = dataset.video_key_indices
                (videos, images) = ([], [])
                for i in video_key_indices:
                    video = np.asarray(data[video_keys[i]])
                    videos.append(video)
                    images.append(Image.fromarray(video[0], mode="RGB"))
                language = data[dataset.modality_keys["language"][0]][0]
                action = []
                for action_key in dataset.modality_keys["action"]:
                    action.append(data[action_key])
                action = np.concatenate(action, axis=1).astype(np.float16)
                trajectory_index = dataset.get_trajectory_index(trajectory_name)
                trajectory_length = int(dataset.trajectory_lengths[trajectory_index])
                selected_video_offsets = np.asarray(dataset.delta_indices[video_keys[video_key_indices[0]]])
                if selected_video_offsets.shape != (videos[0].shape[0],):
                    raise ValueError("Video offsets must match the returned temporal dimension")
                action_offsets = np.asarray(dataset.delta_indices[dataset.modality_keys["action"][0]])
                if action_offsets.shape != (action.shape[0],):
                    raise ValueError("Action offsets must match the returned temporal dimension")
                video_is_pad = step + selected_video_offsets >= trajectory_length
                action_is_pad = step + action_offsets >= trajectory_length
                return_dict = dict(
                    action=action,
                    image=images,
                    lang=language,
                    video=videos,
                    video_is_pad=video_is_pad,
                    action_is_pad=action_is_pad,
                    metadata={
                        "dataset_name": dataset.dataset_name,
                        "trajectory_id": int(trajectory_name),
                        "step_index": int(step),
                    },
                )
                if self.with_state:
                    state = []
                    for state_key in dataset.modality_keys["state"]:
                        state.append(data[state_key])
                    state = np.concatenate(state, axis=1).astype(np.float16)
                    return_dict["state"] = state[0:1]
                return return_dict
            except Exception as e:
                if attempt < self.max_retries - 1:
                    logger.info(
                        "Attempt %d/%d failed for index %d: %s",
                        attempt + 1,
                        self.max_retries,
                        index,
                        e,
                    )
                    logger.info("Retrying with new sample...")
                    index = random.randint(0, len(self) - 1)
                else:
                    logger.info("All %d attempts failed for index %d", self.max_retries, index)
                    raise

    def __len__(self) -> int:
        """Epoch size from the primary datasets and their sampling probabilities."""
        return self._length

    def _get_dataset_counts(self, tag: str) -> dict:
        """Get dataset count information for specified tag."""
        num_transitions = 0
        num_trajectories = 0
        for dataset in self.datasets:
            if dataset.tag == tag:
                num_transitions += len(dataset)
                num_trajectories += len(dataset.trajectory_ids)
        return {"num_transitions": num_transitions, "num_trajectories": num_trajectories}

    def update_metadata(self, metadata_config: dict) -> None:
        """Merge normalization statistics per embodiment using the sampling weights."""
        self.merged_metadata: dict[str, DatasetMetadata] = {}
        metadatas_by_tag: dict[str, list[DatasetMetadata]] = defaultdict(list)
        weights_by_tag: dict[str, list[float]] = defaultdict(list)
        for dataset, weight in zip(self.datasets, self.dataset_sampling_weights):
            weights_by_tag[dataset.tag].append(float(weight))
            metadatas_by_tag[dataset.tag].append(dataset.metadata)
        for tag, metadatas in metadatas_by_tag.items():
            self.merged_metadata[tag] = merge_metadata(
                metadatas=metadatas,
                dataset_sampling_weights=weights_by_tag[tag],
                percentile_mixing_method=metadata_config["percentile_mixing_method"],
            )
        for dataset in self.datasets:
            dataset.set_transforms_metadata(self.merged_metadata[dataset.tag])

    def save_dataset_statistics(self, save_path: Path | str, format: str = "json") -> None:
        """Export each embodiment's ordered normalization fields and dataset counts."""
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        keys_by_tag = {}
        for dataset in self.datasets:
            keys = get_used_modality_keys(dataset.modality_keys)
            if dataset.tag in keys_by_tag and keys_by_tag[dataset.tag] != keys:
                raise ValueError(f"Datasets with tag {dataset.tag!r} use different action/state key orders")
            keys_by_tag[dataset.tag] = keys
        statistics = {}
        for tag, metadata in self.merged_metadata.items():
            statistics[tag] = used_statistics(metadata, *keys_by_tag[tag])
            statistics[tag].update(self._get_dataset_counts(tag))
        save_path = write_statistics(statistics, save_path, format)
        logger.info(f"Merged dataset statistics saved to: {save_path}")
