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

"""Episode selection, valid-start indexing and reproducible step caches."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import tempfile
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch.distributed as dist
from accelerate.logging import get_logger
from tqdm import tqdm

logger = get_logger(__name__)
LE_ROBOT_EPISODE_FILENAME = "meta/episodes.jsonl"
EPSILON = 0.0005


def delta_action_keep_mask(translation, rotation, gripper):
    """Return bool [T] for raw delta translation/rotation [T,3], gripper [T]."""
    translation = np.asarray(translation, dtype=np.float64)
    rotation = np.asarray(rotation, dtype=np.float64)
    gripper = np.asarray(gripper, dtype=np.float64)
    if translation.ndim != 2 or translation.shape[1] != 3:
        raise ValueError("Delta translation must have shape [T,3]")
    if rotation.shape != translation.shape or gripper.shape != translation.shape[:1]:
        raise ValueError("Delta rotation and gripper must have shapes [T,3] and [T]")
    if not all(
        (np.isfinite(values).all() for values in (translation, rotation, gripper))
    ):
        raise ValueError("Pause filtering requires finite action values")
    keep = np.any(np.abs(translation) > EPSILON, axis=1) | np.any(np.abs(rotation) > EPSILON, axis=1)
    keep[:-1] |= gripper[1:] != gripper[:-1]
    if len(keep):
        keep[-1] = True
    return keep


def absolute_joint_keep_mask(target, state):
    """Return bool [T] for paired raw absolute joint target/state [T,J]."""
    target = np.asarray(target, dtype=np.float64)
    state = np.asarray(state, dtype=np.float64)
    if target.ndim != 2 or target.shape[1] == 0 or state.shape != target.shape:
        raise ValueError("Absolute joint target/state must have matching [T,J] shapes")
    if not np.isfinite(target).all() or not np.isfinite(state).all():
        raise ValueError("Pause filtering requires finite joint target/state values")
    return np.any(np.abs(target - state) > EPSILON, axis=1)


def parse_episode_slice(value: int | str | None) -> slice | None:
    """Select all episodes, first 100, or all but last 10 per task."""
    if value is None:
        return None
    if isinstance(value, str):
        legacy_values = {
            ":": None,
            ":100": 100,
            "[:100]": 100,
            ":-10": -10,
            "[:-10]": -10,
        }
        if value in legacy_values:
            value = legacy_values[value]
            if value is None:
                return None
    if isinstance(value, bool) or not isinstance(value, int) or value not in {100, -10}:
        raise ValueError(
            f"episode_slice must be null, 100 (first 100 episodes), or -10 (all except the last 10), got {value!r}"
        )
    return slice(None, value)


def load_episode_metadata(dataset) -> list[dict]:
    """Load, validate, and optionally slice episode metadata."""
    episode_path = dataset.dataset_path / LE_ROBOT_EPISODE_FILENAME
    with open(episode_path, "r") as f:
        episodes = [json.loads(line) for line in f if line.strip()]
    if dataset.episode_slice is not None:
        episodes = episodes[dataset.episode_slice]
    if not episodes:
        raise ValueError(
            f"episode_slice {dataset.episode_slice_expression!r} selected no episodes from {dataset.dataset_name}"
        )
    episode_indices = [int(episode["episode_index"]) for episode in episodes]
    if len(set(episode_indices)) != len(episode_indices):
        raise ValueError(f"Duplicate episode_index values in {episode_path}")
    for episode in episodes:
        if int(episode.get("length", 0)) <= 0:
            raise ValueError(f"Episode {episode.get('episode_index')} has invalid length {episode.get('length')}")
        if dataset.episode_language_key is not None:
            language = episode.get(dataset.episode_language_key)
            if not isinstance(language, str) or not language.strip():
                raise ValueError(
                    f"Episode {episode['episode_index']} is missing non-empty language field {dataset.episode_language_key!r}"
                )
    return episodes


def load_step_index(dataset) -> list[tuple[int, int]]:
    """Load a validated step cache, or build and atomically cache the valid starts."""
    config_key = step_cache_key(dataset)
    steps_filename = f"steps_{config_key}.pkl"
    steps_path = dataset.dataset_path / "meta" / steps_filename
    candidate_paths = [steps_path]
    full_episode_selection = dataset.episode_slice is None or (
        dataset.episode_slice.start is None and dataset.episode_slice.stop is None
    )
    if (
        full_episode_selection
        and dataset.episode_language_key is None
        and (not dataset.delete_pause_frame)
    ):
        candidate_paths.extend(
            (
                dataset.dataset_path / "meta" / filename
                for filename in ("steps_332420bad1ab.pkl", "steps_2d5a34b904d2.pkl")
            )
        )
    for candidate_path in candidate_paths:
        try:
            with open(candidate_path, "rb") as f:
                cached_data = pickle.load(f)
            if not isinstance(cached_data, dict):
                raise TypeError("Step cache payload must be a dictionary")
            cached_steps = cached_data["steps"]
            is_dynamic_cache = candidate_path == steps_path
            if is_dynamic_cache and cached_data.get("config_key") != config_key:
                logger.info("Ignoring step cache %s because its config key does not match", candidate_path)
                continue
            if cached_steps_are_valid(
                dataset,
                cached_steps,
                cache_payload=cached_data if is_dynamic_cache else None,
            ):
                return cached_steps
            logger.info("Ignoring incomplete or incompatible step cache %s", candidate_path)
        except (
            FileNotFoundError,
            EOFError,
            pickle.PickleError,
            KeyError,
            TypeError,
        ) as exc:
            logger.info("Failed to load step cache %s: %s", candidate_path, exc)
    logger.info("Computing steps from scratch...")
    all_steps = collect_steps(dataset)
    try:
        cache_data = {
            "config_key": config_key,
            "steps": all_steps,
            "num_trajectories": len(dataset.trajectory_ids),
            "total_steps": len(all_steps),
            "computed_timestamp": pd.Timestamp.now().isoformat(),
            "delete_pause_frame": dataset.delete_pause_frame,
        }
        if dataset.delete_pause_frame:
            cache_data["steps_digest"] = steps_digest(all_steps)
        if not dist.is_initialized() or dist.get_rank() == 0:
            steps_path.parent.mkdir(parents=True, exist_ok=True)
            temporary_path = None
            try:
                with tempfile.NamedTemporaryFile(
                    "wb",
                    dir=steps_path.parent,
                    prefix=f".{steps_path.name}.",
                    suffix=".tmp",
                    delete=False,
                ) as f:
                    temporary_path = Path(f.name)
                    pickle.dump(cache_data, f, protocol=pickle.HIGHEST_PROTOCOL)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(temporary_path, steps_path)
            finally:
                if temporary_path is not None:
                    temporary_path.unlink(missing_ok=True)
        logger.info(f"Cached steps saved to {steps_path}")
    except Exception as e:
        logger.info(f"Failed to cache steps: {e}")
    return all_steps


def step_cache_key(dataset) -> str:
    """Generate a configuration key for steps caching."""
    config_dict = {
        "delete_pause_frame": dataset.delete_pause_frame,
        "dataset_name": dataset.dataset_name,
        "episode_slice": dataset.episode_slice_expression,
        "episode_language_key": dataset.episode_language_key,
        "episodes": [
            (int(episode["episode_index"]), int(episode["length"]))
            for episode in dataset._episode_metadata
        ],
    }
    if dataset.delete_pause_frame:
        config_dict["pause_filter"] = {
            "version": 2,
            "action_mode": dataset.pause_filter_action_mode,
            "action_keys": dataset.pause_filter_action_keys,
            "epsilon": EPSILON,
            "gripper_transition": "next"
            if dataset.pause_filter_action_mode == "delta_eef"
            else None,
            "unknown_terminal": "keep"
            if dataset.pause_filter_action_mode == "delta_eef"
            else "target_minus_state",
        }
    payload = json.dumps(config_dict, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def steps_digest(steps: Sequence[tuple[int, int]]) -> str:
    """Return a streaming digest without materializing a second step list."""
    digest = hashlib.sha256()
    for trajectory_id, base_index in steps:
        digest.update(f"{int(trajectory_id)}:{int(base_index)};".encode())
    return digest.hexdigest()


def cached_steps_are_valid(dataset, cached_steps: object, *, cache_payload: dict | None = None) -> bool:
    """Validate coverage/digest in one pass without copying millions of starts."""
    if not isinstance(cached_steps, (list, tuple)):
        return False
    episode_lengths = {
        int(trajectory_id): int(trajectory_length)
        for (trajectory_id, trajectory_length) in zip(dataset.trajectory_ids, dataset.trajectory_lengths)
    }
    if not dataset.delete_pause_frame:
        if len(cached_steps) != sum(episode_lengths.values()):
            return False
    elif cache_payload is not None:
        if cache_payload.get("num_trajectories") != len(
            dataset.trajectory_ids
        ) or cache_payload.get("total_steps") != len(cached_steps):
            return False
    digest = (
        hashlib.sha256()
        if dataset.delete_pause_frame and cache_payload is not None
        else None
    )
    trajectory_order = {
        int(trajectory_id): position
        for (position, trajectory_id) in enumerate(dataset.trajectory_ids)
    }
    previous_position = None
    try:
        for step in cached_steps:
            if not isinstance(step, (list, tuple)) or len(step) != 2:
                return False
            if any(
                not isinstance(value, (int, np.integer)) or isinstance(value, bool)
                for value in step
            ):
                return False
            (trajectory_id, base_index) = (int(step[0]), int(step[1]))
            if trajectory_id not in episode_lengths:
                return False
            if not 0 <= base_index < episode_lengths[trajectory_id]:
                return False
            position = (trajectory_order[trajectory_id], base_index)
            if previous_position is not None and position <= previous_position:
                return False
            previous_position = position
            if digest is not None:
                digest.update(f"{trajectory_id}:{base_index};".encode())
    except (TypeError, ValueError, OverflowError):
        return False
    return digest is None or digest.hexdigest() == cache_payload.get("steps_digest")


def collect_steps(dataset) -> list[tuple[int, int]]:
    """Enumerate starts in episode order, applying language checks and pause filtering."""
    if dataset.episode_language_key is not None and (not dataset.delete_pause_frame):
        return [
            (int(trajectory_id), base_index)
            for (trajectory_id, trajectory_length) in zip(dataset.trajectory_ids, dataset.trajectory_lengths)
            for base_index in range(int(trajectory_length))
        ]
    all_steps: list[tuple[int, int]] = []
    has_language_modality = "language" in dataset.modality_keys and len(dataset.modality_keys["language"]) > 0
    for trajectory_id, trajectory_length in tqdm(
        zip(dataset.trajectory_ids, dataset.trajectory_lengths),
        total=len(dataset.trajectory_ids),
        desc="Getting All Step",
    ):
        try:
            data = dataset.get_trajectory_data(trajectory_id)
            if has_language_modality:
                dataset.get_language(trajectory_id, dataset.modality_keys["language"][0], 0)
        except Exception as exc:
            raise RuntimeError(f"Could not index episode {trajectory_id} in {dataset.dataset_path}") from exc
        if dataset.delete_pause_frame:
            keep = action_keep_mask(dataset, data)
            if len(keep) != trajectory_length:
                raise ValueError("Pause-filter action length does not match episode metadata")
            all_steps.extend(
                ((trajectory_id, int(step)) for step in np.flatnonzero(keep))
            )
        else:
            for base_index in range(trajectory_length):
                all_steps.append((trajectory_id, base_index))
    logger.info(f"Total steps: {len(all_steps)} from {len(dataset.trajectory_ids)} trajectories")
    return all_steps


def action_keep_mask(dataset, data: pd.DataFrame) -> np.ndarray:
    """Filter raw actions using explicit field mappings, stacking each column once."""
    columns = {}

    def values(modality, key):
        field = getattr(dataset.lerobot_modality_meta, modality)[key]
        source = field.original_key or key
        if source not in columns:
            columns[source] = np.stack(data[source])
        array = columns[source]
        if array.ndim != 2 or not 0 <= field.start < field.end <= array.shape[1]:
            raise ValueError(f"Invalid field {modality}.{key} in pause filtering")
        return array[:, field.start : field.end]

    if dataset.pause_filter_action_mode == "absolute_joint":
        (targets, states) = ([], [])
        keys = dataset.pause_filter_action_keys or dataset.modality_keys["action"]
        for action_key in keys:
            if action_key not in dataset.modality_keys["action"]:
                raise ValueError(f"Pause-filter action field is not configured: {action_key}")
            key = action_key.removeprefix("action.")
            action_field = dataset.lerobot_modality_meta.action[key]
            state_field = dataset.lerobot_modality_meta.state.get(key)
            if (
                f"state.{key}" not in dataset.modality_keys["state"]
                or state_field is None
                or (not action_field.absolute)
                or (not state_field.absolute)
                or (action_field.end - action_field.start != state_field.end - state_field.start)
            ):
                raise ValueError("Absolute-joint pause filtering requires aligned absolute action/state fields")
            for modality, components in (("action", targets), ("state", states)):
                components.append(values(modality, key))
        return absolute_joint_keep_mask(np.concatenate(targets, axis=1), np.concatenate(states, axis=1))
    if dataset.pause_filter_action_mode != "delta_eef":
        raise ValueError("Unknown pause-filter action contract")
    keys = dataset.modality_keys["action"]
    if "action.delta_eef_position" in keys:
        position_keys = ["delta_eef_position"]
    elif all(f"action.{key}" in keys for key in ("x", "y", "z")):
        position_keys = ["x", "y", "z"]
    else:
        raise ValueError("Pause filtering requires a supported delta-EEF position layout")
    if "action.delta_eef_rotation" in keys:
        rotation_keys = ["delta_eef_rotation"]
    elif all((f"action.{key}" in keys for key in ("roll", "pitch", "yaw"))):
        rotation_keys = ["roll", "pitch", "yaw"]
    else:
        raise ValueError("Pause filtering requires a supported delta-EEF rotation layout")
    gripper_key = next(
        (key for key in ("gripper_close", "gripper") if f"action.{key}" in keys), None
    )
    if gripper_key is None:
        raise ValueError("Pause filtering requires a configured gripper field")
    return delta_action_keep_mask(
        np.concatenate([values("action", key) for key in position_keys], axis=1),
        np.concatenate([values("action", key) for key in rotation_keys], axis=1),
        values("action", gripper_key).reshape(-1),
    )
