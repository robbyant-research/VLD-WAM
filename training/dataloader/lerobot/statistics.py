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

"""Exact normalization statistics, metadata merging and sidecar export."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch.distributed as dist
from accelerate.logging import get_logger
from pydantic import ValidationError
from tqdm import tqdm

from training.dataloader.lerobot.schema import DatasetMetadata, DatasetStatisticalValues

logger = get_logger(__name__)


def _load_on_primary(load, description):
    """Share rank 0's statistics or error, without relying on a shared cache file."""
    statistics = error = None
    if not dist.is_initialized() or dist.get_rank() == 0:
        try:
            statistics = load()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    if dist.is_initialized():
        result = [statistics, error]
        dist.broadcast_object_list(result, src=0)
        statistics, error = result
    if error is not None:
        raise RuntimeError(f"Could not compute {description}: {error}")
    return statistics


def _cache_statistics(path, payload):
    """Atomically save an optional cache; read-only datasets remain usable."""
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as file:
            temporary_path = Path(file.name)
            json.dump(payload, file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, path)
    except OSError as exc:
        logger.warning("Could not cache statistics at %s: %s", path, exc)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def load_dataset_statistics(dataset_path, required_keys):
    """Load full-dataset statistics once and broadcast them consistently to all ranks."""

    def load():
        for filename in ("stats_gr00t.json", "stats.json"):
            path = dataset_path / "meta" / filename
            try:
                with path.open() as file:
                    return validate_statistics(json.load(file), required_keys)
            except (FileNotFoundError, ValueError) as exc:
                logger.info("Could not load statistics from %s: %s", path, exc)
        statistics = calculate_dataset_statistics(list(dataset_path.glob("data/*/*.parquet")))
        statistics = validate_statistics(statistics, required_keys)
        _cache_statistics(dataset_path / "meta" / "stats_gr00t.json", statistics)
        return statistics

    return _load_on_primary(load, "dataset statistics")


def validate_statistics(raw_statistics: dict, required_keys: set[str]) -> dict:
    """Return only valid per-column statistics and require configured columns."""
    if not isinstance(raw_statistics, dict):
        raise ValueError("Statistics must be a dictionary of column statistics")
    statistics = {}
    for key, value in raw_statistics.items():
        if not isinstance(value, dict):
            continue
        try:
            parsed = DatasetStatisticalValues.model_validate(value)
        except ValidationError:
            continue
        arrays = [
            getattr(parsed, name) for name in DatasetStatisticalValues.model_fields
        ]
        if (
            any(
                array.ndim != 1
                or array.dtype.kind not in "biuf"
                or not np.isfinite(array).all()
                for array in arrays
            )
            or len({array.shape for array in arrays}) != 1
        ):
            continue
        statistics[key] = value
    missing = required_keys - statistics.keys()
    if missing:
        raise ValueError(f"statistics are missing columns: {sorted(missing)}")
    return statistics


def calculate_dataset_statistics(parquet_paths: list[Path]) -> dict:
    """Calculate the dataset statistics of all columns for a list of parquet files."""
    all_low_dim_data_list = []
    for parquet_path in tqdm(sorted(list(parquet_paths)), desc="Collecting all parquet files..."):
        all_low_dim_data_list.append(pd.read_parquet(parquet_path))
    if not all_low_dim_data_list:
        raise ValueError("Cannot calculate statistics from zero parquet files")
    all_low_dim_data = pd.concat(all_low_dim_data_list, axis=0)
    dataset_statistics = {}
    for le_modality in all_low_dim_data.columns:
        if le_modality.startswith("annotation."):
            continue
        logger.info(f"Computing statistics for {le_modality}...")
        np_data = np.vstack(
            [np.asarray(x, dtype=np.float32) for x in all_low_dim_data[le_modality]]
        )
        dataset_statistics[le_modality] = {
            "mean": np.mean(np_data, axis=0).tolist(),
            "std": np.std(np_data, axis=0).tolist(),
            "min": np.min(np_data, axis=0).tolist(),
            "max": np.max(np_data, axis=0).tolist(),
            "q01": np.quantile(np_data, 0.01, axis=0).tolist(),
            "q99": np.quantile(np_data, 0.99, axis=0).tolist(),
        }
    return dataset_statistics


def calculate_selected_episode_statistics(
    episode_files: list[tuple[Path, int]],
    features: list[str],
    *,
    read_parquet=pd.read_parquet,
) -> dict:
    """Compute exact low-dimensional stats from only the selected episodes.

    This uses the same frame-level mean/std/min/max/q01/q99 definitions as the
    full-dataset statistics, without treating padded action chunks as data.
    Missing or truncated selected episodes are errors, not skipped samples.
    """
    columns: dict[str, list[np.ndarray]] = {feature: [] for feature in features}
    if not episode_files:
        raise ValueError("Cannot calculate statistics from zero episodes")
    for path, expected_length in tqdm(episode_files, desc="Selected episode statistics"):
        frame = read_parquet(path, columns=features)
        if len(frame) != expected_length:
            raise ValueError(f"Episode length mismatch in {path}: metadata={expected_length}, parquet={len(frame)}")
        for feature in features:
            values = np.stack(
                [np.asarray(row, dtype=np.float32) for row in frame[feature]]
            )
            if values.ndim != 2:
                raise ValueError(f"Expected 2D values for {feature} in {path}, got {values.shape}")
            columns[feature].append(values)
    statistics = {}
    for feature, arrays in columns.items():
        values = np.concatenate(arrays, axis=0)
        statistics[feature] = {
            "mean": np.mean(values, axis=0).tolist(),
            "std": np.std(values, axis=0).tolist(),
            "min": np.min(values, axis=0).tolist(),
            "max": np.max(values, axis=0).tolist(),
            "q01": np.quantile(values, 0.01, axis=0).tolist(),
            "q99": np.quantile(values, 0.99, axis=0).tolist(),
        }
    return statistics


def combine_modality_stats(modality_stats: dict) -> dict:
    """Combine statistics from all sub-keys under a modality."""
    combined_stats = {"mean": [], "std": [], "max": [], "min": [], "q01": [], "q99": []}
    for subkey in modality_stats.keys():
        subkey_stats = modality_stats[subkey]
        for stat_name in ["mean", "std", "max", "min", "q01", "q99"]:
            stat_value = getattr(subkey_stats, stat_name)
            if isinstance(stat_value, (list, tuple)):
                combined_stats[stat_name].extend(stat_value)
            elif hasattr(stat_value, "tolist"):
                combined_stats[stat_name].extend(stat_value.tolist())
            else:
                combined_stats[stat_name].append(float(stat_value))
    return combined_stats


def generate_action_mask_for_used_keys(action_modalities: dict, used_action_keys_ordered) -> list[bool]:
    """Generate mask based on action modalities, but only for used keys.
    Gripper-related are False, others are True."""
    mask = []
    for subkey in used_action_keys_ordered:
        if subkey in action_modalities:
            subkey_config = action_modalities[subkey]
            if hasattr(subkey_config, "shape") and len(subkey_config.shape) > 0:
                dim_count = subkey_config.shape[0]
            else:
                dim_count = 1
            is_gripper = "gripper" in subkey.lower()
            for _ in range(dim_count):
                mask.append(not is_gripper)
    return mask


def get_used_modality_keys(modality_keys: dict) -> tuple[list[str], list[str]]:
    """Return keys in the same order used to concatenate training tensors."""

    def ordered_keys(modality: str) -> list[str]:
        prefix = f"{modality}."
        keys = [
            key[len(prefix) :]
            for key in modality_keys.get(modality, [])
            if key.startswith(prefix)
        ]
        if len(keys) != len(set(keys)):
            raise ValueError(f"Duplicate {modality} keys in modality configuration: {keys}")
        return keys

    return (ordered_keys("action"), ordered_keys("state"))


def load_selected_statistics(dataset, required_keys: set[str], le_info: dict) -> dict:
    """Load or compute statistics for the exact selected episode set."""
    features = sorted(required_keys)

    def load():
        pattern = le_info["data_path"]
        chunk_size = int(le_info["chunks_size"])
        episode_files = []
        fingerprint_entries = []
        for episode in dataset._episode_metadata:
            episode_index = int(episode["episode_index"])
            expected_length = int(episode["length"])
            path = dataset.dataset_path / pattern.format(
                episode_chunk=episode_index // chunk_size,
                episode_index=episode_index,
            )
            file_stat = path.stat()
            episode_files.append((path, expected_length))
            entry = (
                episode_index,
                expected_length,
                file_stat.st_size,
                file_stat.st_mtime_ns,
            )
            if dataset.wrist_eef:
                replay_path = dataset.wrist_eef.path(episode_index)
                replay_stat = replay_path.stat()
                entry += str(replay_path), replay_stat.st_size, replay_stat.st_mtime_ns
            fingerprint_entries.append(entry)
        fingerprint = hashlib.sha256(
            json.dumps(
                {
                    "version": "wrist_eef_world_next_v3" if dataset.wrist_eef else 1,
                    "features": features,
                    "files": fingerprint_entries,
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()[:16]
        cache_path = dataset.dataset_path / "meta" / f"stats_selected_{fingerprint}.json"

        def load_cache() -> dict:
            with open(cache_path, "r") as f:
                payload = json.load(f)
            if (
                not isinstance(payload, dict)
                or payload.get("fingerprint") != fingerprint
            ):
                raise ValueError(f"Selected statistics fingerprint mismatch in {cache_path}")
            return validate_statistics(payload["statistics"], required_keys)

        try:
            statistics = load_cache()
        except (FileNotFoundError, KeyError, ValueError):
            statistics = calculate_selected_episode_statistics(
                episode_files,
                features,
                read_parquet=dataset.wrist_eef.read
                if dataset.wrist_eef
                else pd.read_parquet,
            )
            statistics = validate_statistics(statistics, required_keys)
            _cache_statistics(cache_path, {"fingerprint": fingerprint, "statistics": statistics})
        return statistics

    return _load_on_primary(load, "selected episode statistics")


def compute_overall_statistics(
    per_task_stats: list[dict[str, dict[str, list[float] | np.ndarray]]],
    dataset_sampling_weights: list[float] | np.ndarray,
    percentile_mixing_method: str = "weighted_average",
) -> dict[str, dict[str, list[float]]]:
    """Computes overall statistics from per-task statistics using dataset sample weights."""
    dataset_sampling_weights = np.asarray(dataset_sampling_weights, dtype=np.float64)
    if not per_task_stats or dataset_sampling_weights.shape != (len(per_task_stats),):
        raise ValueError("Statistics and weights must contain the same non-zero number of datasets")
    if not np.all(np.isfinite(dataset_sampling_weights)) or np.any(dataset_sampling_weights <= 0):
        raise ValueError("Statistics weights must be finite and positive")
    normalized_weights = dataset_sampling_weights / dataset_sampling_weights.sum()
    overall_stats: dict[str, dict[str, list[float]]] = {}
    modality_keys = per_task_stats[0].keys()
    for modality in modality_keys:
        num_dims = len(per_task_stats[0][modality]["mean"])
        weighted_means = np.zeros(num_dims)
        weighted_squares = np.zeros(num_dims)
        min_list = []
        max_list = []
        q01_list = []
        q99_list = []
        for task_idx, task_stats in enumerate(per_task_stats):
            w_i = normalized_weights[task_idx]
            stats = task_stats[modality]
            means = np.array(stats["mean"])
            stds = np.array(stats["std"])
            weighted_means += w_i * means
            weighted_squares += w_i * (stds**2 + means**2)
            min_list.append(stats["min"])
            max_list.append(stats["max"])
            q01_list.append(stats["q01"])
            q99_list.append(stats["q99"])
        overall_mean = weighted_means.tolist()
        overall_variance = weighted_squares - weighted_means**2
        overall_std = np.sqrt(np.maximum(overall_variance, 0)).tolist()
        overall_min = np.min(np.array(min_list), axis=0).tolist()
        overall_max = np.max(np.array(max_list), axis=0).tolist()
        q01_array = np.array(q01_list)
        q99_array = np.array(q99_list)
        if percentile_mixing_method == "weighted_average":
            weighted_q01 = np.average(q01_array, axis=0, weights=normalized_weights).tolist()
            weighted_q99 = np.average(q99_array, axis=0, weights=normalized_weights).tolist()
        elif percentile_mixing_method == "min_max":
            weighted_q01 = np.min(q01_array, axis=0).tolist()
            weighted_q99 = np.max(q99_array, axis=0).tolist()
        else:
            raise ValueError(f"Invalid percentile mixing method: {percentile_mixing_method}")
        overall_stats[modality] = {
            "min": overall_min,
            "max": overall_max,
            "mean": overall_mean,
            "std": overall_std,
            "q01": weighted_q01,
            "q99": weighted_q99,
        }
    return overall_stats


def merge_metadata(
    metadatas: list[DatasetMetadata],
    dataset_sampling_weights: list[float],
    percentile_mixing_method: str,
) -> DatasetMetadata:
    """Merge multiple metadata into one."""
    metadata_dicts = [metadata.model_dump(mode="json") for metadata in metadatas]
    merged_metadata = {}
    assert all(
        (
            metadata.embodiment_tag == metadatas[0].embodiment_tag
            for metadata in metadatas
        )
    ), "All metadata must have the same embodiment tag"
    merged_metadata["embodiment_tag"] = metadatas[0].embodiment_tag
    dataset_statistics = {}
    dataset_statistics["state"] = compute_overall_statistics(
        per_task_stats=[m["statistics"]["state"] for m in metadata_dicts],
        dataset_sampling_weights=dataset_sampling_weights,
        percentile_mixing_method=percentile_mixing_method,
    )
    dataset_statistics["action"] = compute_overall_statistics(
        per_task_stats=[m["statistics"]["action"] for m in metadata_dicts],
        dataset_sampling_weights=dataset_sampling_weights,
        percentile_mixing_method=percentile_mixing_method,
    )
    merged_metadata["statistics"] = dataset_statistics
    modality_configs = defaultdict(set)
    for metadata in metadata_dicts:
        for modality, configs in metadata["modalities"].items():
            modality_configs[modality].add(json.dumps(configs))
    merged_metadata["modalities"] = {}
    for modality, configs in modality_configs.items():
        assert len(configs) == 1, (f"Multiple modality configs for modality {modality}: {list(configs)}")
        merged_metadata["modalities"][modality] = json.loads(configs.pop())
    return DatasetMetadata.model_validate(merged_metadata)


def used_statistics(metadata, action_keys, state_keys):
    """Flatten only configured action/state fields in tensor concatenation order."""
    result = {}
    for modality, keys in (("action", action_keys), ("state", state_keys)):
        fields = getattr(metadata.statistics, modality, None)
        if not fields:
            continue
        missing = set(keys) - fields.keys()
        if missing:
            raise KeyError(f"Missing {modality} statistics for {sorted(missing)}")
        selected = {key: fields[key] for key in keys}
        if not selected:
            continue
        result[modality] = combine_modality_stats(selected)
        if modality == "action":
            result[modality]["mask"] = generate_action_mask_for_used_keys(metadata.modalities.action, selected.keys())
    return result


def write_statistics(statistics, save_path, format="json"):
    """Write simulator-side normalization statistics on the primary process."""
    if not dist.is_initialized() or dist.get_rank() == 0:
        if format.lower() != "json":
            raise ValueError(f"Unsupported format: {format}. Currently only 'json' is supported.")
        if not str(save_path).endswith(".json"):
            save_path = save_path.with_suffix(".json")
        with open(save_path, "w", encoding="utf-8") as file:
            json.dump(statistics, file, indent=2, ensure_ascii=False)
    return save_path
