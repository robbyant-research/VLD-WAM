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


from typing import Any

import numpy as np
import torch

from ..schema import DatasetMetadata
from .base import ModalityTransform


class GR1WristEEFTransform(ModalityTransform):
    """47D Gaussian action; position-normalized wrist + original groupwise sin/cos.

    Mirrors NowWAM's std+1e-8 and [-5,5] clipping while retaining the
    existing joint order/encoding. Rot6d state values remain unnormalized.
    """

    def apply(self, data):
        from training.dataloader.lerobot.wrist_eef import standardize_wrist_field

        for key in self.apply_to:
            modality, name = key.split(".", 1)
            values = np.asarray(data[key], dtype=np.float32)
            if modality == "state" and not name.startswith("wrist_"):
                values = np.concatenate((np.sin(values), np.cos(values)), axis=-1)
            elif modality == "action" or name.endswith("_pos"):
                stats = getattr(self.dataset_metadata.statistics, modality)[name].model_dump()
                values = standardize_wrist_field(values, stats)
            data[key] = torch.from_numpy(values.copy())
        return data


class StateActionSinCosTransform(ModalityTransform):
    """Encode angular state values as ``[sin(q), cos(q)]`` per key.

    The transform preserves all leading dimensions and doubles only the final
    feature dimension. It is intentionally state-only and non-invertible: the
    raw joint state remains available to callers that need an absolute reference
    for action conversion.
    """

    def apply(self, data: dict[str, Any]) -> dict[str, Any]:
        for key in self.apply_to:
            if key not in data:
                continue
            value = data[key]
            if not isinstance(value, torch.Tensor) or not value.is_floating_point():
                raise TypeError(f"{key} must be a floating-point torch.Tensor, got {type(value)}")
            data[key] = torch.cat((torch.sin(value), torch.cos(value)), dim=-1)
        return data


class Normalizer:
    valid_modes = ["q99", "mean_std", "min_max", "binary"]

    def __init__(self, mode: str, statistics: dict):
        self.mode = mode
        self.statistics = statistics
        for key, value in self.statistics.items():
            self.statistics[key] = torch.tensor(value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert isinstance(x, torch.Tensor), (f"Unexpected input type: {type(x)}. Expected type: {torch.Tensor}")

        if self.mode == "q99":
            q01 = self.statistics["q01"].to(x.dtype)
            q99 = self.statistics["q99"].to(x.dtype)

            mask = q01 != q99
            normalized = torch.zeros_like(x)

            normalized[..., mask] = (x[..., mask] - q01[..., mask]) / (q99[..., mask] - q01[..., mask])
            normalized[..., mask] = 2 * normalized[..., mask] - 1
            normalized[..., ~mask] = x[..., ~mask] - q01[..., ~mask]

            normalized = torch.clamp(normalized, -1, 1)

        elif self.mode == "mean_std":
            mean = self.statistics["mean"].to(x.dtype)
            std = self.statistics["std"].to(x.dtype)

            mask = std != 0
            normalized = torch.zeros_like(x)

            normalized[..., mask] = (x[..., mask] - mean[..., mask]) / std[..., mask]

            normalized[..., ~mask] = x[..., ~mask].to(x.dtype)

        elif self.mode == "min_max":
            min = self.statistics["min"].to(x.dtype)
            max = self.statistics["max"].to(x.dtype)

            mask = min != max
            normalized = torch.zeros_like(x)

            normalized[..., mask] = (x[..., mask] - min[..., mask]) / (max[..., mask] - min[..., mask])
            normalized[..., mask] = 2 * normalized[..., mask] - 1

            normalized = torch.clamp(normalized, -1, 1)

        elif self.mode == "binary":
            normalized = (x > 0.5).to(x.dtype)
        else:
            raise ValueError(f"Invalid normalization mode: {self.mode}")

        return normalized


class StateActionToTensor(ModalityTransform):
    """Convert present NumPy fields to tensors without changing their dtype."""

    def apply(self, data: dict[str, Any]) -> dict[str, Any]:
        for key in self.apply_to:
            if key not in data:
                continue
            value = data[key]
            assert isinstance(value, np.ndarray), (f"Unexpected input type: {type(value)}. Expected type: {np.ndarray}")
            data[key] = torch.from_numpy(value)
        return data


class StateActionTransform(ModalityTransform):
    """Normalize selected fields with the mixture's per-field statistics."""

    def __init__(self, *, apply_to: list[str], normalization_modes: dict[str, str]):
        super().__init__(apply_to=apply_to)
        self.normalization_modes = dict(normalization_modes)
        self._normalizers: dict[str, Normalizer] = {}
        self._input_dtypes: dict[str, torch.dtype] = {}

    def set_metadata(self, dataset_metadata: DatasetMetadata):
        for key in self.apply_to:
            modality, name = key.split(".", 1)
            if name not in getattr(dataset_metadata.modalities, modality):
                raise ValueError(f"Metadata not found for {key}")
        for key, mode in self.normalization_modes.items():
            modality, name = key.split(".", 1)
            field = getattr(dataset_metadata.modalities, modality)[name]
            if len(field.shape) != 1:
                raise ValueError(f"Expected a vector field for {key}, got {field.shape}")
            if not field.continuous and mode != "binary":
                raise ValueError(f"{key} is not continuous, so it should be normalized using `binary` mode")
            stats = getattr(dataset_metadata.statistics, modality)[name].model_dump()
            self._normalizers[key] = Normalizer(mode=mode, statistics=stats)

    def apply(self, data: dict[str, Any]) -> dict[str, Any]:
        for key in self.apply_to:
            if key not in data:
                continue
            if key not in self._input_dtypes:
                input_dtype = data[key].dtype
                assert isinstance(input_dtype, torch.dtype), (
                    f"Unexpected input dtype: {input_dtype}. Expected type: {torch.dtype}"
                )
                self._input_dtypes[key] = input_dtype
            else:
                assert data[key].dtype == self._input_dtypes[key], (
                    f"All states corresponding to the same key must be of the same dtype, input dtype: {data[key].dtype}, expected dtype: {self._input_dtypes[key]}"
                )
            if key in self._normalizers:
                data[key] = self._normalizers[key].forward(data[key])
        return data
