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


from abc import ABC, abstractmethod
from typing import Any

from ..schema import DatasetMetadata


class ModalityTransform(ABC):
    """Transform named fields, optionally using dataset metadata."""

    def __init__(self, *, apply_to: list[str]):
        self.apply_to = list(apply_to)
        self._dataset_metadata: DatasetMetadata | None = None

    @property
    def dataset_metadata(self) -> DatasetMetadata:
        assert self._dataset_metadata is not None, (
            "Dataset metadata is not set. Please call set_metadata() before calling apply()."
        )
        return self._dataset_metadata

    def set_metadata(self, dataset_metadata: DatasetMetadata):
        self._dataset_metadata = dataset_metadata

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        return self.apply(data)

    @abstractmethod
    def apply(self, data: dict[str, Any]) -> dict[str, Any]:
        """Transform the configured fields in place."""


class ComposedModalityTransform(ModalityTransform):
    """Apply transforms in order, preserving field order and missing keys."""

    def __init__(self, *, transforms: list[ModalityTransform]):
        super().__init__(apply_to=[])
        self.transforms = list(transforms)

    def set_metadata(self, dataset_metadata: DatasetMetadata):
        for transform in self.transforms:
            transform.set_metadata(dataset_metadata)

    def apply(self, data: dict[str, Any]) -> dict[str, Any]:
        for i, transform in enumerate(self.transforms):
            try:
                data = transform(data)
            except Exception as e:
                raise ValueError(f"Error applying transform {i} to data: {e}") from e
        return data
