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


"""RGB decoding for the robot loader's timestamp sampling contract."""

import av
import numpy as np


def _next_frame(iterator):
    try:
        return next(iterator, None)
    except av.error.EOFError:
        return None


def get_frames_by_timestamps(video_path, timestamps):
    """Decode RGB [T,H,W,3]; return requests in their original order.

    Nearest-PTS matching uses the earlier frame on ties, as the previous
    per-timestamp search did. Duplicate/clipped requests share decoded pixels.
    Only selected frames are converted to RGB; decoding retains their neighbors.
    """
    requested = np.asarray(timestamps, dtype=np.float64)
    if requested.ndim != 1 or not len(requested) or not np.isfinite(requested).all():
        raise ValueError("Video timestamps must be a nonempty finite vector")
    unique, inverse = np.unique(requested, return_inverse=True)
    with av.open(video_path, metadata_errors="ignore") as container:
        stream = container.streams.video[0]
        offset = int(round(max(float(unique[0]), 0.0) / stream.time_base))
        container.seek(offset, backward=True, any_frame=False, stream=stream)
        iterator = container.decode(video=0)
        try:
            following = _next_frame(iterator)
            previous = converted_frame = rgb = None
            selected = []
            for target in unique:
                while (
                    following is not None
                    and float(following.pts * following.time_base) < target
                ):
                    previous, following = following, _next_frame(iterator)
                best = previous
                if following is not None and (
                    best is None
                    or abs(float(following.pts * following.time_base) - target)
                    < abs(float(best.pts * best.time_base) - target)
                ):
                    best = following
                if best is None:
                    raise ValueError(f"No video frame at timestamp {target} in {video_path}")
                if best is not converted_frame:
                    rgb = best.to_rgb().to_ndarray()
                    converted_frame = best
                selected.append(rgb)
            return np.stack(selected)[inverse]
        finally:
            iterator.close()
            # In PyAV 12, container.close() leaves codec cleanup to cyclic GC.
            stream.codec_context.close(strict=False)
