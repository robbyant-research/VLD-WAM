"""Deterministic RGB geometry shared by training and policy inference."""

from collections.abc import Sequence

import numpy as np
from PIL import Image
from torchvision import transforms as T
from torchvision.transforms import functional as F


def spatial_pair(value, name):
    """An integer is the historical square form; a pair is explicit H,W."""
    if type(value) is int:
        pair = (value, value)
    else:
        pair = (
            tuple(value)
            if isinstance(value, Sequence) and not isinstance(value, (str, bytes))
            else ()
        )
    if len(pair) != 2 or any(type(x) is not int or x <= 0 for x in pair):
        raise ValueError(f"{name} must be a positive integer or [height, width] integers")
    return pair


def teacher_image_transform(input_size, *transforms):
    """Keep square resize/crop behavior; preserve the full frame for rectangles."""
    height, width = spatial_pair(input_size, "teacher input_size")
    return T.Compose(
        [
            T.ToPILImage(),
            T.Resize(height if height == width else (height, width)),
            T.CenterCrop((height, width)),
            *transforms,
        ]
    )


def image_views(batch_images, view_counts):
    """Flatten images in sample/view order after checking the batch layout."""
    if len(batch_images) != len(view_counts):
        raise ValueError("Image batch size must match view_counts")
    frames = []
    for index, (images, count) in enumerate(zip(batch_images, view_counts)):
        if count < 1 or len(images) != count:
            raise ValueError(f"Image sample {index} must contain {count} views")
        frames.extend(np.asarray(image) for image in images)
    if not frames:
        raise ValueError("Image batch must be non-empty")
    return frames


def video_clips(batch_videos, view_counts, num_frames, *, allow_endpoints=True):
    """Flatten RGB clips, accepting endpoint pairs for image-based teachers."""
    if len(batch_videos) != len(view_counts):
        raise ValueError("Video batch size must match view_counts")
    lengths = (2, num_frames) if allow_endpoints else (num_frames,)
    clips = []
    for index, (videos, count) in enumerate(zip(batch_videos, view_counts)):
        if count < 1 or len(videos) != count:
            raise ValueError(f"Video sample {index} must contain {count} views")
        for video in videos:
            clip = np.asarray(video)
            if (
                clip.ndim != 4
                or clip.shape[0] not in lengths
                or clip.shape[-1] != 3
                or min(clip.shape[1:3]) <= 0
            ):
                raise ValueError(
                    f"Video sample {index} must contain RGB clips [T,H,W,3] "
                    f"with T in {lengths}, got {clip.shape}"
                )
            clips.append(clip)
    if not clips:
        raise ValueError("Video batch must be non-empty")
    return clips


class ObservationCrop:
    """Shared deterministic crop for uint8 RGB images and [T,H,W,3] clips.

    source_size is [H,W]; crop_box is [left,top,right,bottom] in source pixels.
    """

    def __init__(self, *, source_size, crop_box):
        if (
            len(source_size) != 2
            or len(crop_box) != 4
            or any(type(x) is not int for x in (*source_size, *crop_box))
        ):
            raise ValueError("source_size [H,W] and crop_box [L,T,R,B] must be integers")
        self.source_size = tuple(source_size)
        self.crop_box = tuple(crop_box)
        height, width = self.source_size
        left, top, right, bottom = self.crop_box
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError("crop_box must lie inside source_size")

    @classmethod
    def from_mode(cls, mode):
        if mode == "gr1_crop_force_resize":
            # Stored GR1 camera layout, independent of consumer input_size.
            return cls(source_size=(256, 256), crop_box=(0, 43, 256, 211))
        if mode not in {"resize_crop", "force_resize"}:
            raise ValueError("Unknown image_resize_mode: " + str(mode))
        return None

    def crop(self, rgb):
        rgb = np.asarray(rgb)
        if (
            rgb.dtype != np.uint8
            or rgb.ndim not in (3, 4)
            or rgb.shape[-3:] != (*self.source_size, 3)
        ):
            raise ValueError(
                "Observation crop requires uint8 RGB [H,W,3] or [T,H,W,3] "
                "matching source_size"
            )
        left, top, right, bottom = self.crop_box
        return np.ascontiguousarray(rgb[..., top:bottom, left:right, :])


class ImageResize:
    """Deterministic geometry shared by training clips and raw action inference."""

    def __init__(self, mode, input_size, *, concat_multi_camera=None):
        self.concat_multi_camera = concat_multi_camera
        self.mode = mode
        self.input_size = spatial_pair(input_size, "ImageResize input_size")
        if self.input_size[0] != self.input_size[1] and mode not in {"force_resize", "gr1_crop_force_resize"}:
            raise ValueError("Rectangular ImageResize requires force_resize or gr1_crop_force_resize")
        self.observation_crop = ObservationCrop.from_mode(mode)

    @classmethod
    def from_config(cls, framework):
        # Other retained frameworks keep their established input pipelines.
        if not str(framework.get("name", "")).lower().startswith("vld_wam"):
            return None
        teacher_hw = spatial_pair(framework["vision_teacher"]["input_size"], "vision_teacher.input_size")
        vlm_hw = teacher_hw
        if framework.get("name") != "VLD_WAM_FLUX":
            vlm_hw = spatial_pair((framework.get("vlm") or {}).get("input_size", teacher_hw), "vlm.input_size")
        grid_hw = spatial_pair(framework["visual_dynamics"].get("grid_size", 4), "visual_dynamics.grid_size")
        rectangular = any(h != w for h, w in (teacher_hw, vlm_hw, grid_hw))
        concat = framework.get("concat_multi_camera")
        if concat not in (None, "robotwin"):
            raise ValueError("concat_multi_camera must be null or robotwin")
        mode = framework.get(
            "image_resize_mode",
            "force_resize" if rectangular or concat else "resize_crop",
        )
        if rectangular or concat:
            if mode not in {"force_resize", "gr1_crop_force_resize"}:
                raise ValueError("Rectangular/composed inputs require force_resize or gr1_crop_force_resize")
            for name, shape in (("vlm.input_size", vlm_hw), ("visual_dynamics.grid_size", grid_hw)):
                if teacher_hw[0] * shape[1] != teacher_hw[1] * shape[0]:
                    raise ValueError(f"{name} must match vision_teacher.input_size H:W aspect ratio")
        input_hw = tuple(max(t, v) for t, v in zip(teacher_hw, vlm_hw))
        return cls(mode, input_hw, concat_multi_camera=concat)

    def resize(self, rgb):
        rgb = np.asarray(rgb)
        if (
            rgb.dtype != np.uint8
            or rgb.ndim not in (3, 4)
            or rgb.shape[-1] != 3
            or min(rgb.shape) <= 0
        ):
            raise ValueError("ImageResize requires nonempty uint8 RGB [H,W,3] or [T,H,W,3]")
        if self.observation_crop is not None:
            rgb = self.observation_crop.crop(rgb)
        is_image = rgb.ndim == 3

        def resize_frame(frame):
            # Match the existing Qwen/teacher PIL bilinear geometry, including
            # rounding, so equal-size evaluation inputs keep their old pixels.
            image = Image.fromarray(frame)
            size = self.input_size[0] if self.mode == "resize_crop" else self.input_size
            image = F.resize(image, size, interpolation=T.InterpolationMode.BILINEAR, antialias=True)
            if self.mode == "resize_crop":
                image = F.center_crop(image, self.input_size)
            return np.asarray(image)

        result = np.stack(
            [resize_frame(frame) for frame in (rgb[None] if is_image else rgb)]
        )
        return result[0] if is_image else result

    def _views(self, views):
        """Compose RoboTwin head/left/right cameras in that order.

        Images are uint8 HWC, clips are uint8 THWC with synchronized timesteps.
        Composition happens before final consumer sizing and optional augmentation.
        """
        if self.concat_multi_camera is None:
            return [self.resize(view) for view in views]
        num_views = 3
        if len(views) != num_views:
            raise ValueError(f"{self.concat_multi_camera} composition requires exactly {num_views} raw camera views")
        arrays = [np.asarray(view) for view in views]
        for rgb in arrays:
            if (
                rgb.dtype != np.uint8
                or rgb.ndim not in (3, 4)
                or rgb.shape[-1] != 3
                or min(rgb.shape) <= 0
                or rgb.shape[:-3] != arrays[0].shape[:-3]
            ):
                raise ValueError("Camera composition requires synchronized uint8 HWC images or THWC clips")
        tiles = []
        sizes = ((256, 320), (128, 160), (128, 160))
        for rgb, size in zip(arrays, sizes):
            frames = rgb[None] if rgb.ndim == 3 else rgb
            tile = np.stack(
                [
                    np.asarray(
                        F.resize(
                            Image.fromarray(frame),
                            size,
                            interpolation=T.InterpolationMode.BILINEAR,
                            antialias=True,
                        )
                    )
                    for frame in frames
                ]
            )
            tiles.append(tile[0] if rgb.ndim == 3 else tile)
        bottom = np.concatenate(tiles[1:], axis=-2)
        canvas = np.concatenate((tiles[0], bottom), axis=-3)  # H,W = 384,320
        return [self.resize(canvas)]

    def examples(self, examples):
        result = []
        for example in examples:
            videos = self._views(example["video"])
            result.append(
                dict(
                    example,
                    video=videos,
                    image=[Image.fromarray(video[0]) for video in videos],
                )
            )
        return result

    def observations(self, images, videos=None):
        images = [
            [Image.fromarray(image) for image in self._views(views)] for views in images
        ]
        videos = None if videos is None else [self._views(views) for views in videos]
        return images, videos
