"""Active LeRobot dataset composition for robot training batches."""

import logging
from pathlib import Path

import numpy as np

from training.dataloader.lerobot.data_config import ROBOT_TYPE_CONFIG_MAP
from training.dataloader.lerobot.datasets import LeRobotMixtureDataset, LeRobotSingleDataset
from training.dataloader.lerobot.mixtures import DATASET_NAMED_MIXTURES
from training.dataloader.lerobot.schema import ROBOT_TYPE_TO_EMBODIMENT_TAG

logger = logging.getLogger(__name__)


def collate_robot_samples(
    batch,
    *,
    max_num_views: int,
    video_horizon: int,
    action_horizon: int,
    action_dim: int,
    state_dim: int,
    require_state: bool,
):
    """Validate robot observations, action chunks, padding masks, and state."""
    required_keys = {"image", "video", "lang", "action"}
    for sample_index, sample in enumerate(batch):
        missing_keys = required_keys - sample.keys()
        if missing_keys:
            raise KeyError(f"Robot sample {sample_index} is missing keys: {sorted(missing_keys)}")
        videos = sample["video"]
        num_sample_views = len(videos)
        if not 1 <= num_sample_views <= max_num_views:
            raise ValueError(
                f"Robot sample {sample_index} has {num_sample_views} views; expected "
                f"between 1 and {max_num_views}"
            )
        for view_index, video in enumerate(videos):
            video = np.asarray(video)
            if (
                video.ndim != 4
                or video.shape[0] != video_horizon
                or video.shape[-1] != 3
            ):
                raise ValueError(
                    f"Robot sample {sample_index}, view {view_index} must have shape "
                    f"({video_horizon},H,W,3), got {video.shape}"
                )

        action = np.asarray(sample["action"])
        if action.shape != (action_horizon, action_dim):
            raise ValueError(
                f"Robot sample {sample_index} action must have shape "
                f"({action_horizon}, {action_dim}), got {action.shape}"
            )
        video_is_pad = np.asarray(sample.get("video_is_pad"))
        action_is_pad = np.asarray(sample.get("action_is_pad"))
        if video_is_pad.shape != (video_horizon,) or video_is_pad.dtype != np.bool_:
            raise ValueError(
                f"Robot sample {sample_index} video_is_pad must be bool "
                f"[{video_horizon}], got {video_is_pad.shape} {video_is_pad.dtype}"
            )
        if action_is_pad.shape != (action_horizon,) or action_is_pad.dtype != np.bool_:
            raise ValueError(
                f"Robot sample {sample_index} action_is_pad must be bool "
                f"[{action_horizon}], got {action_is_pad.shape} {action_is_pad.dtype}"
            )
        if not isinstance(sample["image"], list) or not sample["image"]:
            raise ValueError(f"Robot sample {sample_index} image must be a non-empty list")
        if len(sample["image"]) != num_sample_views:
            raise ValueError(
                f"Robot sample {sample_index} must expose the same views to Qwen and "
                "the teacher"
            )
        if not isinstance(sample["lang"], str):
            raise TypeError(f"Robot sample {sample_index} lang must be a string")

        if require_state:
            if "state" not in sample:
                raise KeyError(f"Robot sample {sample_index} is missing required state")
            state = np.asarray(sample["state"])
            if state.shape != (1, state_dim):
                raise ValueError(
                    f"Robot sample {sample_index} state must have shape "
                    f"(1, {state_dim}), got {state.shape}"
                )
    return batch


def build_single_robot_dataset(
    data_root_dir: Path | str,
    data_name: str,
    robot_type: str,
    *,
    delete_pause_frames: bool,
    action_horizon: int,
    video_horizon: int,
    video_frame_stride: int,
    state_normalization: str | None = None,
    action_normalization: str | None = None,
    episode_slice: int | str | None = None,
    absolute_action_padding: str | None = None,
    endpoint_frames_only: bool = False,
    augment_wrist_eef: bool = False,
    max_num_views: int | None = None,
) -> LeRobotSingleDataset:
    """Construct one embodiment-specific LeRobot dataset."""
    try:
        data_config_type = ROBOT_TYPE_CONFIG_MAP[robot_type]
    except KeyError as exc:
        raise ValueError(
            f"Unknown robot_type {robot_type!r}; expected one of "
            f"{sorted(ROBOT_TYPE_CONFIG_MAP)}"
        ) from exc

    if action_horizon != (video_horizon - 1) * video_frame_stride:
        raise ValueError(
            "action_horizon must cover every control step between sampled video "
            f"frames; expected {(video_horizon - 1) * video_frame_stride}, "
            f"got {action_horizon}"
        )
    config_kwargs = dict(
        observation_indices=list(range(0, video_horizon * video_frame_stride, video_frame_stride)),
        action_indices=list(range(action_horizon)),
    )
    if state_normalization is not None:
        config_kwargs["state_normalization"] = state_normalization
    if action_normalization is not None:
        config_kwargs["action_normalization"] = action_normalization
    if robot_type == "robocasa_gr1":
        config_kwargs["augment_wrist_eef"] = augment_wrist_eef
    if augment_wrist_eef and robot_type != "robocasa_gr1":
        raise ValueError("augment_wrist_eef requires robocasa_gr1")
    data_config = data_config_type(**config_kwargs)
    if max_num_views == 1 and robot_type in {"libero_franka", "robotwin_aloha"}:
        # Select before building modalities/transforms so the unused wrist
        # stream is not decoded. Qwen and the teacher share this primary view.
        data_config.video_keys = [
            "video.head" if robot_type == "robotwin_aloha" else "video.primary_image"
        ]
        data_config.video_key_indices = [0]
    embodiment_tag = ROBOT_TYPE_TO_EMBODIMENT_TAG[robot_type]

    modalities = data_config.modality_config()
    if endpoint_frames_only:
        modalities["video"].delta_indices = [0, action_horizon]

    dataset_path = Path(data_root_dir) / data_name
    if (
        robot_type == "libero_franka"
        and not dataset_path.exists()
        and data_name.endswith("_no_noops_1.0.0_lerobot")
    ):
        alternate_path = Path(data_root_dir) / data_name.replace("_no_noops_1.0.0_lerobot", "_no_noops_lerobot")
        if alternate_path.is_dir():
            logger.info("LIBERO dataset %s not found; using %s", dataset_path, alternate_path)
            dataset_path = alternate_path

    return LeRobotSingleDataset(
        dataset_path=dataset_path,
        augment_wrist_eef=augment_wrist_eef,
        modality_configs=modalities,
        transforms=data_config.transform(),
        embodiment_tag=embodiment_tag,
        delete_pause_frame=delete_pause_frames,
        pause_filter_action_mode=getattr(data_config, "pause_filter_action_mode", None),
        pause_filter_action_keys=getattr(data_config, "pause_filter_action_keys", None),
        video_key_indices=getattr(data_config, "video_key_indices", None),
        episode_language_key=getattr(data_config, "episode_language_key", None),
        episode_slice=episode_slice,
        absolute_action_padding=(
            getattr(data_config, "absolute_action_padding", "zero")
            if absolute_action_padding is None
            else absolute_action_padding
        ),
    )


def _deduplicate_mixture(mixture_spec):
    seen = set()
    unique_spec = []
    for dataset_name, weight, robot_type in mixture_spec:
        dataset_key = (dataset_name, robot_type)
        if dataset_key in seen:
            logger.warning("Skipping duplicate dataset entry %s", dataset_key)
            continue
        if weight <= 0:
            raise ValueError(f"Dataset {dataset_key} must have a positive sampling weight, got {weight}")
        seen.add(dataset_key)
        unique_spec.append((dataset_name, weight, robot_type))
    return unique_spec


def build_robot_dataset(
    data_config,
    *,
    action_horizon: int,
    video_horizon: int,
    video_frame_stride: int = 1,
    mode: str = "train",
    seed: int = 42,
    endpoint_frames_only: bool = False,
    max_num_views: int | None = None,
) -> LeRobotMixtureDataset:
    """Build the configured weighted robot dataset mixture."""
    if action_horizon <= 0 or video_horizon <= 0:
        raise ValueError("action_horizon and video_horizon must be positive")

    mixture_name = data_config.data_mix
    try:
        mixture_spec = DATASET_NAMED_MIXTURES[mixture_name]
    except KeyError as exc:
        raise ValueError(
            f"Unknown data_mix {mixture_name!r}; expected one of "
            f"{sorted(DATASET_NAMED_MIXTURES)}"
        ) from exc

    dataset_mixture = [
        (
            build_single_robot_dataset(
                data_root_dir=data_config.data_root_dir,
                data_name=dataset_name,
                robot_type=robot_type,
                delete_pause_frames=bool(data_config.get("delete_pause_frames", True)),
                action_horizon=action_horizon,
                video_horizon=video_horizon,
                video_frame_stride=video_frame_stride,
                state_normalization=data_config.get("state_normalization"),
                action_normalization=data_config.get("action_normalization"),
                episode_slice=data_config.get("episode_slice"),
                augment_wrist_eef=data_config.get("augment_wrist_eef", False),
                absolute_action_padding=data_config.get("absolute_action_padding"),
                endpoint_frames_only=endpoint_frames_only,
                max_num_views=max_num_views,
            ),
            weight,
        )
        for dataset_name, weight, robot_type in _deduplicate_mixture(mixture_spec)
    ]
    return LeRobotMixtureDataset(
        dataset_mixture,
        mode=mode,
        balance_dataset_weights=bool(data_config.get("balance_dataset_weights", False)),
        step_sampling=data_config.get("step_sampling", "uniform_steps"),
        with_state=bool(data_config.get("with_state", False)),
        seed=seed,
        max_retries=int(data_config.get("max_retries", 10)),
    )


__all__ = ["build_robot_dataset", "build_single_robot_dataset", "collate_robot_samples"]
