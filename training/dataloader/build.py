"""Configuration-selected construction for active training dataloaders."""

from functools import partial

from torch.utils.data import DataLoader


def _training_collate(collate_fn, data_config, framework_config):
    from model.preprocessing import ImageResize
    from training.dataloader.augmentation import training_collate

    image_resize = ImageResize.from_config(framework_config)
    return training_collate(collate_fn, data_config.get("video_augmentation") or {}, image_resize)


def _video_layout(cfg):
    """Return the temporal length and maximum number of source views."""
    teacher_config = cfg.framework.vision_teacher
    return int(teacher_config.num_frames), int(teacher_config.max_num_views)


def _endpoint_frames_only(cfg):
    """Whether this framework consumes current/future images rather than a clip."""
    return str(cfg.framework.vision_teacher.family).lower() in {
        "lingbot",
        "dino",
        "qwen",
        "vggt",
        "flux",
    }


def build_dataloader(cfg, data_config):
    """Load the selected benchmark mixture without publishing run metadata."""
    from model.config import resolve_gr1_dimensions
    from training.dataloader.robot import build_robot_dataset, collate_robot_samples

    resolve_gr1_dimensions(cfg)
    video_horizon, max_num_views = _video_layout(cfg)
    endpoint_frames_only = _endpoint_frames_only(cfg)
    dataset = build_robot_dataset(
        data_config=data_config,
        action_horizon=cfg.framework.action_model.action_horizon,
        video_horizon=video_horizon,
        video_frame_stride=int(cfg.framework.action_model.get("video_frame_stride", 1)),
        seed=int(cfg.get("seed", 42)),
        endpoint_frames_only=endpoint_frames_only,
        max_num_views=max_num_views,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=int(data_config.per_device_batch_size),
        collate_fn=_training_collate(
            partial(
                collate_robot_samples,
                max_num_views=max_num_views,
                video_horizon=2 if endpoint_frames_only else video_horizon,
                action_horizon=int(cfg.framework.action_model.action_horizon),
                action_dim=int(cfg.framework.action_model.action_dim),
                state_dim=int(cfg.framework.action_model.state_dim),
                require_state=bool(data_config.get("with_state", False)),
            ),
            data_config,
            cfg.framework,
        ),
        num_workers=int(data_config.get("num_workers", 8)),
        # LeRobotMixtureDataset maps each index to a reproducible random sample
        # using (epoch, index, seed), so shuffling the index stream is redundant.
        shuffle=False,
    )

    return dataloader


__all__ = ["build_dataloader"]
