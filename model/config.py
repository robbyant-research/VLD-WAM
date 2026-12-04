"""Policy configuration and checkpoint sidecars, without model-runtime imports."""

import json
from pathlib import Path

from omegaconf import OmegaConf


def local_checkpoint_path(checkpoint, *, name, directory=False):
    """Resolve an existing local path without falling back to a model hub."""
    kind = "directory" if directory else "file or directory"
    if not checkpoint:
        raise ValueError(f"{name} must point to a local checkpoint {kind}")
    path = Path(checkpoint).expanduser()
    valid = path.is_dir() if directory else path.is_file() or path.is_dir()
    if not valid:
        raise FileNotFoundError(
            f"{name} must point to an existing local {kind}: {path}. "
            "Automatic downloads are disabled; download the weights first or correct the path."
        )
    return path.resolve()


def read_model_config(pretrained_checkpoint):
    """Load a checkpoint's resolved YAML config and dataset statistics."""
    checkpoint_path = Path(pretrained_checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint {str(checkpoint_path)!r} does not exist.")

    if checkpoint_path.suffix != ".pt":
        raise ValueError(f"Expected a .pt checkpoint, got {checkpoint_path}")

    run_dir = checkpoint_path.parents[1]
    config_path = run_dir / "config.yaml"
    statistics_path = run_dir / "dataset_statistics.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing config.yaml for {run_dir}")
    if not statistics_path.exists():
        raise FileNotFoundError(f"Missing dataset_statistics.json for {run_dir}")

    config = OmegaConf.load(config_path)
    resolved_config = OmegaConf.to_container(config, resolve=True)
    with statistics_path.open() as statistics_file:
        norm_stats = json.load(statistics_file)

    return resolved_config, norm_stats


def resolve_gr1_dimensions(cfg):
    """Resolve explicit GR1 switch before model construction and saving metadata.

    Missing switch preserves historical configs. An explicit false also lets a
    saved augmented recipe be reused for a fresh 29D experiment.
    """
    data = cfg.get("datasets", {}).get("action_data")
    if data is None or "augment_wrist_eef" not in data:
        return
    enabled = data["augment_wrist_eef"]
    if type(enabled) is not bool:
        raise ValueError("augment_wrist_eef must be a YAML boolean")
    if data.get("data_mix") != "robocasa_gr1_24":
        if enabled:
            raise ValueError("augment_wrist_eef requires robocasa_gr1_24")
        return
    action = cfg["framework"]["action_model"]
    if enabled:
        if (
            data.get("state_normalization", "sin_cos") != "sin_cos"
            or data.get("action_normalization", "mean_std") != "mean_std"
        ):
            raise ValueError("augment_wrist_eef requires sin_cos state and mean_std action normalization")
        action["action_dim"], action["state_dim"] = 47, 76
    else:
        action["action_dim"] = 29
        if action.get("state_dim") != 0 or data.get("with_state", False):
            action["state_dim"] = (
                58 if data.get("state_normalization", "sin_cos") == "sin_cos" else 29
            )


def validate_action_model_config(action_config, *, num_frames: int):
    """Validate the backend-independent temporal layout and backend fields."""
    num_frames = int(num_frames)
    if num_frames <= 1:
        raise ValueError("Teacher num_frames must be greater than one")

    configured_num_frames = action_config.get("num_video_frames")
    if configured_num_frames is not None and int(configured_num_frames) != num_frames:
        raise ValueError(
            "action_model.num_video_frames must match the teacher/video model; "
            f"expected {num_frames}, got {configured_num_frames}"
        )

    configured_horizon = action_config.get("action_horizon")
    if configured_horizon is None:
        raise ValueError("action_model.action_horizon must be present in YAML")
    action_horizon = int(configured_horizon)
    if action_horizon <= 0:
        raise ValueError("action_model.action_horizon must be positive")

    video_frame_stride = int(action_config.get("video_frame_stride", 1))
    if video_frame_stride <= 0:
        raise ValueError("action_model.video_frame_stride must be positive")
    expected_horizon = (num_frames - 1) * video_frame_stride
    if action_horizon != expected_horizon:
        raise ValueError(
            "action_model.action_horizon must cover every control step between "
            "sampled video frames; "
            f"expected {expected_horizon}, got {action_horizon}"
        )

    backend = str(action_config.get("backend", "gr00t"))
    if backend == "gr00t":
        output_dim = int(action_config.hidden_size)
        configured_output_dim = action_config.diffusion_model_cfg.get("output_dim")
        if configured_output_dim is None:
            raise ValueError("GR00T diffusion_model_cfg.output_dim must be present in YAML")
        if int(configured_output_dim) != output_dim:
            raise ValueError(
                "GR00T diffusion_model_cfg.output_dim is derived from "
                f"action_model.hidden_size; expected {output_dim}, got "
                f"{configured_output_dim}"
            )


def _replace_config_strings(value, replacements):
    """Keep existing paths; otherwise map to an available replacement root."""
    if isinstance(value, str):
        for old, new in replacements.items():
            if old not in value:
                continue
            if Path(value).exists():
                return value
            if isinstance(new, (list, tuple)):
                candidates = [value.replace(old, root) for root in new]
                value = next(
                    (path for path in candidates if Path(path).exists()), candidates[0]
                )
            else:
                value = value.replace(old, new)
        return value
    if isinstance(value, dict):
        return {
            key: _replace_config_strings(item, replacements)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_replace_config_strings(item, replacements) for item in value]
    if isinstance(value, tuple):
        return tuple(_replace_config_strings(item, replacements) for item in value)
    return value
