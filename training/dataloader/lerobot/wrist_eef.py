"""GR1 wrist EEF data contracts and DIAL Replay-Correct sidecar loading.

World-frame palm state at t; absolute wrist action at min(t+1,T-1).
Keep module imports lightweight for the simulator client; pandas is train-only.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

JOINT_GROUPS = (
    ("left_arm", 7),
    ("right_arm", 7),
    ("left_hand", 6),
    ("right_hand", 6),
    ("waist", 3),
)
WRIST_GROUPS = (
    ("wrist_l_pos", 3),
    ("wrist_l_rot6d", 6),
    ("wrist_r_pos", 3),
    ("wrist_r_rot6d", 6),
)
WRIST_BODIES = ("gripper0_left_l_palm", "gripper0_right_r_palm")


def standardize_wrist_field(values, stats):
    """NowWAM Gaussian normalization (raw units; population std), float32."""
    return np.clip(
        (np.asarray(values, np.float32) - np.asarray(stats["mean"], np.float32))
        / (np.asarray(stats["std"], np.float32) + 1e-8),
        -5,
        5,
    )


def wrist_state_from_sim(sim):
    """World-frame palm poses in meters / rot6d columns, exactly DIAL replay.

    No image/camera transform. Read only the current MuJoCo forward state.
    """
    parts = []
    for name in WRIST_BODIES:
        body = sim.model.body_name2id(name)
        parts.extend(
            (
                sim.data.body_xpos[body].copy(),
                sim.data.body_xmat[body].reshape(3, 3)[:, :2].T.reshape(6).copy(),
            )
        )
    result = np.concatenate(parts).astype(np.float32)
    if result.shape != (18,) or not np.isfinite(result).all():
        raise ValueError("Expected finite world-frame wrist poses [18]")
    return result


class WristEEFReplay:
    def __init__(self, dataset_path, episodes):
        self.root = (
            Path(dataset_path).parent.parent
            / "Replay-Correct"
            / Path(dataset_path).name.removeprefix("gr1_unified.")
            / "parquet"
        )
        self.episodes = {int(row["episode_index"]): row for row in episodes}

    def path(self, episode_index):
        demo = int(self.episodes[episode_index]["trajectory_id"].rsplit("-", 1)[-1])
        return self.root / f"demo_{demo}.parquet"

    def augment_metadata(self, metadata):
        # Virtual columns keep the original 44D arrays and source metadata intact.
        for modality in ("state", "action"):
            for name, width in WRIST_GROUPS:
                if name in metadata[modality]:
                    raise ValueError("augment_wrist_eef expects original, unaugmented LeRobot metadata")
                metadata[modality][name] = dict(
                    original_key=f"{modality}.{name}",
                    start=0,
                    end=width,
                    absolute=True,
                    dtype="float32",
                )
        return metadata

    def read(self, path, columns=None):
        import pandas as pd

        index = int(Path(path).stem.rsplit("_", 1)[-1])
        virtual = {
            f"{m}.{name}" for m in ("state", "action") for name, _ in WRIST_GROUPS
        }
        original = (
            None if columns is None else [key for key in columns if key not in virtual]
        )
        data = pd.read_parquet(path, columns=original or None)
        replay_path = self.path(index)
        replay = pd.read_parquet(
            replay_path, columns=["timestep"] + [k for k, _ in WRIST_GROUPS]
        )
        length = int(self.episodes[index]["length"])
        if (
            len(data) != length
            or len(replay) != length
            or not np.array_equal(replay["timestep"].to_numpy(), np.arange(length))
        ):
            raise ValueError(f"LeRobot/replay frame alignment mismatch: {path}, {replay_path}")
        for name, width in WRIST_GROUPS:
            values = np.stack(replay[name]).astype(np.float32)
            if values.shape != (length, width) or not np.isfinite(values).all():
                raise ValueError(f"Invalid wrist field {name} in {replay_path}")
            data[f"state.{name}"] = list(values)
            data[f"action.{name}"] = list(values[np.minimum(np.arange(length) + 1, length - 1)])
        return data if columns is None else data[columns]
