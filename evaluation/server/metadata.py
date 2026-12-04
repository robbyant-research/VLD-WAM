"""Checkpoint sidecars, readable without importing the training runtime."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from model.config import read_model_config


def checkpoint_identity(checkpoint, config=None, statistics=None):
    """Match the local checkpoint and sidecars across evaluator/server processes."""
    checkpoint = Path(checkpoint).resolve()
    if config is None or statistics is None:
        config, statistics = read_model_config(checkpoint)
    stat = checkpoint.stat()
    return {
        "checkpoint": str(checkpoint),
        "checkpoint_size": stat.st_size,
        "checkpoint_mtime_ns": stat.st_mtime_ns,
        "metadata_sha256": hashlib.sha256(
            json.dumps([config, statistics], sort_keys=True, allow_nan=False).encode()
        ).hexdigest(),
    }


def verify_server_checkpoint(client, checkpoint, config=None, statistics=None):
    expected = checkpoint_identity(checkpoint, config, statistics)
    actual = client.get_server_metadata().get("checkpoint_identity")
    if actual != expected:
        client.close()
        raise ValueError(
            f"Policy server checkpoint identity differs: expected {expected}, got {actual}. "
            "Start the server with the evaluator's checkpoint and current serving code."
        )


def model_max_num_views(config):
    """Read the view limit without importing model/runtime dependencies."""
    visual_config = config["framework"]["vision_teacher"]
    max_num_views = int(visual_config.get("max_num_views", 2))
    if max_num_views < 1:
        raise ValueError("max_num_views must be positive")
    return max_num_views
