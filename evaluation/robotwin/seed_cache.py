"""Checkpoint-independent, append-only RoboTwin evaluation cases.

Only a cache miss calls the expert callback. A lock serializes builders; readers
see atomic JSON snapshots. Counts select a prefix and are not cache identity.
"""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
import json
from pathlib import Path

from evaluation.utils import atomic_json

PROTOCOL_VERSION = 2
DESCRIPTION_COUNT = 100
SKIP_REASONS = {"expert_failed", "unstable_expert", "unstable_reset"}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def cache_identity(simulator, seed, task, condition):
    return {
        "simulator": simulator,
        "seed": seed,
        "task": task,
        "condition": condition,
        "protocol_version": PROTOCOL_VERSION,
        "instruction_type": "unseen",
        "description_count": DESCRIPTION_COUNT,
        "pythonhashseed": "0",
    }


def cache_path(root, identity):
    namespace = digest({"simulator": identity["simulator"], "protocol_version": identity["protocol_version"]})
    return (
        Path(root)
        / namespace
        / ("seed_" + str(identity["seed"]))
        / identity["condition"]
        / (identity["task"] + ".json")
    )


@contextmanager
def cache_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def validate_cache(value, identity):
    payload = {k: v for k, v in value.items() if k != "sha256"}
    if value.get("sha256") != digest(payload) or value.get("identity") != identity:
        raise ValueError("Seed cache identity/checksum differs; do not reuse this cache")
    entries, skipped = value.get("entries"), value.get("skipped_seeds")
    if not isinstance(entries, list) or not isinstance(skipped, list):
        raise ValueError("Invalid seed cache lists")
    for index, entry in enumerate(entries):
        if (
            entry.get("episode_index") != index
            or type(entry.get("seed")) is not int
            or not isinstance(entry.get("instruction"), str)
            or not entry["instruction"].strip()
            or not isinstance(entry.get("episode_info"), dict)
        ):
            raise ValueError("Invalid cached episode")
    for entry in skipped:
        if (
            type(entry.get("seed")) is not int
            or entry.get("reason") not in SKIP_REASONS
        ):
            raise ValueError("Invalid cached skipped seed")
    start = 100000 * (1 + identity["seed"])
    seeds = [x["seed"] for x in entries]
    all_seeds = sorted(seeds + [x["seed"] for x in skipped])
    end = value.get("next_seed")
    if (
        type(end) is not int
        or end != start + len(all_seeds)
        or any(s != start + i for i, s in enumerate(all_seeds))
        or seeds != sorted(seeds)
    ):
        raise ValueError("Seed cache has gaps, duplicate seeds or invalid order")
    return value


def read_cache(path, identity, count):
    value = validate_cache(json.loads(path.read_text()), identity)
    if len(value["entries"]) < count:
        raise ValueError("Seed cache does not contain enough accepted cases")
    return value


def ensure_cache(path, identity, count, max_attempts, check_candidate):
    """Callback returns (episode data, None) or (None, known skip reason).

    Persist every completed candidate, including skips. Unexpected errors leave
    the candidate uncommitted so a retry cannot silently change the case set.
    """
    with cache_lock(path):
        start = 100000 * (1 + identity["seed"])
        if path.exists():
            value = validate_cache(json.loads(path.read_text()), identity)
        else:
            value = {
                "identity": identity,
                "entries": [],
                "skipped_seeds": [],
                "next_seed": start,
            }
        while len(value["entries"]) < count:
            seed = value["next_seed"]
            if seed - start >= max_attempts:
                raise RuntimeError("Expert-feasible seed search exhausted")
            index = len(value["entries"])
            entry, reason = check_candidate(seed, index)
            if reason is not None:
                if reason not in SKIP_REASONS or entry is not None:
                    raise ValueError("Invalid expert skip result")
                value["skipped_seeds"].append({"seed": seed, "reason": reason})
            else:
                value["entries"].append(dict(entry, seed=seed, episode_index=index))
            value["next_seed"] = seed + 1
            value.pop("sha256", None)
            value["sha256"] = digest(value)
            validate_cache(value, identity)
            atomic_json(path, value)
        return value


def prefix_identity(value, count):
    """Stable when another run extends the cache beyond this selection."""
    return digest({"identity": value["identity"], "entries": value["entries"][:count]})
