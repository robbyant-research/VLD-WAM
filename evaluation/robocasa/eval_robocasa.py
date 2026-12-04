"""Closed-loop RoboCasa-GR1 evaluation, independent of GR00T/LDA/DIAL packages."""

from __future__ import annotations

import argparse
from importlib.util import find_spec
import inspect
import json
import logging
import os
import random
import signal
import sys
import threading
from copy import deepcopy
from functools import wraps
from pathlib import Path

import numpy as np

from evaluation.server.metadata import checkpoint_identity, read_model_config
from evaluation.utils import atomic_json, source_identity, task_log_output
from evaluation.robocasa.model2robocasa_interface import (
    IMAGE_KEY,
    RoboCasaPolicyClient,
    observation_image,
    observation_language,
    split_action,
)

# This constants-only module has no training-runtime imports.
from training.dataloader.lerobot.mixtures import ROBOCASA_GR1_TASKS

LOGGER = logging.getLogger("robocasa_eval")
ENV_SUFFIX = "_GR1ArmsAndWaistFourierHands_Env"
ROLLOUT_CONTRACT = {
    "success": "any info.success over environment steps",
    "chunk_end_success": "any info.success at the last executed step of an action chunk",
    "stopping": "stop on chunk-end success, environment termination/truncation or step limit",
}


def environment_name(task):
    if task not in ROBOCASA_GR1_TASKS:
        raise ValueError(f"Unknown GR-1 ID task: {task}")
    return f"gr1_unified/{task}{ENV_SUFFIX}"


class _GR1SetupLogFilter(logging.Filter):
    """Suppress expected setup chatter for the arms-and-waist benchmark only."""

    def filter(self, record):
        message = record.getMessage()
        if record.levelno == logging.INFO and message.startswith("Loading controller configuration from:"):
            return False
        if record.levelno == logging.WARNING:
            # GR1ArmsAndWaist deliberately removes head/leg actuation and the
            # free base, while the upstream default_gr1 config includes them.
            for part in ("head", "base", "legs"):
                expected = (
                    f'The config has defined for the controller "{part}", '
                    "but the robot does not have this component. Skipping, but make sure this is intended."
                    f"Removing the controller config for {part} from self.part_controller_config."
                )
                if message == expected:
                    return False
        return True


_GR1_SETUP_LOG_FILTER = _GR1SetupLogFilter()


def require_fixed_hash_seed():
    """Validate startup hash configuration, including direct Python invocations."""
    if os.environ.get("PYTHONHASHSEED") != "0" or sys.flags.hash_randomization != 0:
        raise ValueError(
            "Start Python with PYTHONHASHSEED=0 for RoboCasa-GR1 evaluation; "
            "setting it after interpreter startup is insufficient."
        )


def isolate_distractor_config(tabletop_class):
    """Copy upstream class-shared templates before initialization mutates them.

    RoboCasa-GR1 4840e67 retains distractor_config by reference and resolves
    tuple selectors in place. Different task classes can share nested templates.
    Install only in the eval process, before constructing any environments.
    """
    original = tabletop_class.__init__
    if getattr(original, "_isolates_distractor_config", False):
        return
    signature = inspect.signature(original)

    @wraps(original)
    def initialize(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        bound.arguments["distractor_config"] = deepcopy(bound.arguments["distractor_config"])
        return original(*bound.args, **bound.kwargs)

    initialize._isolates_distractor_config = True
    tabletop_class.__init__ = initialize


def create_environment(task, seed):
    """Use official controllers, camera preprocessing, reset distribution and rewards."""
    simulator_logger = logging.getLogger("robosuite_logs")
    # Filter before import / construction so neither simulator nor root
    # handlers write these messages. addFilter is idempotent for this instance.
    simulator_logger.addFilter(_GR1_SETUP_LOG_FILTER)
    import gymnasium as gym
    import robocasa.utils.gym_utils.gymnasium_groot  # noqa: F401
    from robocasa.environments.tabletop.tabletop import Tabletop

    isolate_distractor_config(Tabletop)

    if simulator_logger.handlers:
        simulator_logger.propagate = False

    # RoboCasa-GR1's reset only seeds global NumPy. The constructor also seeds the
    # independent Generator used to sample objects, placements and language.
    random.seed(seed)
    np.random.seed(seed)
    return gym.make(environment_name(task), enable_render=True, seed=seed)


def rollout_episode(env, policy, seed, max_episode_steps, capture_video=False):
    """Count physical control steps, latch success across *every* step, never chunk indices.

    Track both any-step and chunk-end episode success. A transient success
    inside a chunk does not stop the rollout: later chunks can still satisfy
    the chunk-end metric. Stop once a chunk ends successfully or the simulator
    ends / physical step budget runs out. A shortened final chunk samples its
    last executed step, matching the upstream multistep wrapper.
    No dummy actions, task-specific resets, history frames or oracle dynamics.
    """
    observation, _ = env.reset(seed=seed)
    instruction = observation_language(observation)
    frames = [observation_image(observation).copy()] if capture_video else []
    success = False
    chunk_end_success = False
    first_success_step = None
    first_chunk_end_success_step = None
    steps = 0
    terminated = truncated = False
    while steps < max_episode_steps:
        actions = (
            policy.action_chunk(observation, sim=env.unwrapped.env.sim)
            if getattr(policy, "augment_wrist_eef", False)
            else policy.action_chunk(observation)
        )
        if len(actions) == 0:
            raise ValueError("Policy returned an empty action chunk")
        for action in actions[: max_episode_steps - steps]:
            observation, _, terminated, truncated, info = env.step(split_action(action))
            steps += 1
            signal = np.asarray(info["success"])
            if signal.shape != () or signal.item() not in (False, True):
                raise ValueError("Official environment must return scalar boolean info['success']")
            if bool(signal):
                success = True
                if first_success_step is None:
                    first_success_step = steps
            # 20 Hz control -> 10 FPS video, matching upstream stride=2.
            if capture_video and steps % 2 == 0:
                frames.append(observation_image(observation).copy())
            if terminated or truncated:
                break
        chunk_end_success |= bool(signal)
        if chunk_end_success and first_chunk_end_success_step is None:
            first_chunk_end_success_step = steps
        if terminated or truncated or chunk_end_success:
            break
    return {
        "seed": seed,
        "instruction": instruction,
        "success": success,
        "chunk_end_success": chunk_end_success,
        "steps": steps,
        "first_success_step": first_success_step,
        "first_chunk_end_success_step": first_chunk_end_success_step,
        "terminated": bool(terminated),
        "stopped_on_success": bool(chunk_end_success),
        "truncated": bool(truncated or steps == max_episode_steps),
    }, frames


def evaluation_contract(args):
    checkpoint = Path(args.pretrained_path).resolve()
    config, stats = read_model_config(checkpoint)
    simulator = find_spec("robocasa")
    if simulator is None:
        raise ImportError("Install the pinned RoboCasa-GR1 simulator in this environment")
    return {
        **ROLLOUT_CONTRACT,
        **checkpoint_identity(checkpoint, config, stats),
        "num_trials_per_task": args.num_trials_per_task,
        "max_episode_steps": args.max_episode_steps,
        "seed": args.seed,
        "python_hash_seed": 0,
        "distractor_config_isolation": "deepcopy_before_tabletop_init_v1",
        "action_horizon": config["framework"]["action_model"]["action_horizon"],
        "action_execution": config["framework"]["action_model"].get(
            "action_execution",
            config["framework"]["action_model"]["action_horizon"],
        ),
        "image_key": IMAGE_KEY,
        "language": "episode language without unlocked_waist prefix",
        "seed_schedule": "constructor and reset seed = base seed + episode index",
        "simulator": source_identity(
            Path(simulator.origin).parent, ["."],
            ("robocasa", "robosuite", "mujoco", "numpy", "gymnasium"),
        ),
    }


def load_task_result(path, contract, task):
    """Reject stale, mixed or malformed results instead of silently reusing successes."""
    if not path.exists():
        return {"contract": contract, "task": task, "episodes": {}}
    result = json.loads(path.read_text())
    if result.get("contract") != contract or result.get("task") != task:
        raise ValueError(f"Evaluation contract differs: {path}. Use a new --output-dir.")
    episodes = result["episodes"]
    if not isinstance(episodes, dict):
        raise TypeError(f"Malformed episodes in {path}")
    for key, episode in episodes.items():
        index = int(key)
        if (
            str(index) != key
            or not 0 <= index < contract["num_trials_per_task"]
            or type(episode.get("steps")) is not int
            or type(episode["success"]) is not bool
            or type(episode.get("chunk_end_success")) is not bool
            or (episode["chunk_end_success"] and not episode["success"])
            or episode["seed"] != contract["seed"] + index
            or not 1 <= episode["steps"] <= contract["max_episode_steps"]
        ):
            raise ValueError(f"Invalid completed episode {key} in {path}")
    return result


def evaluate_task(args, policy, task, contract, env_factory=create_environment, log_mode="w"):
    task_dir = Path(args.output_dir) / task
    task_dir.mkdir(parents=True, exist_ok=True)
    with task_log_output(task_dir / "eval.log", mode=log_mode):
        path = task_dir / "episodes.json"
        result = load_task_result(path, contract, task)
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        LOGGER.addHandler(handler)
        # Episode accounting belongs in the task log; the terminal has one total bar.
        previous_propagate = LOGGER.propagate
        LOGGER.propagate = False
        try:
            LOGGER.info("Task %s, contract %s", task, json.dumps(contract, sort_keys=True))
            counts = {
                outcome: len(list(task_dir.glob(f"*_{'success' if outcome else 'failure'}.mp4")))
                for outcome in (False, True)
            }
            limits = {True: args.max_success_videos, False: args.max_failure_videos}
            for episode_index in range(args.num_trials_per_task):
                key = str(episode_index)
                if key in result["episodes"]:
                    LOGGER.info("Resume: skip completed episode %s", key)
                    continue
                capture = any(limits[k] < 0 or counts[k] < limits[k] for k in limits)
                seed = args.seed + episode_index
                env = env_factory(task, seed)
                try:
                    episode, frames = rollout_episode(env, policy, seed, args.max_episode_steps, capture)
                finally:
                    env.close()
                outcome = episode["success"]
                episode["video"] = None
                result["episodes"][key] = episode
                atomic_json(path, result)
                if capture and (limits[outcome] < 0 or counts[outcome] < limits[outcome]):
                    video = Path(f"episode_{episode_index:04d}_{'success' if outcome else 'failure'}.mp4")
                    try:
                        import imageio.v2 as imageio

                        imageio.mimwrite(task_dir / video, frames, fps=10)
                        episode["video"] = str(video)
                        atomic_json(path, result)
                        counts[outcome] += 1
                    except Exception:
                        (task_dir / video).unlink(missing_ok=True)
                        episode["video"] = None
                        LOGGER.exception("Video write failed; episode metric remains saved")
                LOGGER.info(
                    "Episode %d/%d seed=%d success=%s chunk_end_success=%s steps=%d",
                    episode_index + 1,
                    args.num_trials_per_task,
                    seed,
                    outcome,
                    episode["chunk_end_success"],
                    episode["steps"],
                )
        finally:
            LOGGER.propagate = previous_propagate
            LOGGER.removeHandler(handler)
            handler.close()
        return result


def summarize(output_dir, tasks, contract):
    """Task-weighted metric. Never label a partial run as the 24-task benchmark."""
    task_results = {}
    for task in tasks:
        result = load_task_result(Path(output_dir) / task / "episodes.json", contract, task)
        episodes = result["episodes"]
        successes = sum(e["success"] for e in episodes.values())
        chunk_end_successes = sum(e["chunk_end_success"] for e in episodes.values())
        task_results[task] = {
            "episodes": len(episodes),
            "successes": successes,
            "success_rate": successes / len(episodes) if episodes else None,
            "chunk_end_successes": chunk_end_successes,
            "chunk_end_success_rate": chunk_end_successes / len(episodes)
            if episodes
            else None,
            "complete": len(episodes) == contract["num_trials_per_task"],
        }
    complete = all(r["complete"] for r in task_results.values())

    def mean_rate(names, metric="success_rate"):
        rows = [task_results[name] for name in names]
        return (
            float(np.mean([r[metric] for r in rows]))
            if rows and all(r["complete"] for r in rows)
            else None
        )

    articulated = [t for t in tasks if t in ROBOCASA_GR1_TASKS[:6]]
    pick_place = [t for t in tasks if t in ROBOCASA_GR1_TASKS[6:]]
    return {
        "contract": contract,
        "complete": complete,
        "benchmark_complete": complete and set(tasks) == set(ROBOCASA_GR1_TASKS),
        "success_rate": mean_rate(tasks),
        "tasks": task_results,
        "chunk_end_success_rate": mean_rate(tasks, "chunk_end_success_rate"),
        "groups": {
            name: {
                "tasks": len(names),
                "success_rate": mean_rate(names),
                "chunk_end_success_rate": mean_rate(names, "chunk_end_success_rate"),
            }
            for name, names in (("articulated", articulated), ("pick_place", pick_place))
        },
    }


def publish_summary(output_dir, tasks, contract):
    """Write the compact summary once all requested episode records are complete."""
    result = summarize(output_dir, tasks, contract)
    if not result["complete"]:
        LOGGER.error("Evaluation incomplete; summary.json was not updated")
        return 1

    root = Path(output_dir)
    summary = {
        "success_rate": result["success_rate"],
        "chunk_end_success_rate": result["chunk_end_success_rate"],
        "groups": {
            name: {
                "tasks": group["tasks"],
                "success_rate": group["success_rate"],
                "chunk_end_success_rate": group["chunk_end_success_rate"],
            }
            for name, group in result["groups"].items()
        },
        "tasks": {
            task: {
                "episodes": row["episodes"],
                "success": row["successes"],
                "success_rate": row["success_rate"],
                "chunk_end_success": row["chunk_end_successes"],
                "chunk_end_success_rate": row["chunk_end_success_rate"],
            }
            for task, row in result["tasks"].items()
        },
    }
    atomic_json(root / "summary.json", summary, sort_keys=False)
    LOGGER.info(
        "Complete=%s, task-mean success=%s chunk_end_success=%s",
        result["complete"],
        result["success_rate"],
        result["chunk_end_success_rate"],
    )
    return 0


def monitor_progress(args):
    """Read atomic episode snapshots; only this parent-owned process draws bars."""
    from evaluation.metrics import LiveMetrics, snapshot, task_mean_label

    stopped = threading.Event()
    previous = {
        sig: signal.signal(sig, lambda *_: stopped.set())
        for sig in (signal.SIGINT, signal.SIGTERM)
    }
    groups = [
        (task, {task: {str(i) for i in range(args.num_trials_per_task)}})
        for task in ROBOCASA_GR1_TASKS
        if task in args.tasks
    ]
    panel = LiveMetrics("robocasa")

    def refresh():
        rows = snapshot(args.output_dir, groups, ("success", "chunk_end_success"))
        averages = [
            (label, selected)
            for label, names in (
                ("Articulated mean", ROBOCASA_GR1_TASKS[:6]),
                ("Pick-place mean", ROBOCASA_GR1_TASKS[6:]),
            )
            if (selected := [row for row in rows if row["label"] in names])
        ]
        averages.append((task_mean_label(len(rows), len(ROBOCASA_GR1_TASKS)), rows))
        panel.render(rows, averages)

    try:
        while not stopped.is_set():
            refresh()
            stopped.wait(0.5)
    finally:
        # Capture the final writes even if workers finished between polls.
        refresh()
        panel.close()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    return 0


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--pretrained-path", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=16083)
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=ROBOCASA_GR1_TASKS,
        default=list(ROBOCASA_GR1_TASKS),
    )
    parser.add_argument("--num-trials-per-task", type=int, default=50)
    parser.add_argument("--max-episode-steps", type=int, default=720)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-dir")
    parser.add_argument("--max-success-videos", type=int, default=2)
    parser.add_argument("--max-failure-videos", type=int, default=2)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--summarize-only", action="store_true")
    mode.add_argument(
        "--progress-only",
        action="store_true",
        help="Display aggregate episode progress until the launcher stops this process",
    )
    return parser


def parse_args(argv=None):
    args = build_parser().parse_args(argv)
    require_fixed_hash_seed()
    if (
        args.max_success_videos < -1
        or args.max_failure_videos < -1
        or args.num_trials_per_task < 1
        or args.max_episode_steps < 1
        or args.num_shards < 1
        or not 0 <= args.shard_index < args.num_shards
        or not 0 <= args.seed <= 2**32 - args.num_trials_per_task
        or len(set(args.tasks)) != len(args.tasks)
    ):
        raise ValueError("Invalid episode count, step limit, seed, shard or duplicate tasks")
    return args


def main():
    args = parse_args()
    checkpoint = Path(args.pretrained_path).resolve()
    if args.output_dir is None:
        args.output_dir = str(Path("results") / checkpoint.parents[1].name / "robocasa")
    if args.progress_only:
        return monitor_progress(args)
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    contract = evaluation_contract(args)
    if args.summarize_only:
        return publish_summary(args.output_dir, args.tasks, contract)
    tasks = args.tasks[args.shard_index :: args.num_shards]
    if not tasks:
        raise ValueError("This shard has no tasks")
    first_task_dir = Path(args.output_dir) / tasks[0]
    first_task_dir.mkdir(parents=True, exist_ok=True)
    with task_log_output(first_task_dir / "eval.log"):
        policy = RoboCasaPolicyClient(args.pretrained_path, args.host, args.port)
    try:
        for task in tasks:
            # Keep the first task's connection messages from this invocation.
            evaluate_task(
                args, policy, task, contract, log_mode="a" if task == tasks[0] else "w"
            )
    finally:
        policy.close()
    # The launcher publishes the shared summary after every shard has exited.
    if args.num_shards == 1:
        return publish_summary(args.output_dir, tasks, contract)
    return 0


if __name__ == "__main__":
    sys.exit(main())
