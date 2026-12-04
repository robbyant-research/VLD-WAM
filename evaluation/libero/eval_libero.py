from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import fcntl
import hashlib
import io
import json
import logging
import math
import os
import signal
import sys
import threading
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from evaluation.libero.benchmark import CATEGORIES, get_task_suite, load_initial_states, simulator_identity
from evaluation.server.metadata import checkpoint_identity, model_max_num_views, read_model_config
from evaluation.utils import atomic_json, task_log_output

LOGGER = logging.getLogger("libero_eval")

os.environ["TOKENIZERS_PARALLELISM"] = "false"
LIBERO_GRIPPER_OPEN = -1.0
LIBERO_GRIPPER_CLOSED = 1.0
LIBERO_DUMMY_ACTION = [0.0] * 6 + [LIBERO_GRIPPER_OPEN]
LIBERO_ENV_RESOLUTION = 256  # resolution used to render training data
DEFAULT_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
MAX_STEPS = {
    "libero_spatial": 250,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_mix": 520,
}


def checkpoint_settings(checkpoint):
    return {**checkpoint_identity(checkpoint), "simulator": simulator_identity()}


@dataclasses.dataclass(frozen=True)
class TaskGroup:
    suite_name: str
    category: str | None
    suite: object

    @property
    def name(self):
        return self.category.replace(" ", "_") if self.category else self.suite_name

    @property
    def max_steps(self):
        return MAX_STEPS[self.suite_name]


def build_parser():
    parser = argparse.ArgumentParser(description="Suite/category-sharded LIBERO/LIBERO-Plus evaluation", allow_abbrev=False)
    parser.add_argument("--benchmark", choices=("libero", "libero_plus"), default="libero")
    parser.add_argument("--pretrained-path", required=True)
    parser.add_argument("--output-dir", type=Path)
    groups = parser.add_mutually_exclusive_group()
    groups.add_argument("--suites", nargs="+", choices=DEFAULT_SUITES)
    groups.add_argument("--categories", nargs="+", choices=CATEGORIES)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=15083)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-trials-per-task", type=int)
    parser.add_argument("--num-steps-wait", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--with-state", choices=("auto", "true", "false"), default="auto")
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--max-success-videos", type=int, default=2)
    parser.add_argument("--max-failure-videos", type=int, default=2)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--summarize-only", action="store_true")
    mode.add_argument("--progress-only", action="store_true")
    return parser


def parse_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if (args.benchmark == "libero" and args.categories is not None) or (
        args.benchmark == "libero_plus" and args.suites is not None
    ):
        parser.error("Use --suites for LIBERO and --categories for LIBERO-Plus")
    if args.num_trials_per_task is None:
        args.num_trials_per_task = 1 if args.benchmark == "libero_plus" else 50
    if (
        args.num_trials_per_task < 1
        or args.num_steps_wait < 0
        or not 0 <= args.seed <= 2**32 - args.num_trials_per_task
        or not 0 <= args.shard_index < args.num_shards
        or not 1 <= args.port <= 65535
        or args.max_success_videos < -1
        or args.max_failure_videos < -1
    ):
        parser.error("Invalid episode count, warmup steps, seed, shard, port or video quota")
    selected = args.suites or args.categories
    if selected and len(set(selected)) != len(selected):
        parser.error("Evaluation groups must be unique")
    if args.output_dir is None:
        checkpoint = Path(args.pretrained_path).resolve()
        args.output_dir = Path("results") / checkpoint.parents[1].name / args.benchmark
    return args


def task_groups(args):
    selected = (
        [("libero_mix", category) for category in (args.categories or CATEGORIES)]
        if args.benchmark == "libero_plus"
        else [(suite, None) for suite in (args.suites or DEFAULT_SUITES)]
    )
    # Upstream constructors print inventories; keep the launcher terminal readable.
    with redirect_stdout(io.StringIO()):
        groups = [TaskGroup(suite, category, get_task_suite(suite, category)) for suite, category in selected]
    if any(group.suite.n_tasks < 1 for group in groups):
        raise ValueError("Evaluation groups must contain tasks")
    return groups


def count_groups(args):
    """Limit launcher workers to the selected suites/categories before state loading."""
    with redirect_stdout(io.StringIO()):
        simulator_identity(expected=args.benchmark)
        groups = task_groups(args)
    return len(groups)


def assign_tasks(groups, num_workers):
    """Assign whole suites/categories round-robin; preserve task order within each."""
    if num_workers < 1:
        raise ValueError("num_workers must be positive")
    return [
        [
            (group.name, task_id)
            for group in groups[worker::num_workers]
            for task_id in range(group.suite.n_tasks)
        ]
        for worker in range(num_workers)
    ]


def task_directory(output, group, task_id):
    return Path(output) / group / f"task_{task_id:04d}"


def _episode_key(task_id, episode):
    return f"{task_id}:{episode}"


def validate_result(result, path):
    settings = result.get("settings")
    episodes = result.get("episodes")
    task = result.get("task")
    if not isinstance(settings, dict) or not isinstance(episodes, dict) or not isinstance(task, dict):
        raise ValueError(f"Invalid episode file: {path}")
    task_id = task.get("task_id")
    if (
        type(task_id) is not int
        or task_id < 0
        or not isinstance(task.get("task_description"), str)
    ):
        raise ValueError(f"Invalid task inventory: {path}")
    trials = settings["num_trials_per_task"]
    max_steps = settings["max_steps"]
    if (
        type(trials) is not int
        or trials < 1
        or type(max_steps) is not int
        or max_steps < 1
    ):
        raise ValueError(f"Invalid episode limits: {path}")
    expected = {_episode_key(task_id, e): e for e in range(trials)}
    for key, record in episodes.items():
        if key not in expected or not isinstance(record, dict):
            raise ValueError(f"Unexpected episode {key}: {path}")
        episode = expected[key]
        if (
            record.get("task_id") != task_id
            or record.get("episode_idx") != episode
            or record.get("task_description") != task["task_description"]
            or type(record.get("success")) is not bool
            or type(record.get("steps")) is not int
            or not 1 <= record["steps"] <= max_steps
            or (not record["success"] and record["steps"] != max_steps)
        ):
            raise ValueError(f"Invalid episode {key}: {path}")
    return result


def load_result(directory, group, task_id, settings=None, task=None):
    directory = Path(directory)
    path = directory / "episodes.json"
    if not path.exists():
        return {"group": group, "settings": settings, "task": task, "episodes": {}}
    result = validate_result(json.loads(path.read_text()), path)
    if (
        result.get("group") != group
        or result["task"]["task_id"] != task_id
        or (settings is not None and result["settings"] != settings)
        or (task is not None and result["task"] != task)
    ):
        raise ValueError(f"Evaluation settings or tasks differ: {path}. Use a new output directory.")
    return result


def summarize(output, checkpoint, groups, trials, identity=None):
    """Require complete groups; never silently publish partial benchmark metrics."""
    if not groups or len({group.name for group in groups}) != len(groups):
        raise ValueError("Evaluation groups must be nonempty and unique")
    if type(trials) is not int or trials < 1:
        raise ValueError("Episode count must be a positive integer")
    output = Path(output)
    (output / "summary.json").unlink(missing_ok=True)
    identity = identity if identity is not None else checkpoint_settings(checkpoint)
    common = None
    group_results = {}
    tasks = {}
    for group in groups:
        total = successes = 0
        for task_id in range(group.suite.n_tasks):
            directory = task_directory(output, group.name, task_id)
            result = load_result(directory, group.name, task_id)
            if result["settings"] is None:
                raise ValueError(f"Evaluation incomplete: missing {directory}/episodes.json")
            settings = result["settings"]
            expected_benchmark = "libero_plus" if group.category else "libero"
            if (
                settings.get("task_suite_name") != group.suite_name
                or settings.get("category_value") != group.category
                or settings.get("max_steps") != group.max_steps
                or settings.get("benchmark") != expected_benchmark
            ):
                raise ValueError(f"Group identity differs: {directory}")
            if any(settings.get(k) != v for k, v in identity.items()):
                raise ValueError(f"Checkpoint or metadata differs: {directory}")
            # Horizons differ across standard suites; other runtime settings must match.
            shared = {
                k: v for k, v in settings.items()
                if k not in ("task_suite_name", "category_value", "max_steps")
            }
            if common is not None and shared != common:
                raise ValueError(f"Mixed evaluation settings: {directory}")
            common = shared
            if settings["num_trials_per_task"] != trials:
                raise ValueError(f"Episode count differs: {directory}")
            task = result["task"]
            expected_task = group.suite.get_task(task_id)
            if any(task.get(key) != value for key, value in (
                ("task_description", str(expected_task.language)),
                ("problem_folder", str(expected_task.problem_folder)),
                ("bddl_file", str(expected_task.bddl_file)),
            )):
                raise ValueError(f"Task inventory differs: {directory}")
            count = 0
            for episode in range(trials):
                key = _episode_key(task_id, episode)
                if key not in result["episodes"]:
                    raise ValueError(f"Evaluation incomplete: missing {directory}/{key}")
                count += int(result["episodes"][key]["success"])
            tasks[f"{group.name}/{task_id}"] = {
                "group": group.name,
                "task_id": task_id,
                "task_description": task["task_description"],
                "episodes": trials,
                "successes": count,
                "success_rate": count / trials,
            }
            total += trials
            successes += count
        group_results[group.name] = {
            "episodes": total,
            "successes": successes,
            "success_rate": successes / total,
            "tasks": group.suite.n_tasks,
        }
    total = sum(g["episodes"] for g in group_results.values())
    summary = {
        "complete": True,
        "benchmark": common["benchmark"],
        "checkpoint": identity["checkpoint"],
        "settings": common,
        "groups": group_results,
        "tasks": tasks,
        "episodes": total,
        "episode_success_rate": sum(g["successes"] for g in group_results.values())
        / total,
        "task_mean_success_rate": sum(t["success_rate"] for t in tasks.values())
        / len(tasks),
        "group_mean_success_rate": sum(
            g["success_rate"] for g in group_results.values()
        )
        / len(groups),
    }
    atomic_json(output / "summary.json", summary)
    print(
        f"Evaluation complete: {total} episodes, episode mean success "
        f"{summary['episode_success_rate']:.2%}. Summary: {output / 'summary.json'}",
        flush=True,
    )
    return summary


def _rotate_observation_180(image: np.ndarray) -> np.ndarray:
    """Match the 180-degree image orientation used by the baseline checkpoint data."""
    return np.ascontiguousarray(np.rot90(image, 2))


def _binarize_gripper_open(open_val: np.ndarray | float) -> np.ndarray:
    """Convert policy open probability to LIBERO's -1=open, +1=closed command."""
    arr = np.asarray(open_val, dtype=np.float32).reshape(-1)
    is_open = float(arr[0]) > 0.5
    command = LIBERO_GRIPPER_OPEN if is_open else LIBERO_GRIPPER_CLOSED
    return np.asarray([command], dtype=np.float32)


def short_name(text, max_len=80):
    h = hashlib.md5(text.encode()).hexdigest()[:8]
    clean = text.replace(" ", "_")[:max_len]
    return f"{clean}_{h}"


def _record_episode_done(resume: dict, task_id: int, episode_idx: int, **payload) -> None:
    payload["task_id"] = task_id
    payload["episode_idx"] = episode_idx
    payload["finished_at"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    resume.setdefault("episodes", {})[_episode_key(task_id, episode_idx)] = payload


def _video_quota_available(saved_count: int, limit: int) -> bool:
    return limit < 0 or saved_count < limit


def _count_saved_videos(directory):
    return {
        outcome: len(list(Path(directory).glob(f"*_{outcome}.mp4")))
        for outcome in ("success", "failure")
    }


def _should_capture_video(counts: dict[str, int], success_limit: int, failure_limit: int) -> bool:
    return _video_quota_available(
        counts["success"], success_limit
    ) or _video_quota_available(counts["failure"], failure_limit)


def save_video(directory, filename, images, outcome, limit):
    """Enforce the suite/category video quota while saving a rollout."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".videos.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not _video_quota_available(_count_saved_videos(directory)[outcome], limit):
            return None
        import imageio

        path = directory / filename
        try:
            imageio.mimwrite(path, images, fps=10)
        except Exception:
            path.unlink(missing_ok=True)
            raise
        return str(path)


def evaluation_settings(args, group, identity):
    sensor_acceleration = None
    if group.suite_name == "libero_mix":
        from evaluation.libero.sensor_noise import ACCELERATION_VERSION

        sensor_acceleration = ACCELERATION_VERSION
    return {
        **identity,
        "benchmark": args.benchmark,
        "task_suite_name": group.suite_name,
        "category_value": group.category,
        "seed": args.seed,
        "seed_schedule": "base_seed_once_per_task",
        "sensor_noise": "upstream_every_reset_and_step",
        "sensor_acceleration": sensor_acceleration,
        "num_trials_per_task": args.num_trials_per_task,
        "num_steps_wait": args.num_steps_wait,
        "max_steps": group.max_steps,
        "with_state": args.with_state == "true",
        "obs_resolution": LIBERO_ENV_RESOLUTION,
        "success_rule": "first_done_after_warmup",
    }


def eval_libero(args, groups, identity):
    np.random.seed(args.seed)
    model_config, _ = read_model_config(args.pretrained_path)
    checkpoint_with_state = model_config["datasets"]["action_data"].get("with_state", False)
    if type(checkpoint_with_state) is not bool:
        raise ValueError("datasets.action_data.with_state must be a YAML boolean")
    expected_state = "true" if checkpoint_with_state else "false"
    if args.with_state not in ("auto", expected_state):
        raise ValueError("--with-state must match checkpoint datasets.action_data.with_state")
    args.with_state = expected_state
    max_num_views = model_max_num_views(model_config)
    jobs = assign_tasks(groups, args.num_shards)[args.shard_index]
    if not jobs:
        return
    group_by_name = {group.name: group for group in groups}
    settings = {group.name: evaluation_settings(args, group, identity) for group in groups}
    from evaluation.libero.model2libero_interface import LiberoPolicyClient

    first_group, first_task = jobs[0]
    first_directory = task_directory(args.output_dir, first_group, first_task)
    first_directory.mkdir(parents=True, exist_ok=True)
    with task_log_output(first_directory / "eval.log"):
        LOGGER.info("Arguments: %s", vars(args))
        LOGGER.info("Policy cameras: %s", "primary" if max_num_views == 1 else "primary + wrist")
        model = LiberoPolicyClient(policy_ckpt_path=args.pretrained_path, host=args.host, port=args.port)
    try:
        for group_name, task_id in jobs:
            directory = task_directory(args.output_dir, group_name, task_id)
            directory.mkdir(parents=True, exist_ok=True)
            mode = "a" if directory == first_directory else "w"
            with task_log_output(directory / "eval.log", mode=mode):
                evaluate_task(args, model, group_by_name[group_name], task_id, settings[group_name], max_num_views)
    finally:
        model.close()


def evaluate_task(args, model, group, task_id, settings, max_num_views):
    task = group.suite.get_task(task_id)
    initial_states = load_initial_states(task, plus=group.suite_name == "libero_mix")
    if len(initial_states) < args.num_trials_per_task:
        raise ValueError(f"Not enough predefined initial states for task {group.name}/{task_id}")
    from libero.libero import get_libero_path

    states = np.ascontiguousarray(np.asarray(initial_states[: args.num_trials_per_task]))
    state_signature = str((states.shape, str(states.dtype))).encode() + states.tobytes()
    # Plus camera/robot variants encode parameters in a virtual BDDL filename.
    bddl_file = task.bddl_file
    if group.suite_name == "libero_mix" and "_view_" in bddl_file and "_initstate_" in bddl_file:
        bddl_file = bddl_file.split("_view_")[0] + ".bddl"
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / bddl_file
    task_inventory = {
        "task_id": task_id,
        "task_description": str(task.language),
        "problem_folder": str(task.problem_folder),
        "bddl_file": str(task.bddl_file),
        "bddl_sha256": hashlib.sha256(bddl.read_bytes()).hexdigest(),
        "initial_states_sha256": hashlib.sha256(state_signature).hexdigest(),
    }
    directory = task_directory(args.output_dir, group.name, task_id)
    directory.mkdir(parents=True, exist_ok=True)
    video_directory = directory.parent / "videos"
    resume = (
        load_result(directory, group.name, task_id, settings, task_inventory)
        if args.resume
        else {"group": group.name, "settings": settings, "task": task_inventory, "episodes": {}}
    )
    # Save the contract even if interrupted before the first rollout finishes.
    atomic_json(directory / "episodes.json", resume)
    max_steps = group.max_steps
    completed, successes = 0, 0
    task_description = task.language
    env = None
    try:
        for episode_idx in range(args.num_trials_per_task):
            LOGGER.info(f"\nTask: {task_description}")
            episode_key = _episode_key(task_id, episode_idx)
            done_episode = (
                resume["episodes"].get(episode_key) if args.resume else None
            )
            if done_episode is not None:
                success = bool(done_episode["success"])
                completed += 1
                if success:
                    successes += 1
                LOGGER.info(
                    f"Skipping completed episode task_id={task_id}, episode_idx={episode_idx}, "
                    f"success={success}"
                )
                continue

            if env is None:
                env, task_description = _get_libero_env(task, LIBERO_ENV_RESOLUTION, args.seed)

            model.reset(task_description=task_description)
            env.reset()
            obs = env.set_init_state(initial_states[episode_idx])
            for _ in range(args.num_steps_wait):
                obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)

            replay_images = []
            capture_video = _should_capture_video(
                _count_saved_videos(video_directory), args.max_success_videos, args.max_failure_videos
            )
            done = False
            steps = 0
            for step in range(max_steps):
                img = _rotate_observation_180(obs["agentview_image"])
                images = [img]
                if max_num_views > 1:
                    images.append(_rotate_observation_180(obs["robot0_eye_in_hand_image"]))
                if capture_video:
                    replay_images.append(img)
                observation = {"images": images, "task_description": str(task_description), "step": step}
                if args.with_state == "true":
                    observation["state"] = np.concatenate((
                        obs["robot0_eef_pos"],
                        _quat2axisangle(obs["robot0_eef_quat"]),
                        obs["robot0_gripper_qpos"],
                    ))[None]
                raw = model.step(**observation)["raw_action"]
                position = np.asarray(raw["world_vector"], dtype=np.float32).reshape(-1)
                rotation = np.asarray(raw["rotation_delta"], dtype=np.float32).reshape(-1)
                gripper = np.asarray(raw["open_gripper"], dtype=np.float32).reshape(-1)
                if (position.shape, rotation.shape, gripper.shape) != ((3,), (3,), (1,)):
                    raise ValueError("Expected LIBERO xyz(3), rotation(3) and gripper(1)")
                action = np.concatenate((position, rotation, _binarize_gripper_open(gripper)))
                if not np.isfinite(action).all() or not np.isfinite(gripper).all():
                    raise ValueError("LIBERO action contains NaN/Inf")
                obs, _, done, _ = env.step(action.tolist())
                steps += 1
                if done:
                    successes += 1
                    break

            completed += 1

            _record_episode_done(
                resume,
                task_id,
                episode_idx,
                task_description=str(task_description),
                success=bool(done),
                steps=steps,
                video_path=None,
            )
            atomic_json(directory / "episodes.json", resume)
            suffix = "success" if done else "failure"
            if capture_video:
                task_segment = short_name(task_description.replace(" ", "_"))
                filename = f"rollout_task{task_id:04d}_{task_segment}_episode{episode_idx}_{suffix}.mp4"
                try:
                    video_path = save_video(
                        video_directory, filename, replay_images, suffix,
                        args.max_success_videos if done else args.max_failure_videos,
                    )
                    if video_path is not None:
                        resume["episodes"][episode_key]["video_path"] = video_path
                        atomic_json(directory / "episodes.json", resume)
                except Exception:
                    LOGGER.exception("Video write failed; episode metric remains saved")

            # Log current results
            LOGGER.info(f"Success: {done}")
            LOGGER.info("Task episodes: %s; successes: %s (%.1f%%)", completed, successes, successes / completed * 100)
    finally:
        if env is not None:
            env.close()
    LOGGER.info("Task %s/%s success rate: %.4f (%s/%s)", group.name, task_id, successes / completed, successes, completed)


def _get_libero_env(task, resolution, seed):
    """Initializes and returns the LIBERO environment, along with the task description."""
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    task_description = task.language
    task_bddl_file = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env_args = {"bddl_file_name": str(task_bddl_file), "camera_heights": resolution, "camera_widths": resolution}
    env = OffScreenRenderEnv(**env_args)
    env.seed(seed)  # IMPORTANT: seed seems to affect object positions even when using fixed initial state
    return env, task_description


def _quat2axisangle(quat):
    """
    Copied from robosuite: https://github.com/ARISE-Initiative/robosuite/blob/eafb81f54ffc104f905ee48a16bb15f059176ad3/robosuite/utils/transform_utils.py#L490C1-L512C55
    """
    # clip quaternion
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        # This is (close to) a zero degree rotation, immediately return
        return np.zeros(3)

    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def monitor(output_dir, jobs, trials, description, stopped):
    # Resume snapshots are atomically replaced by each evaluator. This process
    # only reads them; it never writes evaluation results or starts a simulator.
    from evaluation.metrics import BENCHMARK_SUBTASKS, LiveMetrics, libero_mean_label, snapshot

    benchmark = "libero_plus" if description == "LIBERO-Plus" else "libero"
    order = BENCHMARK_SUBTASKS[benchmark]
    jobs = sorted(
        jobs,
        key=lambda job: (
            order.index(job[0]) if job[0] in order else len(order),
            job[0],
        ),
    )
    groups = [
        (
            directory,
            {
                f"{directory}/task_{task:04d}": {
                    _episode_key(task, episode) for episode in range(trials)
                }
                for task in range(count)
            },
        )
        for directory, count in jobs
    ]
    panel = LiveMetrics(benchmark)
    try:
        while True:
            rows = snapshot(output_dir, groups, ("success",))
            panel.render(rows, [(libero_mean_label(benchmark, len(rows)), rows)])
            if stopped.is_set():
                break
            stopped.wait(0.5)
    finally:
        panel.close()


def monitor_progress(args, groups):
    stopped = threading.Event()
    previous = {
        sig: signal.signal(sig, lambda *_: stopped.set())
        for sig in (signal.SIGINT, signal.SIGTERM)
    }
    description = "LIBERO-Plus" if args.benchmark == "libero_plus" else "LIBERO"
    try:
        monitor(
            args.output_dir, [(group.name, group.suite.n_tasks) for group in groups],
            args.num_trials_per_task, description, stopped,
        )
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def main(argv=None):
    args = parse_args(argv)
    simulator = simulator_identity(expected=args.benchmark)
    groups = task_groups(args)
    if args.progress_only:
        return monitor_progress(args, groups)
    identity = {**checkpoint_identity(args.pretrained_path), "simulator": simulator}
    if args.summarize_only:
        return summarize(args.output_dir, args.pretrained_path, groups, args.num_trials_per_task, identity)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").unlink(missing_ok=True)
    eval_libero(args, groups, identity)
    if args.num_shards == 1:
        return summarize(args.output_dir, args.pretrained_path, groups, args.num_trials_per_task, identity)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s][%(name)s][%(levelname)s] - %(message)s",
        stream=sys.stdout,
    )
    main()
