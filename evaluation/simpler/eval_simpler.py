"""Sharded Simpler-Env visual-matching eval with episode records independent of videos.

Rollout follows simpler_env.evaluation.maniskill2_evaluator: use its controller
and image helpers, run until truncation (not first success), and use the final
step's `done` as success. Environments are constructed/closed per episode.
"""

import argparse
import hashlib
import json
import logging
import os
import signal
import sys
import threading
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from evaluation.server.metadata import checkpoint_identity, read_model_config
from evaluation.utils import atomic_json, package_directory, source_identity, task_log_output
from evaluation.simpler.model2simpler_interface import SimplerPolicyClient
from evaluation.simpler.protocol import DEFAULT_SUITES, SUITES, assign_tasks, overlay_path, variants

logger = logging.getLogger(__name__)


def episode_key(variant, episode):
    return f"{variant.name}/{episode:04d}"


def load_task_result(path, task, recipes, settings=None):
    """Task-owned resume file, like RoboCasa-GR1; one worker writes each task."""
    protocol_digest = hashlib.sha256(
        json.dumps([asdict(v) for v in recipes], sort_keys=True).encode()
    ).hexdigest()
    if not path.exists():
        return {
            "task": task,
            "settings": settings,
            "protocol_sha256": protocol_digest,
            "episodes": {},
        }
    result = json.loads(path.read_text())
    if result.get("protocol_sha256") != protocol_digest:
        raise ValueError(f"Evaluation protocol differs or is missing: {path}. Use a new --output-dir.")
    if result.get("task") != task or (settings is not None and result.get("settings") != settings):
        raise ValueError(f"Evaluation settings differ: {path}. Use a new --output-dir.")
    expected = {
        episode_key(v, e): (v, e) for v in recipes for e in range(len(v.episodes))
    }
    episodes = result.get("episodes")
    if not isinstance(episodes, dict) or not isinstance(result.get("settings"), dict):
        raise TypeError(f"Invalid task resume file: {path}")
    for key, record in episodes.items():
        if key not in expected:
            raise ValueError(f"Unexpected episode {key} in {path}")
        variant, episode = expected[key]
        if (
            record.get("variant") != variant.name
            or record.get("episode") != episode
            or type(record.get("success")) is not bool
            or type(record.get("any_step_success")) is not bool
            or (record["success"] and not record["any_step_success"])
            or record.get("object_options") != variant.episodes[episode]
            or type(record.get("steps")) is not int
            or not 1 <= record["steps"] <= variant.max_steps
        ):
            raise ValueError(f"Invalid episode {key} in {path}")
    return result


def mean_rate(values):
    return float(np.mean(values))


def simulator_root():
    root = package_directory("simpler_env").parent
    if package_directory("mani_skill2_real2sim") != (root / "ManiSkill2_real2sim/mani_skill2_real2sim").resolve():
        raise ValueError("Install Simpler-Env and its ManiSkill submodule together using README.md")
    return root


def simulator_identity(root, recipes):
    root = Path(root)
    overlays = {str(overlay_path(root, variant).relative_to(root)) for variant in recipes}
    return source_identity(
        root, ["simpler_env", "ManiSkill2_real2sim/mani_skill2_real2sim", *sorted(overlays)],
        ("numpy", "sapien", "gymnasium", "scipy", "transforms3d"),
    )


def summarize(output, checkpoint, recipes, simulator):
    tasks = {}
    suites = {}
    benchmark_tasks = {}
    config, statistics = read_model_config(checkpoint)
    identity = {**checkpoint_identity(checkpoint, config, statistics), "simulator": simulator}
    settings = None
    for task_name in dict.fromkeys(v.task for v in recipes):
        task_recipes = [v for v in recipes if v.task == task_name]
        path = output / task_name / "episodes.json"
        result = load_task_result(path, task_name, task_recipes)
        if result["settings"] is None:
            raise ValueError(f"Evaluation incomplete: missing {path}")
        if any(result["settings"].get(key) != value for key, value in identity.items()):
            raise ValueError(f"Checkpoint or metadata differs: {path}")
        if settings is not None and result["settings"] != settings:
            raise ValueError(f"Mixed evaluation settings: {path}")
        settings = result["settings"]
        task = {
            "suite": task_recipes[0].suite,
            "successes": 0,
            "episodes": 0,
            "any_step_successes": 0,
        }
        for variant in task_recipes:
            for episode in range(len(variant.episodes)):
                key = episode_key(variant, episode)
                if key not in result["episodes"]:
                    raise ValueError(f"Evaluation incomplete: missing {task_name}/{key}")
                record = result["episodes"][key]
                task["successes"] += int(record["success"])
                task["any_step_successes"] += int(record["any_step_success"])
                task["episodes"] += 1
                if variant.suite == "drawer":
                    # Official VM: first pool the nine poses within each task/URDF.
                    group = task.setdefault("variant_groups", {}).setdefault(
                        variant.name.split("_pose", 1)[0],
                        {"successes": 0, "any_step_successes": 0, "episodes": 0},
                    )
                    group["successes"] += int(record["success"])
                    group["any_step_successes"] += int(record["any_step_success"])
                    group["episodes"] += 1
        tasks[task_name] = task
    for name, task in tasks.items():
        # Each URDF has equal weight, independently of its episode count.
        groups = list(task.get("variant_groups", {"all": task}).values())
        for metric, count in (("success_rate", "successes"), ("any_step_success_rate", "any_step_successes")):
            task[metric] = mean_rate([g[count] / g["episodes"] for g in groups])
        group = "drawer" if name.startswith(("open_", "close_")) else name
        combined = benchmark_tasks.setdefault(
            group,
            {
                "suite": task["suite"],
                "successes": 0,
                "episodes": 0,
                "any_step_successes": 0,
            },
        )
        combined["successes"] += task["successes"]
        combined["episodes"] += task["episodes"]
        combined["any_step_successes"] += task["any_step_successes"]
    for name, task in benchmark_tasks.items():
        members = (
            [row for key, row in tasks.items() if key.startswith(("open_", "close_"))]
            if name == "drawer"
            else [tasks[name]]
        )
        # Three levels per Open/Close: equal task weights reproduce the official
        # mean over 12 task/URDF cells per verb, then mean(Open, Close).
        for metric in ("success_rate", "any_step_success_rate"):
            task[metric] = mean_rate([row[metric] for row in members])
        suites.setdefault(task["suite"], []).append(task["success_rate"])
    summary = {
        "checkpoint": str(checkpoint),
        "tasks": tasks,
        "benchmark_tasks": benchmark_tasks,
        "suites": {
            suite: {
                "task_mean_success_rate": float(np.mean(rates)),
                "task_mean_any_step_success_rate": mean_rate(
                    [
                        t["any_step_success_rate"]
                        for t in benchmark_tasks.values()
                        if t["suite"] == suite
                    ]
                ),
            }
            for suite, rates in suites.items()
        },
        "episodes": sum(t["episodes"] for t in tasks.values()),
        "episode_success_rate": sum(t["successes"] for t in tasks.values())
        / sum(t["episodes"] for t in tasks.values()),
        "environment_task_mean_success_rate": float(
            np.mean([t["success_rate"] for t in tasks.values()])
        ),
        "task_mean_success_rate": float(
            np.mean([t["success_rate"] for t in benchmark_tasks.values()])
        ),
    }
    any_successes = sum([t["any_step_successes"] for t in tasks.values()])
    summary["episode_any_step_success_rate"] = any_successes / summary["episodes"]
    summary["environment_task_mean_any_step_success_rate"] = mean_rate(
        [t["any_step_success_rate"] for t in tasks.values()]
    )
    summary["task_mean_any_step_success_rate"] = mean_rate(
        [t["any_step_success_rate"] for t in benchmark_tasks.values()]
    )
    atomic_json(output / "summary.json", summary)
    print(
        f"Simpler-Env complete: {summary['episodes']} episodes, "
        f"Summary: {output / 'summary.json'}",
        flush=True,
    )
    return summary


def simulator_runtime():
    from imageio.v2 import mimwrite
    from simpler_env.utils.env.env_builder import build_maniskill2_env, get_robot_control_mode
    from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict
    from transforms3d.euler import euler2quat
    from transforms3d.quaternions import qmult

    return SimpleNamespace(
        build=build_maniskill2_env,
        control=get_robot_control_mode,
        image=get_image_from_maniskill2_obs_dict,
        video=mimwrite,
        quaternion=lambda yaw: qmult(euler2quat(0, 0, yaw), np.array([0, 0, 0, 1])),
    )


def run_episode(policy, variant, object_options, args, runtime, *, video_path=None, seed=None):
    overlay = overlay_path(args.simpler_root, variant)
    if not overlay.is_file():
        raise FileNotFoundError(overlay)
    control = runtime.control(variant.robot, "rt1")
    env_kwargs = variant.env_kwargs.copy()
    if variant.raytracing:
        env_kwargs = {"shader_dir": "rt", **env_kwargs}
    env = runtime.build(
        variant.env_name,
        **env_kwargs,
        obs_mode="rgbd",
        robot=variant.robot,
        sim_freq=variant.sim_freq,
        control_mode=control,
        control_freq=variant.control_freq,
        max_episode_steps=variant.max_steps,
        scene_name=variant.scene_name,
        renderer_kwargs={"device": args.render_device},
        camera_cfgs={"add_segmentation": True},
        rgb_overlay_path=str(overlay),
    )
    try:
        reset_kwargs = {
            "options": {
                "robot_init_options": {
                    "init_xy": np.array(variant.robot_xy),
                    "init_rot_quat": runtime.quaternion(variant.yaw),
                },
                "obj_init_options": deepcopy(object_options),
            }
        }
        if seed is not None:
            reset_kwargs["seed"] = seed
        observation, _ = env.reset(**reset_kwargs)
        instruction = env.get_language_instruction()
        policy.reset(instruction)
        image = runtime.image(env, observation, camera_name=args.obs_camera_name)
        images = [image] if video_path is not None else None
        steps = 0
        truncated = False
        done = False
        any_step_success = False
        info = {}
        # Upstream intentionally ignores done as a stopping criterion. Success
        # is read at the final step; some task predicates include historical success.
        while not truncated:
            _, action = policy.step(image, instruction)
            if action["terminate_episode"][0] > 0:
                raise ValueError("This protocol requires policies without predicted termination")
            observation, _, done, truncated, info = env.step(
                np.concatenate([action["world_vector"], action["rot_axangle"], action["gripper"]])
            )
            any_step_success |= bool(done)
            steps += 1
            instruction = env.get_language_instruction()
            image = runtime.image(env, observation, camera_name=args.obs_camera_name)
            if images is not None:
                images.append(image)
            if steps >= variant.max_steps and not truncated:
                raise RuntimeError("Environment failed to truncate at protocol max_episode_steps")
        success = bool(done)
        stats = info.get("episode_stats", {})
        # Metrics are recorded before visualization and never parsed from filenames.
        result = {
            "success": success,
            "any_step_success": any_step_success,
            "steps": steps,
            "seed": seed,
            "episode_stats": {
                key: np.asarray(value).tolist() for key, value in stats.items()
            },
        }
        return result, images
    finally:
        env.close()


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--pretrained-path", required=True)
    p.add_argument("--output-dir")
    p.add_argument(
        "--suites", nargs="+", choices=SUITES, default=list(DEFAULT_SUITES),
        help="Select google (all Google tasks), widowx, or individual Google suites; default: both robots",
    )
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=17083)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--action-mode", choices=("ensemble", "chunk", "first"), default="ensemble")
    p.add_argument("--ensemble-horizon", type=int)
    p.add_argument("--ensemble-alpha", type=float, default=0.1)
    p.add_argument("--action-scale", type=float, default=1.0)
    p.add_argument("--obs-camera-name")
    p.add_argument("--render-device", default="cuda:0", help="SAPIEN device in simulator CUDA-visible namespace")
    p.add_argument("--seed", type=int, help="Optional reset seed + episode index; omitted matches inherited resets")
    p.add_argument(
        "--max-success-videos",
        type=int,
        default=2,
        help="Per output folder; 0 disabled, -1 unlimited",
    )
    p.add_argument(
        "--max-failure-videos",
        type=int,
        default=2,
        help="Per output folder; 0 disabled, -1 unlimited",
    )
    p.add_argument("--summarize-only", action="store_true")
    p.add_argument("--progress-only", action="store_true")
    p.add_argument("--list-only", action="store_true")
    return p


def progress_rows(output, recipes):
    """Use the final report's task/URDF weighting on completed live records."""
    from evaluation.metrics import aggregate_row, simpler_rows, snapshot

    cells = {}
    for variant in recipes:
        cell = variant.name.split("_pose", 1)[0] if variant.suite == "drawer" else "all"
        cells.setdefault((variant.task, cell), set()).update(
            episode_key(variant, episode) for episode in range(len(variant.episodes))
        )
    groups = [(f"{task}/{cell}", {task: keys}) for (task, cell), keys in cells.items()]
    rows = snapshot(output, groups, ("success", "any_step_success"))
    tasks = {}
    for (task, _cell), row in zip(cells, rows):
        tasks.setdefault(task, []).append(row)
    return simpler_rows(
        {task: aggregate_row(task, selected) for task, selected in tasks.items()}
    )


def monitor_progress(output, recipes):
    """Only the launcher-owned monitor draws the aggregate progress bar."""
    from evaluation.metrics import LiveMetrics

    stopped = threading.Event()
    previous = {
        sig: signal.signal(sig, lambda *_: stopped.set())
        for sig in (signal.SIGINT, signal.SIGTERM)
    }
    panel = LiveMetrics("simpler")

    def refresh():
        panel.render(*progress_rows(output, recipes))

    try:
        while not stopped.is_set():
            refresh()
            stopped.wait(0.5)
    finally:
        refresh()
        panel.close()
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def parse_args(argv=None):
    args = parser().parse_args(argv)
    if not 0 <= args.shard_index < args.num_shards or args.num_shards < 1:
        raise ValueError("Require 0 <= shard_index < num_shards")
    if args.max_success_videos < -1 or args.max_failure_videos < -1:
        raise ValueError("Video limits must be >= -1")
    if len(set(args.suites)) != len(args.suites):
        raise ValueError("Evaluation suites must be unique")
    return args


def main(argv=None):
    args = parse_args(argv)
    recipes = variants(args.suites)
    checkpoint = Path(args.pretrained_path).resolve()
    output = Path(args.output_dir or f"results/{checkpoint.parents[1].name}/simpler")
    if args.list_only:
        print(
            json.dumps(
                {
                    "variants": len(recipes),
                    "episodes": sum(len(v.episodes) for v in recipes),
                    "protocol": [asdict(v) for v in recipes],
                    "worker_tasks": assign_tasks(recipes, args.num_shards),
                },
                indent=2,
            )
        )
        return
    if args.progress_only:
        return monitor_progress(output, recipes)
    args.simpler_root = str(simulator_root())
    simulator = simulator_identity(args.simpler_root, recipes)
    if args.summarize_only:
        summarize(output, checkpoint, recipes, simulator)
        return
    config, _statistics = read_model_config(checkpoint)
    settings = {
        **checkpoint_identity(checkpoint, config, _statistics),
        "simulator": simulator,
        "action_model": {
            key: config["framework"]["action_model"].get(key)
            for key in ("action_dim", "action_horizon", "action_execution")
        },
        "action_normalization": config.get("datasets", {})
        .get("action_data", {})
        .get("action_normalization", "q99"),
        **{
            key: getattr(args, key)
            for key in (
                "action_mode",
                "ensemble_horizon",
                "ensemble_alpha",
                "action_scale",
                "obs_camera_name",
                "seed",
            )
        },
    }
    os.environ.setdefault("DISPLAY", "")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    runtime = None
    policies = {}
    try:
        # Task ownership prevents concurrent rewrites of its single resume file.
        for task in assign_tasks(recipes, args.num_shards)[args.shard_index]:
            task_recipes = [v for v in recipes if v.task == task]
            task_dir = output / task
            task_dir.mkdir(parents=True, exist_ok=True)
            path = task_dir / "episodes.json"
            with task_log_output(task_dir / "eval.log") as log:
                result = load_task_result(path, task, task_recipes, settings)
                log.write(f"Evaluation settings: {json.dumps(settings)}\n")
                saved = {
                    outcome: len(list(task_dir.glob(f"*_{'success' if outcome else 'failure'}.mp4")))
                    for outcome in (True, False)
                }
                for variant in task_recipes:
                    for episode, object_options in enumerate(variant.episodes):
                        key = episode_key(variant, episode)
                        if key in result["episodes"]:
                            log.write(f"Resume: skip {key}\n")
                            continue
                        if runtime is None:
                            runtime = simulator_runtime()
                        if variant.policy_setup not in policies:
                            policies[variant.policy_setup] = SimplerPolicyClient(
                                checkpoint,
                                variant.policy_setup,
                                args.host,
                                args.port,
                                action_mode=args.action_mode,
                                ensemble_horizon=args.ensemble_horizon,
                                ensemble_alpha=args.ensemble_alpha,
                                action_scale=args.action_scale,
                            )
                        limits = {True: args.max_success_videos, False: args.max_failure_videos}
                        capture = any(
                            limits[outcome] == -1 or saved[outcome] < limits[outcome]
                            for outcome in saved
                        )
                        log.write(f"Start {key}\n")
                        record, images = run_episode(
                            policies[variant.policy_setup],
                            variant,
                            object_options,
                            args,
                            runtime,
                            video_path=True if capture else None,
                            seed=None if args.seed is None else args.seed + episode,
                        )
                        success = record["success"]
                        record.update(
                            variant=variant.name,
                            episode=episode,
                            object_options=object_options,
                            video=None,
                        )
                        result["episodes"][key] = record
                        atomic_json(path, result)
                        if images is not None and (limits[success] == -1 or saved[success] < limits[success]):
                            video = (
                                task_dir
                                / f"{variant.name}_episode_{episode:04d}_{'success' if success else 'failure'}.mp4"
                            )
                            try:
                                runtime.video(str(video), images, fps=5)
                                record["video"] = video.name
                                atomic_json(path, result)
                                saved[success] += 1
                            except Exception:
                                video.unlink(missing_ok=True)
                                record["video"] = None
                                logger.exception("Video write failed; episode metric remains saved")
                        log.write(f"Complete {key}: success={success}\n")
    finally:
        for policy in policies.values():
            policy.close()
    if args.num_shards == 1:
        summarize(output, checkpoint, recipes, simulator)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    main()
