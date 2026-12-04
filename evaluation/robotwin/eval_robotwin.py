"""Clean-trained RoboTwin evaluation on clean and randomized scenes.

Uses the pinned upstream environment, expert-feasible seed selection, native
qpos controller, per-task step limits and unseen instruction templates.
Policy/server errors are fatal, never counted as failed robot episodes.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading

import numpy as np

from evaluation.metrics import ROBOTWIN_CONDITIONS as CONDITIONS, ROBOTWIN_TASKS as TASKS
from evaluation.server.metadata import checkpoint_identity
from evaluation.utils import atomic_json, task_log_output
from evaluation.robotwin.model2robotwin_interface import RoboTwinPolicyClient
from evaluation.robotwin.seed_cache import (
    PROTOCOL_VERSION,
    cache_identity,
    cache_path,
    ensure_cache,
    prefix_identity,
    read_cache,
)
from evaluation.robotwin.simulator import (
    check_candidate,
    initialize_task_state,
    load_simulator,
    load_task_args,
    setup_case,
    simulator_identity,
    simulator_root,
)


OUTPUT_NAMES = {"demo_clean": "clean", "demo_randomized": "randomized"}


def rollout(env, policy, instruction, capture=False):
    frames = []
    while not env.eval_success and env.take_action_cnt < env.step_lim:
        observation = env.get_obs()
        if capture:
            from PIL import Image

            frame = Image.fromarray(observation["observation"]["head_camera"]["rgb"])
            frames.append(np.asarray(frame.resize((320, 240))).copy())
        chunk = policy.action_chunk(observation, instruction)
        if len(chunk) == 0:
            raise ValueError("Empty action chunk")
        for action in chunk:
            env.take_action(action, action_type="qpos")
            if env.eval_success or env.take_action_cnt >= env.step_lim:
                break
    return {
        "success": bool(env.eval_success),
        "steps": int(env.take_action_cnt),
        "step_limit": int(env.step_lim),
    }, frames


def validate_result(result, identity, count, start_seed):
    if result.get("identity") != identity:
        raise ValueError("Resume checkpoint/simulator/protocol identity differs")
    episodes = result.get("episodes")
    skipped = result.get("skipped_seeds")
    if (
        not isinstance(episodes, list)
        or not isinstance(skipped, list)
        or len(episodes) > count
    ):
        raise ValueError("Invalid episode records")
    for i, row in enumerate(episodes):
        if (
            row.get("episode_index") != i
            or type(row.get("success")) is not bool
            or type(row.get("seed")) is not int
            or not isinstance(row.get("instruction"), str)
            or not row["instruction"].strip()
            or type(row.get("steps")) is not int
            or type(row.get("step_limit")) is not int
            or not 0 < row["steps"] <= row["step_limit"]
        ):
            raise ValueError("Invalid completed episode")
    for row in skipped:
        if type(row.get("seed")) is not int or row.get("reason") not in {
            "expert_failed",
            "unstable_expert",
            "unstable_reset",
            "cached_reset_error",
        }:
            raise ValueError("Invalid skipped seed")
    all_seeds = [row["seed"] for row in episodes] + [row["seed"] for row in skipped]
    next_seed = result.get("next_seed")
    if (
        type(next_seed) is not int
        or next_seed < start_seed
        or sorted(all_seeds) != list(range(start_seed, next_seed))
    ):
        raise ValueError("Resume seeds have gaps/duplicates or invalid next_seed")
    if [r["seed"] for r in episodes] != sorted(r["seed"] for r in episodes):
        raise ValueError("Completed seeds out of order")
    return result


def video_available(folder, outcome, quota):
    if quota < 0:
        return True
    return len(list(folder.glob(f"episode_*_{outcome}.mp4"))) < quota


def save_video(path, frames):
    if not frames:
        return
    temporary = path.with_name(path.stem + ".partial.mp4")
    command = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "320x240",
        "-r",
        "10",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(temporary),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for frame in frames:
            process.stdin.write(frame.tobytes())
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError("ffmpeg failed")
        temporary.replace(path)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        temporary.unlink(missing_ok=True)


def job_identity(args, task, condition, sim_identity, cases):
    return {
        "checkpoint": checkpoint_identity(args.pretrained_path),
        "simulator": sim_identity,
        "task": task,
        "condition": condition,
        "train_split": "demo_clean",
        "seed": args.seed,
        "episodes": args.episodes,
        "action_type": "qpos",
        "instruction_type": "unseen",
        "case_prefix_sha256": prefix_identity(cases, args.episodes),
        "expert_check": True,
        "protocol_version": PROTOCOL_VERSION,
        "rollout_protocol": "replan_obs_reset_backfill_v1",
    }


def case_location(args, task, condition, sim_identity):
    identity = cache_identity(sim_identity, args.seed, task, condition)
    return cache_path(args.seed_cache_dir, identity), identity


def validate_case_results(result, cases):
    by_seed = {case["seed"]: case for case in cases["entries"]}
    for row in result["episodes"]:
        case = by_seed.get(row["seed"])
        if case is None or row["instruction"] != case["instruction"]:
            raise ValueError("Resume episodes differ from cached cases")
    expected_skips = {row["seed"]: row["reason"] for row in cases["skipped_seeds"]}
    for row in result["skipped_seeds"]:
        if row["reason"] == "cached_reset_error":
            if row["seed"] not in by_seed:
                raise ValueError("Reset skip is not a cached case")
        elif expected_skips.get(row["seed"]) != row["reason"]:
            raise ValueError("Resume skips differ from cached cases")
    return result


def evaluate_job(args, task, condition, policy, upstream, sim_identity):
    folder = args.output_dir / OUTPUT_NAMES[condition] / task
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "metrics.json"
    with task_log_output(folder / "eval.log"):
        task_args = load_task_args(args.robotwin_root, upstream, task, condition)
        case_file, case_id = case_location(args, task, condition, sim_identity)
        print(f"Accepted-case cache: {case_file}")
        expert_env = None

        def check(seed, index):
            nonlocal expert_env
            if expert_env is None:
                expert_env = upstream.class_decorator(task)
            entry, reason = check_candidate(upstream, expert_env, task_args, seed, index)
            print(f"Expert seed {seed}: {reason or 'accepted'}", flush=True)
            return entry, reason

        cases = ensure_cache(case_file, case_id, args.episodes, args.max_seed_attempts, check)
        identity = job_identity(args, task, condition, sim_identity, cases)
        start_seed = 100000 * (1 + args.seed)
        result = {
            "identity": identity,
            "episodes": [],
            "skipped_seeds": [],
            "next_seed": start_seed,
        }
        if path.exists():
            result = validate_case_results(
                validate_result(json.loads(path.read_text()), identity, args.episodes, start_seed),
                cases,
            )
        if len(result["episodes"]) == args.episodes:
            print("Completed records validated; retaining episodes/videos")
            return
        env = expert_env if expert_env is not None else upstream.class_decorator(task)
        try:
            while len(result["episodes"]) < args.episodes:
                index = len(result["episodes"])
                eligible = [
                    c for c in cases["entries"] if c["seed"] >= result["next_seed"]
                ]
                if not eligible:
                    cases = ensure_cache(
                        case_file,
                        case_id,
                        len(cases["entries"]) + 1,
                        args.max_seed_attempts,
                        check,
                    )
                    eligible = [
                        c for c in cases["entries"] if c["seed"] >= result["next_seed"]
                    ]
                case = eligible[0]
                seed, instruction = case["seed"], case["instruction"]
                result["skipped_seeds"].extend(
                    r
                    for r in cases["skipped_seeds"]
                    if result["next_seed"] <= r["seed"] < seed
                )
                try:
                    setup_case(env, task_args, seed, case["episode_index"])
                except Exception as error:
                    result["skipped_seeds"].append({"seed": seed, "reason": "cached_reset_error", "error": repr(error)})
                    result["next_seed"] = seed + 1
                    atomic_json(path, result)
                    print(f"Cached seed {seed}: initialization failed, skipping: {error}", flush=True)
                    env.close_env()
                    continue
                initialize_task_state(env, task)
                env.set_instruction(instruction=instruction)
                capture = video_available(
                    folder, "success", args.max_success_videos
                ) or video_available(folder, "failure", args.max_failure_videos)
                row, frames = rollout(env, policy, instruction, capture)
                row.update(episode_index=index, seed=seed, instruction=instruction, video=None)
                result["episodes"].append(row)
                result["next_seed"] = seed + 1
                atomic_json(path, result)  # Persist metrics before close/video encoding.
                env.close_env(clear_cache=((index + 1) % task_args["clear_cache_freq"] == 0))
                outcome = "success" if row["success"] else "failure"
                quota = (
                    args.max_success_videos
                    if row["success"]
                    else args.max_failure_videos
                )
                if capture and video_available(folder, outcome, quota):
                    video = folder / f"episode_{index:04d}_{outcome}.mp4"
                    try:
                        save_video(video, frames)
                        row["video"] = video.name
                        atomic_json(path, result)
                    except Exception as error:
                        print(f"Video failed; metric retained: {error}", file=sys.stderr)
                print(f"{condition}/{task}: {index + 1}/{args.episodes}, success={row['success']}, seed={seed}")
        finally:
            env.close_env()


def summarize(args, sim_identity):
    (args.output_dir / "summary.json").unlink(missing_ok=True)
    groups = {}
    for condition in args.suites:
        rows = {}
        for task in args.tasks:
            path = args.output_dir / OUTPUT_NAMES[condition] / task / "metrics.json"
            case_file, case_id = case_location(args, task, condition, sim_identity)
            cases = read_cache(case_file, case_id, args.episodes)
            result = validate_result(
                json.loads(path.read_text()),
                job_identity(args, task, condition, sim_identity, cases),
                args.episodes,
                100000 * (1 + args.seed),
            )
            validate_case_results(result, cases)
            if len(result["episodes"]) != args.episodes:
                raise ValueError(f"Incomplete group: {condition}/{task}")
            successes = sum(row["success"] for row in result["episodes"])
            rows[task] = {"episodes": args.episodes, "successes": successes, "success_rate": successes / args.episodes}
        groups[condition] = {
            "tasks": rows,
            "success_rate": sum(r["success_rate"] for r in rows.values()) / len(rows),
        }
    summary = {
        "benchmark": "robotwin",
        "train_split": "demo_clean",
        "groups": groups,
        "selected_tasks": args.tasks,
        "selected_conditions": args.suites,
        "checkpoint": checkpoint_identity(args.pretrained_path),
        "simulator": sim_identity,
        "seed": args.seed,
        "instruction_type": "unseen",
        "protocol_version": PROTOCOL_VERSION,
        "aggregation": "equal task mean within each condition",
    }
    if set(groups) == set(CONDITIONS):
        summary["average"] = sum(g["success_rate"] for g in groups.values()) / 2
    atomic_json(args.output_dir / "summary.json", summary)
    return summary


def monitor_progress(args, sim_identity):
    """Display validated, completed episodes without loading a model or simulator."""
    from evaluation.metrics import LiveMetrics, task_mean_label

    stopped = threading.Event()
    previous = {
        sig: signal.signal(sig, lambda *_: stopped.set())
        for sig in (signal.SIGINT, signal.SIGTERM)
    }
    panel = LiveMetrics("robotwin")
    expected = {}

    def refresh():
        rows = []
        for task in TASKS:
            if task not in args.tasks:
                continue
            row = {
                "label": task,
                "done": 0,
                "total": args.episodes * len(args.suites),
                "rates": [None, None, None],
            }
            for condition in args.suites:
                try:
                    key = (task, condition)
                    if key not in expected:
                        path, identity = case_location(args, task, condition, sim_identity)
                        cases = read_cache(path, identity, args.episodes)
                        expected[key] = job_identity(args, task, condition, sim_identity, cases)
                    result = validate_result(
                        json.loads(
                            (
                                args.output_dir
                                / OUTPUT_NAMES[condition]
                                / task
                                / "metrics.json"
                            ).read_text()
                        ),
                        expected[key],
                        args.episodes,
                        100000 * (1 + args.seed),
                    )
                    episodes = result["episodes"]
                    row["done"] += len(episodes)
                    column = CONDITIONS.index(condition)
                    row["rates"][column] = (
                        sum(r["success"] for r in episodes) / len(episodes)
                        if episodes
                        else None
                    )
                except (OSError, ValueError, KeyError, TypeError, AttributeError):
                    # Pending or incompatible snapshots never contribute successes.
                    pass
            clean, randomized = row["rates"][:2]
            if clean is not None and randomized is not None:
                row["rates"][2] = (clean + randomized) / 2
            rows.append(row)
        panel.render(rows, [(task_mean_label(len(rows), len(TASKS)), rows)])

    try:
        while not stopped.is_set():
            refresh()
            stopped.wait(0.5)
    finally:
        refresh()
        panel.close()
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--pretrained-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument(
        "--suites",
        nargs="+",
        choices=("clean", "random"),
        default=["clean", "random"],
        help="Select evaluation suites; default: both",
    )
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--seed-cache-dir",
        type=Path,
        help="Shared across checkpoints; default: installed RoboTwin checkout/.vld_eval_seed_cache",
    )
    parser.add_argument("--max-seed-attempts", type=int, default=10000)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18083)
    parser.add_argument("--max-success-videos", type=int, default=2)
    parser.add_argument("--max-failure-videos", type=int, default=2)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--summarize-only", action="store_true")
    mode.add_argument("--progress-only", action="store_true")
    return parser


def parse_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    args.suites = [
        {"clean": "demo_clean", "random": "demo_randomized"}[suite]
        for suite in args.suites
    ]
    if (
        not (args.summarize_only or args.progress_only)
        and os.environ.get("PYTHONHASHSEED") != "0"
    ):
        parser.error("Start Python with PYTHONHASHSEED=0 (the shell launcher sets this)")
    if (
        args.episodes < 1
        or args.seed < 0
        or args.max_seed_attempts < args.episodes
        or not 0 <= args.shard_index < args.num_shards
        or args.max_success_videos < -1
        or args.max_failure_videos < -1
        or len(set(args.tasks)) != len(args.tasks)
        or len(set(args.suites)) != len(args.suites)
    ):
        parser.error("Invalid counts, shard, seed, quotas, or duplicate groups")
    args.robotwin_root = simulator_root()
    for name in ("pretrained_path", "output_dir"):
        setattr(args, name, getattr(args, name).resolve())
    args.seed_cache_dir = (args.seed_cache_dir or args.robotwin_root / ".vld_eval_seed_cache").resolve()
    return args


def main():
    args = parse_args()
    identity = simulator_identity(args.robotwin_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.progress_only:
        monitor_progress(args, identity)
        return
    if args.summarize_only:
        summarize(args, identity)
        return
    (args.output_dir / "summary.json").unlink(missing_ok=True)
    jobs = [(task, condition) for condition in args.suites for task in args.tasks]
    jobs = jobs[args.shard_index :: args.num_shards]
    if not jobs:
        return
    policy = RoboTwinPolicyClient(args.pretrained_path, args.host, args.port)
    try:
        upstream = load_simulator(args.robotwin_root)
        for task, condition in jobs:
            evaluate_job(args, task, condition, policy, upstream, identity)
    finally:
        policy.close()
    if args.num_shards == 1:
        summarize(args, identity)


if __name__ == "__main__":
    main()
