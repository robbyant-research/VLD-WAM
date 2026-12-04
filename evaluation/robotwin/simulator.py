"""Adapter for the bf44be51 RoboTwin layout, loaded in the simulator process."""

from __future__ import annotations

from copy import deepcopy
import hashlib
from importlib.metadata import version
import importlib.util
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile

import numpy as np
import yaml

from evaluation.metrics import ROBOTWIN_CONDITIONS as CONDITIONS
from evaluation.robotwin.seed_cache import DESCRIPTION_COUNT
from evaluation.utils import package_directory


ROBOTWIN_COMMIT = "bf44be51cf5717a5595ce59447f2cf5263d2aa95"
ASSET_REVISION = "3dc3b798668feb99ac61cc9086d84cbcc3d79186"
ASSETS = ("background_texture", "embodiments", "objects")


def configure_assets(root):
    root = Path(root).resolve()
    for name in ASSETS:
        directory = root / "assets" / name
        marker = directory.parent / f".{name}-{ASSET_REVISION}.complete"
        if not directory.is_dir() or not marker.is_file() or marker.read_text().strip() != ASSET_REVISION:
            raise FileNotFoundError("Extract assets/robotwin.tar.gz as described in README.md")
    robot = root / "assets/embodiments/aloha-agilex"
    for side in ("left", "right"):
        template = robot / f"curobo_{side}_tmp.yml"
        # Same substitution as upstream update_embodiment_config_path.py.
        content = template.read_text().replace("${ASSETS_PATH}", str(root)).replace("$ASSETS_PATH", str(root))
        destination = robot / f"curobo_{side}.yml"
        if destination.is_file() and destination.read_text() == content:
            continue
        # Workers can start together; readers must never see a partial config.
        fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", dir=robot)
        try:
            with os.fdopen(fd, "w") as stream:
                stream.write(content)
            os.replace(temporary, destination)
        finally:
            Path(temporary).unlink(missing_ok=True)


def simulator_root():
    # setup_simulator.sh installs this dependency editably inside the checkout.
    package = package_directory("curobo")
    root = package.parent.parent.parent.parent
    if package != root / "envs/curobo/src/curobo" or not all(
        (root / name).is_file() for name in ("script/eval_policy.py", "task_config/demo_clean.yml")
    ):
        raise ValueError("Run evaluation/robotwin/setup_simulator.sh: cuRobo must be installed editably from RoboTwin/envs/curobo")
    return root


def simulator_identity(root):
    commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if commit != ROBOTWIN_COMMIT:
        raise ValueError(f"RoboTwin must be pinned to {ROBOTWIN_COMMIT}; got {commit}")
    modified = subprocess.check_output(
        [
            "git",
            "-C",
            str(root),
            "diff",
            "HEAD",
            "--",
            "envs",
            "task_config",
            "description",
            "script",
        ],
        text=True,
    )
    if modified:
        raise ValueError("Tracked simulator/config files differ from the pinned version")
    configure_assets(root)
    hashes = {}
    for name in (
        *CONDITIONS,
        "_eval_step_limit",
        "_camera_config",
        "_embodiment_config",
    ):
        path = root / "task_config" / (name + ".yml")
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    # Generated robot/planner configuration can change without changing asset markers.
    robot_root = root / "assets/embodiments/aloha-agilex"
    robot_hashes = {}
    for path in sorted(robot_root.rglob("*")):
        if path.is_file() and path.suffix in {".yml", ".yaml", ".urdf", ".srdf"}:
            content = path.read_text().replace(str(root), "<ROBOTWIN_ROOT>")
            robot_hashes[str(path.relative_to(robot_root))] = hashlib.sha256(content.encode()).hexdigest()
    if not robot_hashes:
        raise ValueError("Missing Aloha-AgileX embodiment configuration")
    dependencies = {
        name: version(name)
        for name in (
            "numpy",
            "torch",
            "sapien",
            "mplib",
            "warp-lang",
            "scipy",
            "toppra",
        )
    }
    curobo_commit = subprocess.check_output(
        ["git", "-C", str(root / "envs/curobo"), "rev-parse", "HEAD"], text=True
    ).strip()
    return {
        "commit": commit,
        "config_sha256": hashes,
        "asset_revision": ASSET_REVISION,
        "embodiment_sha256": robot_hashes,
        "dependencies": dependencies,
        "python": list(sys.version_info[:3]),
        "curobo_commit": curobo_commit,
    }


def load_simulator(root):
    os.chdir(root)
    for path in (root, root / "script", root / "description/utils"):
        sys.path.insert(0, str(path))
    import torch

    torch.cuda.init()  # CUDA before SAPIEN's Vulkan context.
    spec = importlib.util.spec_from_file_location("robotwin_eval", root / "script/eval_policy.py")
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    return upstream


def load_task_args(root, upstream, task, condition):
    """Mirror upstream main's Aloha-only setup without loading a policy model."""
    with (root / "task_config" / (condition + ".yml")).open() as stream:
        args = yaml.safe_load(stream)
    if args["embodiment"] != ["aloha-agilex"]:
        raise ValueError("Expected Aloha-AgileX")
    with (root / "task_config/_embodiment_config.yml").open() as stream:
        embodiments = yaml.safe_load(stream)
    robot_file = embodiments["aloha-agilex"]["file_path"]
    if not robot_file:
        raise ValueError("Missing Aloha-AgileX assets; follow the setup in README.md")
    camera = upstream.get_camera_config(args["camera"]["head_camera_type"])
    robot_config = upstream.get_embodiment_config(robot_file)
    args.update(
        task_name=task,
        task_config=condition,
        policy_name="VLD_WAM",
        ckpt_setting="default",
        left_robot_file=robot_file,
        right_robot_file=robot_file,
        dual_arm_embodied=True,
        left_embodiment_config=robot_config,
        right_embodiment_config=deepcopy(robot_config),
        head_camera_h=camera["h"],
        head_camera_w=camera["w"],
        eval_mode=True,
        eval_video_log=False,
        render_freq=0,
        collect_data=False,
        save_data=False,
    )
    args.pop("eval_video_save_dir", None)
    return args


def setup_case(env, task_args, seed, index):
    # The pinned environment seeds NumPy/Torch but leaves random.seed commented
    # out. Seed Python explicitly so build/reuse and process history agree.
    random.seed(seed)
    env.setup_demo(now_ep_num=index, seed=seed, is_test=True, **deepcopy(task_args))


def choose_instruction(upstream, task, episode_info):
    """Use the old native generator + NumPy choice, always the unseen pool.

    Fixed 100-description budget matches the full benchmark and keeps cached
    prefixes stable when a smoke evaluation is extended to more episodes.
    Called only when constructing a new cached case; evaluation reuses its text.
    """
    descriptions = upstream.generate_episode_descriptions(task, [episode_info], DESCRIPTION_COUNT)
    candidates = descriptions[0]["unseen"]
    if not candidates or any(
        not isinstance(x, str) or not x.strip() for x in candidates
    ):
        raise ValueError("Missing unseen instruction templates")
    return str(np.random.choice(candidates))


def initialize_task_state(env, task):
    """Initialize success-check fields otherwise assigned only by the expert.

    The three task definitions at the pinned revision derive these from the
    initial scene. Never transfer expert final poses or simulator objects.
    """
    if task not in ("open_laptop", "place_object_scale", "put_object_cabinet"):
        return
    module = sys.modules[type(env).__module__]
    if task == "open_laptop":
        product = module.get_face_prod(env.laptop.get_pose().q, [1, 0, 0], [1, 0, 0])
        arm = "left" if product > 0 else "right"
    else:
        position = env.object.get_pose().p
        arm = "right" if position[0] > 0 else "left"
        if task == "put_object_cabinet":
            env.origin_z = position[2]
    env.arm_tag = module.ArmTag(arm)


def check_candidate(upstream, env, task_args, seed, index):
    """Check expert feasibility and a fresh policy reset; no model inference."""
    task = task_args["task_name"]
    try:
        try:
            setup_case(env, task_args, seed, index)
            info = env.play_once()
        except upstream.UnStableError:
            return None, "unstable_expert"
        except Exception as error:
            # Upstream skips any setup/play_once exception during expert screening.
            print(f"Expert seed {seed}: {type(error).__name__}: {error}", flush=True)
            return None, "expert_failed"
        if not (env.plan_success and env.check_success()):
            return None, "expert_failed"
        episode_info = deepcopy(info["info"])
    finally:
        env.close_env()
    # Explicit initialization below also applies to fresh cache-only evaluators.
    try:
        try:
            setup_case(env, task_args, seed, index)
        except upstream.UnStableError:
            return None, "unstable_reset"
        initialize_task_state(env, task)
        instruction = choose_instruction(upstream, task, episode_info)
        return {"instruction": instruction, "episode_info": episode_info}, None
    finally:
        env.close_env()
