"""Simpler-Env eddb569 visual matching with VLA-JEPA's 120-step WidowX budget.

Each variant is a robot pose/URDF/orientation; each episode varies only the
object XY or the predefined episode ID. Quaternion order is SAPIEN wxyz.
No variant-aggregation protocol is implied by these visual-matching recipes.
"""

from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

# Upstream DictAction retains the literal "None" string for this URDF.
URDFS = (
    "None",
    "recolor_tabletop_visual_matching_1",
    "recolor_tabletop_visual_matching_2",
    "recolor_cabinet_visual_matching_1",
)
DRAWER_POSES = (
    (0.644, -0.179, -0.03, "open_drawer_a0"),
    (0.765, -0.182, -0.02, "open_drawer_a1"),
    (0.889, -0.203, -0.06, "open_drawer_a2"),
    (0.652, 0.009, 0.0, "open_drawer_b0"),
    (0.752, 0.009, 0.0, "open_drawer_b1"),
    (0.851, 0.035, 0.0, "open_drawer_b2"),
    (0.665, 0.224, 0.0, "open_drawer_c0"),
    (0.765, 0.222, -0.025, "open_drawer_c1"),
    (0.865, 0.222, -0.025, "open_drawer_c2"),
)
GOOGLE_SUITES = ("pick_coke_can", "move_near", "drawer", "put_in_drawer")
SUITES = ("google", "widowx", *GOOGLE_SUITES)
DEFAULT_SUITES = ("google", "widowx")


@dataclass(frozen=True)
class Variant:
    suite: str
    task: str
    name: str
    env_name: str
    scene_name: str
    overlay: str
    policy_setup: str = "google_robot"
    robot: str = "google_robot_static"
    robot_xy: tuple = (0.35, 0.20)
    yaw: float = 0.0
    control_freq: int = 3
    sim_freq: int = 513
    max_steps: int = 80
    raytracing: bool = False
    env_kwargs: dict = field(default_factory=dict)
    episodes: tuple = ()

    @property
    def key(self):
        return f"{self.task}/{self.name}"

    def metadata(self):
        return asdict(self)


def xy_episodes(xmin, xmax, nx, ymin, ymax, ny):
    return tuple(
        {"init_xy": [float(x), float(y)]}
        for x in np.linspace(xmin, xmax, nx)
        for y in np.linspace(ymin, ymax, ny)
    )


def id_episodes(count):
    return tuple({"episode_id": i} for i in range(count))


def variants(suites=DEFAULT_SUITES):
    if not suites or len(set(suites)) != len(suites) or set(suites) - set(SUITES):
        raise ValueError(f"Select unique suites from {SUITES}")
    suites = set(suites)
    if "google" in suites:
        suites.update(GOOGLE_SUITES)
    result = []
    if "widowx" in suites:
        for task, env in (
            ("stack_green_cube", "StackGreenCubeOnYellowCubeBakedTexInScene-v0"),
            ("put_carrot", "PutCarrotOnPlateInScene-v0"),
            ("put_spoon", "PutSpoonOnTableClothInScene-v0"),
            ("put_eggplant", "PutEggplantInBasketScene-v0"),
        ):
            sink = task == "put_eggplant"
            result.append(
                Variant(
                    "widowx",
                    task,
                    "default",
                    env,
                    "bridge_table_1_v2" if sink else "bridge_table_1_v1",
                    "bridge_sink" if sink else "bridge_real_eval_1",
                    policy_setup="widowx_bridge",
                    robot="widowx_sink_camera_setup" if sink else "widowx",
                    robot_xy=(0.127, 0.06) if sink else (0.147, 0.028),
                    control_freq=5,
                    sim_freq=500,
                    max_steps=120,
                    episodes=id_episodes(24),
                )
            )
    for index, urdf in enumerate(URDFS):
        if "pick_coke_can" in suites:
            for orientation in ("lr_switch", "upright", "laid_vertically"):
                result.append(
                    Variant(
                        "pick_coke_can",
                        "pick_coke_can",
                        f"urdf{index}_{orientation}",
                        "GraspSingleOpenedCokeCanInScene-v0",
                        "google_pick_coke_can_1_v4",
                        "google_coke_can_real_eval_1",
                        env_kwargs={orientation: True, "urdf_version": urdf},
                        episodes=xy_episodes(-0.35, -0.12, 5, -0.02, 0.42, 5),
                    )
                )
        if "move_near" in suites:
            result.append(
                Variant(
                    "move_near",
                    "move_near",
                    f"urdf{index}",
                    "MoveNearGoogleBakedTexInScene-v0",
                    "google_pick_coke_can_1_v4",
                    "google_move_near_real_eval_1",
                    robot_xy=(0.35, 0.21),
                    yaw=-0.09,
                    env_kwargs={"urdf_version": urdf},
                    episodes=id_episodes(60),
                )
            )
        kwargs = {
            "station_name": "mk_station_recolor",
            "light_mode": "simple",
            "disable_bad_material": True,
            "urdf_version": urdf,
        }
        if "drawer" in suites:
            for verb in ("Open", "Close"):
                for level in ("Top", "Middle", "Bottom"):
                    task = f"{verb.lower()}_{level.lower()}_drawer"
                    for pose, (x, y, yaw, overlay) in enumerate(DRAWER_POSES):
                        result.append(
                            Variant(
                                "drawer",
                                task,
                                f"urdf{index}_pose{pose}",
                                f"{verb}{level}DrawerCustomInScene-v0",
                                "dummy_drawer",
                                overlay,
                                robot_xy=(x, y),
                                yaw=yaw,
                                max_steps=113,
                                raytracing=True,
                                env_kwargs=kwargs.copy(),
                                episodes=xy_episodes(0, 0, 1, 0, 0, 1),
                            )
                        )
        if "put_in_drawer" in suites:
            for pose in (0, 3, 6):
                x, y, yaw, overlay = DRAWER_POSES[pose]
                result.append(
                    Variant(
                        "put_in_drawer",
                        "put_in_drawer",
                        f"urdf{index}_pose{pose}",
                        "PlaceIntoClosedTopDrawerCustomInScene-v0",
                        "dummy_drawer",
                        overlay,
                        robot_xy=(x, y),
                        yaw=yaw,
                        max_steps=200,
                        raytracing=True,
                        env_kwargs={**kwargs, "model_ids": "baked_apple_v2"},
                        episodes=xy_episodes(-0.08, -0.02, 3, -0.02, 0.08, 3),
                    )
                )
    return result


def overlay_path(root, variant):
    return Path(root) / "ManiSkill2_real2sim/data/real_inpainting" / f"{variant.overlay}.png"


def assign_tasks(recipes, num_workers):
    """Assign whole tasks by descending control-step budget, with stable ties.

    Each worker derives the same assignment without shared scheduling state.
    Episode counts and time limits are protocol-owned, independent of outcomes.
    """
    if num_workers < 1:
        raise ValueError("num_workers must be positive")
    costs = {}
    for variant in recipes:
        costs[variant.task] = costs.get(variant.task, 0) + (len(variant.episodes) * variant.max_steps)
    assignments = [[] for _ in range(num_workers)]
    loads = [0] * num_workers
    for task in sorted(costs, key=lambda task: -costs[task]):
        worker = min(range(num_workers), key=lambda worker: loads[worker])
        assignments[worker].append(task)
        loads[worker] += costs[task]
    return assignments
