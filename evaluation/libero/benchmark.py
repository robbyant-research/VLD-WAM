"""Use official LIBERO/Plus tasks and simulators without editing their sources.

Plus categories select the published JSON inventory in its original order.
Initial-state filename rules follow sylvestf/LIBERO-plus; only deserialization
is adapted for PyTorch 2.6. Controllers, rewards and corruption recipes stay upstream.
"""

from dataclasses import dataclass
import hashlib
import inspect
import json
import os
from pathlib import Path
import re

from evaluation.utils import atomic_json, package_directory, source_identity

CATEGORIES = (
    "Camera Viewpoints", "Robot Initial States", "Language Instructions",
    "Light Conditions", "Background Textures", "Sensor Noise", "Objects Layout",
)
ENV_WRAPPER_SHA256 = {
    "LIBERO": "a782fb76c9792268d28979474fe72849e1e98ada49c8e997a65359a8d6b6acd0",
    "LIBERO-Plus": "e91d7b7b35cc3ad2b073606c99860def6b3ac43b66eba00ef0ddb6bfd8f39c3c",
}


def configure_paths():
    """Configure the installed checkout before upstream's first-import prompt."""
    package = package_directory("libero.libero")
    key = hashlib.sha256(str(package.parent.parent).encode()).hexdigest()[:12]
    directory = Path("results/.libero") / key
    os.environ["LIBERO_CONFIG_PATH"] = str(directory.resolve())
    datasets = directory / "datasets"
    datasets.mkdir(parents=True, exist_ok=True)  # Upstream checks every config path, even during evaluation.
    # JSON is valid YAML. Config lives with our results, never in the checkout.
    atomic_json(directory / "config.yaml", {
        "benchmark_root": str(package),
        "bddl_files": str(package / "bddl_files"),
        "init_states": str(package / "init_files"),
        "datasets": str(datasets.resolve()),
        "assets": str(package / "assets"),
    })
    return package


@dataclass
class PlusSuite:
    tasks: list

    @property
    def n_tasks(self):
        return len(self.tasks)

    def get_task(self, index):
        return self.tasks[index]


def category_tasks(task_maps, classification, category):
    if category not in CATEGORIES:
        raise ValueError(f"Unknown LIBERO-Plus category: {category}")
    selected = []
    for suite, rows in classification.items():
        tasks = list(task_maps[suite].values())
        if len(rows) != len(tasks):
            raise ValueError(f"LIBERO-Plus inventory differs for {suite}")
        for index, row in enumerate(rows):
            if row["id"] != index + 1 or row["name"] != tasks[index].name:
                raise ValueError(f"LIBERO-Plus task ID/name differs: {suite}/{index + 1}")
            if row["category"] == category:
                selected.append(tasks[index])
    if not selected:
        raise ValueError(f"No LIBERO-Plus cases for {category}")
    return selected


def get_task_suite(name, category=None):
    package = configure_paths()
    plus = name == "libero_mix"
    if (package / "benchmark/task_classification.json").is_file() != plus:
        raise ValueError("Activate the matching LIBERO or LIBERO-Plus simulator environment")
    if name == "libero_mix":
        # Upstream benchmark imports envs, so adapt before its first import.
        from evaluation.libero.sensor_noise import accelerate

        accelerate()
    from libero.libero import benchmark

    if name != "libero_mix":
        return benchmark.get_benchmark_dict()[name]()
    classification = Path(benchmark.__file__).with_name("task_classification.json")
    return PlusSuite(category_tasks(benchmark.task_maps, json.loads(classification.read_text()), category))


def initial_state_path(task, root, *, plus=False):
    name = task.init_states_file
    folder = Path(root) / task.problem_folder
    if plus:
        if "_language_" in name:
            name = name.split("_language_")[0] + ".pruned_init"
        elif "_view_" in name:
            name = name.split("_view_")[0] + ".pruned_init"
        elif "_add_" in name or "_level" in name:
            folder = Path(root) / "libero_newobj" / task.problem_folder
        elif "_light_" in name:
            name = name.split("_light_")[0] + ".pruned_init"
        else:
            name = re.sub(r"_(?:table|tb)_\d+", "", name)
    return folder / name


def load_initial_states(task, *, plus=False):
    import torch
    from libero.libero import get_libero_path

    path = initial_state_path(task, get_libero_path("init_states"), plus=plus)
    options = {"weights_only": False} if "weights_only" in inspect.signature(torch.load).parameters else {}
    states = torch.load(str(path), **options)
    if plus and ("_add_" in task.init_states_file or "_level" in task.init_states_file):
        states = states.reshape(1, -1)
    return states


def simulator_identity(expected=None):
    configure_paths()
    import libero.libero

    root = Path(libero.libero.__file__).parent
    name = "LIBERO-Plus" if (root / "benchmark/task_classification.json").is_file() else "LIBERO"
    if expected is not None and expected != name.lower().replace("-", "_"):
        raise ValueError(f"This interpreter has {name}; activate the simulator environment for {expected}")
    wrapper = hashlib.sha256((root / "envs/env_wrapper.py").read_bytes()).hexdigest()
    if wrapper != ENV_WRAPPER_SHA256[name]:
        raise ValueError(f"{name} env_wrapper.py differs from the pinned upstream source. Install the official checkout linked in README.md.")
    identity = source_identity(root, ["."], ("numpy", "torch", "mujoco", "robosuite", "scipy", "scikit-image", "numba", "llvmlite"))
    if name == "LIBERO-Plus":
        from evaluation.libero import sensor_noise

        identity["motion_blur_reference"] = sensor_noise.MOTION_REFERENCE
        identity["sensor_adapter_sha256"] = hashlib.sha256(Path(sensor_noise.__file__).read_bytes()).hexdigest()
    return identity
