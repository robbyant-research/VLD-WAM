"""Shared evaluation metrics, table formatting and read-only live panels."""

import json
import shutil
import sys
import time
from pathlib import Path

BENCHMARK_NAMES = {
    "libero": "LIBERO",
    "libero_plus": "LIBERO-Plus",
    "robocasa": "RoboCasa-GR1",
    "simpler": "Simpler-Env",
    "robotwin": "RoboTwin 2.0",
}
COLUMNS = {
    "libero": ("Success",),
    "libero_plus": ("Success",),
    "robocasa": ("Any-step", "Chunk-end (extra)"),
    "simpler": ("Final-step", "Any-step (extra)"),
    "robotwin": ("C2C", "C2R", "Average"),
}

BENCHMARK_SUBTASKS = {
    "libero": [
        "libero_spatial",
        "libero_object",
        "libero_goal",
        "libero_10",
    ],
    "libero_plus": [
        "Camera_Viewpoints",
        "Robot_Initial_States",
        "Language_Instructions",
        "Light_Conditions",
        "Background_Textures",
        "Sensor_Noise",
        "Objects_Layout",
    ],
}

SIMPLER_GROUPS = {
    "Google Robot": {
        "Pick": ("pick_coke_can",),
        "Move": ("move_near",),
        "Drawer": tuple(
            f"{verb}_{level}_drawer"
            for verb in ("open", "close")
            for level in ("top", "middle", "bottom")
        ),
        "Place": ("put_in_drawer",),
    },
    "WidowX Robot": {
        "Spoon": ("put_spoon",),
        "Carrot": ("put_carrot",),
        "Block": ("stack_green_cube",),
        "Eggplant": ("put_eggplant",),
    },
}

ROBOTWIN_CONDITIONS = ("demo_clean", "demo_randomized")

ROBOTWIN_TASKS = (
    "adjust_bottle",
    "beat_block_hammer",
    "blocks_ranking_rgb",
    "blocks_ranking_size",
    "click_alarmclock",
    "click_bell",
    "dump_bin_bigbin",
    "grab_roller",
    "handover_block",
    "handover_mic",
    "hanging_mug",
    "lift_pot",
    "move_can_pot",
    "move_pillbottle_pad",
    "move_playingcard_away",
    "move_stapler_pad",
    "open_laptop",
    "open_microwave",
    "pick_diverse_bottles",
    "pick_dual_bottles",
    "place_a2b_left",
    "place_a2b_right",
    "place_bread_basket",
    "place_bread_skillet",
    "place_burger_fries",
    "place_can_basket",
    "place_cans_plasticbox",
    "place_container_plate",
    "place_dual_shoes",
    "place_empty_cup",
    "place_fan",
    "place_mouse_pad",
    "place_object_basket",
    "place_object_scale",
    "place_object_stand",
    "place_phone_stand",
    "place_shoe",
    "press_stapler",
    "put_bottles_dustbin",
    "put_object_cabinet",
    "rotate_qrcode",
    "scan_object",
    "shake_bottle",
    "shake_bottle_horizontally",
    "stack_blocks_three",
    "stack_blocks_two",
    "stack_bowls_three",
    "stack_bowls_two",
    "stamp_seal",
    "turn_switch",
)


def mean_rates(rows, episode_weighted=False):
    """Default to equal rows; episode weighting pools only completed episodes."""
    if not rows:
        return []
    if episode_weighted:
        completed = [row for row in rows if row["done"]]
        count = sum(row["done"] for row in completed)
        return [
            sum(row["rates"][i] * row["done"] for row in completed) / count
            if count and all(row["rates"][i] is not None for row in completed)
            else None
            for i in range(len(rows[0]["rates"]))
        ]
    return [
        sum(row["rates"][i] for row in rows) / len(rows)
        if all(row["rates"][i] is not None for row in rows)
        else None
        for i in range(len(rows[0]["rates"]))
    ]


def aggregate_row(label, rows, episode_weighted=False):
    return {
        "label": label,
        "done": sum(row["done"] for row in rows),
        "total": sum(row["total"] for row in rows),
        "rates": mean_rates(rows, episode_weighted),
    }


def libero_mean_label(benchmark, count):
    label = "Episode mean" if benchmark == "libero_plus" else "Suite mean"
    return label if count == len(BENCHMARK_SUBTASKS[benchmark]) else label + " (selected)"


def task_mean_label(count, total):
    return "Task mean" if count == total else "Task mean (selected)"


def simpler_rows(tasks):
    """Equal task/URDF means feed the four families of each embodiment."""
    rows, averages = [], []
    for embodiment, groups in SIMPLER_GROUPS.items():
        selected = []
        for label, names in groups.items():
            if not any(name in tasks for name in names):
                continue
            members = [
                tasks.get(name, {"done": 0, "total": 0, "rates": [None, None]})
                for name in names
            ]
            selected.append(aggregate_row(f"{embodiment} / {label}", members))
        if selected:
            rows.extend(selected)
            label = f"{embodiment} mean"
            if len(selected) != len(groups):
                label += " (selected)"
            averages.append((label, selected))
    return rows, averages


def table_lines(benchmark, rows, averages=(), *, width=None, row_limit=None):
    """The same episode counts and percentage columns for live and final output."""
    columns = COLUMNS[benchmark]
    footer = [
        aggregate_row(label, selected, episode_weighted=benchmark == "libero_plus")
        for label, selected in averages
    ]
    names = ["Task / group"] + [row["label"] for row in rows + footer]
    name_width = max(map(len, names))
    metric_width = max(10, max(map(len, columns)))
    count_width = max([8] + [len(f"{row['done']}/{row['total']}") for row in rows + footer])
    if width is not None:
        available = width - count_width - (metric_width + 2) * len(columns) - 2
        name_width = min(name_width, max(8, available))

    def line(label, count, values):
        if len(label) > name_width:
            label = label[:name_width - 1] + "~"
        return "  ".join(
            [f"{label:<{name_width}}", f"{count:>{count_width}}"]
            + [f"{value:>{metric_width}}" for value in values]
        )

    def record(row):
        rates = row["rates"] or [None] * len(columns)
        count = f"{row['done']}/{row['total']}" if row["total"] else "N/A"
        values = ["N/A" if rate is None else f"{100 * rate:.2f}" for rate in rates]
        return line(row["label"], count, values)

    heading = line("Task / group", "Episodes", columns)
    separator = "-" * len(heading)
    body = [record(row) for row in rows]
    if row_limit is not None and len(body) > row_limit:
        visible = max(0, row_limit - 1)
        message = f"... {len(body) - visible} rows hidden; see report_metrics.py"
        body = body[:visible] + ([message] if row_limit else [])
    lines = [heading, separator] + body
    return lines + ([separator] + [record(row) for row in footer] if footer else [])


def snapshot(output, groups, metrics):
    """Pool expected episodes within each display row; ignore unrelated resume keys.

    groups is [(label, {output_folder: expected_episode_keys})]. Rates use only
    completed records with all requested boolean metrics, never pending episodes.
    """
    records = {}
    rows = []
    for label, tasks in groups:
        done = total = 0
        successes = [0] * len(metrics)
        for task, keys in tasks.items():
            if task not in records:
                try:
                    records[task] = json.loads(
                        (Path(output) / task / "episodes.json").read_text()
                    )["episodes"]
                    if not isinstance(records[task], dict):
                        records[task] = {}
                except (OSError, json.JSONDecodeError, KeyError, TypeError):
                    records[task] = {}
            total += len(keys)
            for key in keys:
                record = records[task].get(key)
                if not isinstance(record, dict) or any(
                    type(record.get(metric)) is not bool for metric in metrics
                ):
                    continue
                done += 1
                for i, metric in enumerate(metrics):
                    successes[i] += int(record[metric])
        rows.append(
            {
                "label": label,
                "done": done,
                "total": total,
                "rates": [count / done if done else None for count in successes],
            }
        )
    return rows


class LiveMetrics:
    """One persistent TTY block; redirected logs print only changed snapshots."""

    def __init__(self, benchmark, stream=None):
        self.benchmark = benchmark
        self.description = BENCHMARK_NAMES[benchmark]
        self.stream = stream if stream is not None else sys.stderr
        self.tty = self.stream.isatty()
        self.started = time.monotonic()
        self.initial_done = None
        self.height = 0
        self.previous = None

    def render(self, rows, averages=()):
        from tqdm import tqdm

        signature = repr((rows, averages))
        if not self.tty and signature == self.previous:
            return
        self.previous = signature
        width, height = shutil.get_terminal_size((100, 40))
        done = sum(row["done"] for row in rows)
        total = sum(row["total"] for row in rows)
        if self.initial_done is None:
            self.initial_done = done
        elapsed = time.monotonic() - self.started
        rate = max(0, done - self.initial_done) / elapsed if elapsed else 0
        lines = [
            tqdm.format_meter(
                done, total, elapsed, rate=rate,
                prefix=self.description, ncols=width, unit="ep",
            ),
            "Success rate (%); live / provisional, completed episodes only; N/A = no data",
        ]
        # Reserve the header, summary rows and a margin below the persistent block.
        capacity = max(0, height - len(lines) - 2 - len(averages) - bool(averages) - 2)
        lines += table_lines(
            self.benchmark, rows, averages,
            width=width if self.tty else None,
            row_limit=capacity if self.tty else None,
        )
        if self.tty:
            prefix = f"\x1b[{self.height}A" if self.height else ""
            count = max(self.height, len(lines))
            self.stream.write(
                prefix + "".join(
                    "\r\x1b[2K" + (lines[i][:width - 1] if i < len(lines) else "") + "\n"
                    for i in range(count)
                )
            )
            self.height = count
        else:
            self.stream.write("\n".join(lines) + "\n")
        self.stream.flush()

    def close(self):
        self.stream.flush()
