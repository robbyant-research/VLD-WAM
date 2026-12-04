"""Reprint completed benchmark metrics from a run or benchmark result directory."""

import argparse
import json
import math
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.metrics import (
    BENCHMARK_NAMES,
    BENCHMARK_SUBTASKS,
    ROBOTWIN_CONDITIONS,
    ROBOTWIN_TASKS,
    SIMPLER_GROUPS,
    libero_mean_label,
    simpler_rows,
    table_lines,
    task_mean_label,
)
from training.dataloader.lerobot.mixtures import ROBOCASA_GR1_TASKS


def check_rate(value, expected):
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or not math.isclose(value, expected, rel_tol=1e-9, abs_tol=1e-12)
    ):
        raise ValueError("success rate differs from aggregation counts")


def checked_row(label, value, metrics):
    episodes = value["episodes"]
    counts = [value[count] for count, _ in metrics]
    if (
        type(episodes) is not int
        or episodes <= 0
        or any(type(count) is not int or not 0 <= count <= episodes for count in counts)
    ):
        raise ValueError(f"Invalid episode/success counts: {label}")
    rates = [count / episodes for count in counts]
    for (_, key), rate in zip(metrics, rates):
        check_rate(value[key], rate)
    return {"label": label, "done": episodes, "total": episodes, "rates": rates}


def simpler_counts(row):
    episodes, successes = row["episodes"], row["successes"]
    any_successes = row["any_step_successes"]
    if (
        type(episodes) is not int
        or episodes <= 0
        or type(successes) is not int
        or not 0 <= successes <= episodes
        or type(any_successes) is not int
        or not successes <= any_successes <= episodes
    ):
        raise ValueError("invalid episode/success counts")
    expected_rates = (successes / episodes, any_successes / episodes)
    if "variant_groups" in row:
        groups = row["variant_groups"]
        if not isinstance(groups, dict) or not groups:
            raise ValueError("invalid variant groups")
        totals = [0, 0, 0]
        rates = []
        for group in groups.values():
            n, s, a = group["episodes"], group["successes"], group["any_step_successes"]
            if (
                any(type(v) is not int for v in (n, s, a))
                or not 0 <= s <= a <= n
                or n <= 0
            ):
                raise ValueError("invalid variant group counts")
            totals = [x + y for x, y in zip(totals, (n, s, a))]
            rates.append((s / n, a / n))
        if totals != [episodes, successes, any_successes]:
            raise ValueError("variant group counts differ from task totals")
        expected_rates = tuple(sum(r[i] for r in rates) / len(rates) for i in (0, 1))
    for key, expected in zip(("success_rate", "any_step_success_rate"), expected_rates):
        rate = row.get(key)
        if (
            type(rate) not in (int, float)
            or not math.isfinite(rate)
            or not math.isclose(rate, expected, rel_tol=1e-9, abs_tol=1e-12)
        ):
            raise ValueError(f"{key} differs from aggregation counts")
    return episodes, successes, any_successes


def report_libero(summary, benchmark):
    groups = summary["groups"]
    if (
        summary.get("complete") is not True
        or summary.get("benchmark") != benchmark
        or not isinstance(groups, dict)
        or not groups
        or set(groups) - set(BENCHMARK_SUBTASKS[benchmark])
    ):
        raise ValueError("not a complete selected benchmark summary")
    rows = [
        checked_row(name, groups[name], (("successes", "success_rate"),))
        for name in BENCHMARK_SUBTASKS[benchmark]
        if name in groups
    ]
    return rows, [(libero_mean_label(benchmark, len(rows)), rows)]


def report_simpler(summary):
    tasks = summary["tasks"]
    expected = {
        task for groups in SIMPLER_GROUPS.values()
        for names in groups.values() for task in names
    }
    if not isinstance(tasks, dict) or not tasks or set(tasks) - expected:
        raise ValueError("unexpected or empty Simpler task selection")
    rows = {}
    for name, task in tasks.items():
        episodes, _, _ = simpler_counts(task)
        rows[name] = {
            "label": name,
            "done": episodes,
            "total": episodes,
            "rates": [task["success_rate"], task["any_step_success_rate"]],
        }
    return simpler_rows(rows)


def report_robocasa(summary):
    tasks = summary["tasks"]
    if not isinstance(tasks, dict) or not tasks or set(tasks) - set(ROBOCASA_GR1_TASKS):
        raise ValueError("unexpected or empty RoboCasa-GR1 task selection")
    rows = []
    for name in ROBOCASA_GR1_TASKS:
        if name not in tasks:
            continue
        row = checked_row(
            name, tasks[name],
            (("success", "success_rate"), ("chunk_end_success", "chunk_end_success_rate")),
        )
        if row["rates"][1] > row["rates"][0]:
            raise ValueError(f"Chunk-end successes exceed any-step successes: {name}")
        rows.append(row)
    averages = [
        (label, selected)
        for label, names in (
            ("Articulated mean", ROBOCASA_GR1_TASKS[:6]),
            ("Pick-place mean", ROBOCASA_GR1_TASKS[6:]),
        )
        if (selected := [row for row in rows if row["label"] in names])
    ]
    averages.append((task_mean_label(len(rows), len(ROBOCASA_GR1_TASKS)), rows))
    return rows, averages


def report_robotwin(summary):
    names = summary["selected_tasks"]
    conditions = summary["selected_conditions"]
    groups = summary["groups"]
    if (
        not isinstance(names, list)
        or not names
        or len(set(names)) != len(names)
        or set(names) - set(ROBOTWIN_TASKS)
        or not isinstance(conditions, list)
        or not conditions
        or len(set(conditions)) != len(conditions)
        or set(conditions) - set(ROBOTWIN_CONDITIONS)
        or set(groups) != set(conditions)
    ):
        raise ValueError("Invalid RoboTwin summary selection")
    validated = {}
    for condition in conditions:
        group = groups[condition]
        if set(group["tasks"]) != set(names):
            raise ValueError("Incomplete RoboTwin task group")
        validated[condition] = {
            name: checked_row(name, group["tasks"][name], (("successes", "success_rate"),))
            for name in names
        }
        check_rate(
            group["success_rate"],
            sum(row["rates"][0] for row in validated[condition].values()) / len(names),
        )
    rows = []
    for name in ROBOTWIN_TASKS:
        if name not in names:
            continue
        members = [validated[condition][name] for condition in conditions]
        rates = [
            validated[condition][name]["rates"][0] if condition in validated else None
            for condition in ROBOTWIN_CONDITIONS
        ]
        rates.append(sum(rates) / 2 if all(rate is not None for rate in rates) else None)
        episodes = sum(row["done"] for row in members)
        rows.append({"label": name, "done": episodes, "total": episodes, "rates": rates})
    if set(conditions) == set(ROBOTWIN_CONDITIONS):
        check_rate(summary["average"], sum(row["rates"][2] for row in rows) / len(rows))
    return rows, [(task_mean_label(len(rows), len(ROBOTWIN_TASKS)), rows)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "results_dir", type=Path,
        help="Run result directory, e.g. results/my_run; a benchmark directory also works",
    )
    args = parser.parse_args(argv)
    root = args.results_dir
    if not root.is_dir():
        parser.error(f"Directory does not exist: {root}")
    directories = [root / name for name in BENCHMARK_NAMES if (root / name).is_dir()]
    if not directories and root.name in BENCHMARK_NAMES:
        directories = [root]
    if not directories:
        parser.error(f"No benchmark result directories found in {root}")
    failed = False
    for directory in directories:
        benchmark = directory.name
        print(f"\nBenchmark: {BENCHMARK_NAMES[benchmark]}")
        try:
            summary = json.loads((directory / "summary.json").read_text())
            if not isinstance(summary, dict):
                raise ValueError("summary must be a JSON object")
            if benchmark in BENCHMARK_SUBTASKS:
                rows, averages = report_libero(summary, benchmark)
            else:
                rows, averages = {
                    "robocasa": report_robocasa,
                    "simpler": report_simpler,
                    "robotwin": report_robotwin,
                }[benchmark](summary)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            print(f"MISSING or INVALID summary.json: {error}")
            failed = True
            continue
        print("Success rate (%); N/A = unavailable")
        print("\n".join(table_lines(benchmark, rows, averages)))
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
