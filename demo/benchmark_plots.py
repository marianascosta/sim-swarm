"""Plot resource benchmark JSONL files produced by demo/mass_estimation.py."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


INFERENCE_LOOP_STAGES = [
    ("predict_time_ms", "Predict"),
    ("estimate_time_ms", "Estimate"),
    ("normalize_time_ms", "Normalize"),
    ("resample_time_ms", "Resample"),
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def number(row: dict[str, Any], key: str, default: float = 0.0) -> float:
    value = row.get(key, default)
    if value in (None, ""):
        return default
    return float(value)


def output_dir_for_rows(input_path: Path, rows: list[dict[str, Any]]) -> Path:
    if rows:
        benchmark_dir = rows[0].get("benchmark_dir")
        if benchmark_dir:
            return Path(str(benchmark_dir))
        timestamp = rows[0].get("benchmark_timestamp")
        if timestamp:
            return input_path.parent.parent / str(timestamp)
    return input_path.parent


def group_metric_by_workers(
    rows: list[dict[str, Any]],
    key: str,
    *,
    scale: float = 1.0,
) -> list[tuple[int, float, float]]:
    grouped: dict[int, list[float]] = {}
    for row in rows:
        workers = int(number(row, "num_actors", number(row, "num_workers")))
        value = number(row, key) * scale
        grouped.setdefault(workers, []).append(value)

    return [
        (workers, float(np.mean(values)), float(np.std(values)))
        for workers, values in sorted(grouped.items())
    ]


def plot_metric_by_workers(
    rows: list[dict[str, Any]],
    *,
    key: str,
    title: str,
    ylabel: str,
    output_path: Path,
    scale: float = 1.0,
) -> None:
    groups = group_metric_by_workers(rows, key, scale=scale)
    if not groups:
        raise ValueError("No benchmark rows to plot.")

    x = np.array([item[0] for item in groups], dtype=int)
    y = np.array([item[1] for item in groups], dtype=float)

    plt.rcParams.update({
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    })
    fig, ax = plt.subplots(figsize=(7.0, 4.4), layout="constrained")
    ax.plot(x, y, marker="o", linewidth=1.8, color="#111827")
    ax.set_title(title)
    ax.set_xlabel("Number of workers")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.grid(True, axis="y", color="#e5e7eb", linewidth=0.8)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def stage_number(row: dict[str, Any], key: str) -> float:
    if key == "estimate_time_ms" and key not in row:
        return number(row, "likelihood_time_ms")
    return number(row, key)


def max_loop_stage_times(row: dict[str, Any]) -> dict[str, float]:
    stages = row.get("max_inference_loop_stage_times_ms")
    if isinstance(stages, dict):
        return {
            key: stage_number(stages, key)
            for key, _label in INFERENCE_LOOP_STAGES
        }

    wall_times = row.get("inference_loop_wall_times_ms")
    stage_rows = row.get("inference_loop_stage_times_ms")
    if not isinstance(wall_times, list) or not isinstance(stage_rows, list):
        return {}
    if not wall_times or not stage_rows:
        return {}

    max_index = max(range(len(wall_times)), key=lambda index: float(wall_times[index]))
    if max_index >= len(stage_rows) or not isinstance(stage_rows[max_index], dict):
        return {}
    return {
        key: stage_number(stage_rows[max_index], key)
        for key, _label in INFERENCE_LOOP_STAGES
    }


def group_loop_stages_by_workers(
    rows: list[dict[str, Any]],
) -> list[tuple[int, dict[str, float]]]:
    grouped: dict[int, list[dict[str, float]]] = {}
    for row in rows:
        stages = max_loop_stage_times(row)
        if not stages:
            continue
        workers = int(number(row, "num_actors", number(row, "num_workers")))
        grouped.setdefault(workers, []).append(stages)

    result = []
    for workers, stage_rows in sorted(grouped.items()):
        averaged = {
            key: float(np.mean([stage[key] for stage in stage_rows]))
            for key, _label in INFERENCE_LOOP_STAGES
        }
        result.append((workers, averaged))
    return result


def plot_inference_loop_stage_breakdown(
    rows: list[dict[str, Any]],
    output_path: Path,
) -> None:
    groups = group_loop_stages_by_workers(rows)
    if not groups:
        return

    y = np.arange(len(groups))
    labels = [str(workers) for workers, _stages in groups]
    colors = ["#2563eb", "#059669", "#d97706", "#7c3aed"]

    plt.rcParams.update({
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    })
    fig, ax = plt.subplots(figsize=(8.0, 4.8), layout="constrained")
    left = np.zeros(len(groups), dtype=float)
    for index, (key, label) in enumerate(INFERENCE_LOOP_STAGES):
        values = np.array([stages[key] for _workers, stages in groups], dtype=float)
        ax.barh(
            y,
            values,
            left=left,
            height=0.58,
            label=label,
            color=colors[index],
        )
        left += values

    ax.set_title("Filter stage breakdown")
    ax.set_xlabel("Max filter wall-clock time (ms)")
    ax.set_ylabel("Number of workers")
    ax.set_yticks(y, labels)
    ax.grid(True, axis="x", color="#e5e7eb", linewidth=0.8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=3, frameon=False)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_all(rows: list[dict[str, Any]], output_dir: Path) -> list[Path]:
    mib = 1.0 / (1024.0 * 1024.0)
    plots = [
        {
            "key": "peak_cpu_utilization_pct",
            "title": "CPU utilization",
            "ylabel": "Peak CPU utilization (%)",
            "filename": "cpu_usage_by_workers.png",
        },
        {
            "key": "peak_cpu_memory_bytes",
            "title": "RAM",
            "ylabel": "Peak RAM (MiB)",
            "filename": "ram_by_workers.png",
            "scale": mib,
        },
        {
            "key": "peak_gpu_memory_bytes",
            "title": "VRAM",
            "ylabel": "Peak VRAM (MiB)",
            "filename": "vram_by_workers.png",
            "scale": mib,
        },
        {
            "key": "peak_gpu_utilization_pct",
            "title": "GPU utilization",
            "ylabel": "Peak GPU utilization (%)",
            "filename": "gpu_usage_by_workers.png",
        },
        {
            "key": "max_inference_loop_wall_time_ms",
            "title": "Filter wall time",
            "ylabel": "Max wall-clock time (ms)",
            "filename": "inference_loop_wall_time_by_workers.png",
        },
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    for spec in plots:
        output_path = output_dir / str(spec["filename"])
        plot_metric_by_workers(
            rows,
            key=str(spec["key"]),
            title=str(spec["title"]),
            ylabel=str(spec["ylabel"]),
            output_path=output_path,
            scale=float(spec.get("scale", 1.0)),
        )
        generated.append(output_path)
    stage_output_path = output_dir / "inference_loop_stage_breakdown.png"
    plot_inference_loop_stage_breakdown(rows, stage_output_path)
    if stage_output_path.exists():
        generated.append(stage_output_path)
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot mass benchmark resource JSONL output.",
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Benchmark JSONL file, e.g. demo/out/mass_single_node_scaling_gpu.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override output directory. By default, plots are saved beside the JSONL.",
    )
    args = parser.parse_args()

    rows = load_jsonl(args.input)
    output_dir = args.output_dir or output_dir_for_rows(args.input, rows)
    for path in plot_all(rows, output_dir):
        print(path)


if __name__ == "__main__":
    main()
