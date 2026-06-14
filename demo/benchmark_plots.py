"""Plot resource benchmark JSONL files produced by demo/mass_estimation.py."""

from __future__ import annotations

import argparse
import csv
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


def group_metric_by_particles(
    rows: list[dict[str, Any]],
    key: str,
    *,
    scale: float = 1.0,
) -> list[tuple[int, float, float]]:
    grouped: dict[int, list[float]] = {}
    for row in rows:
        particles = int(number(row, "num_particles"))
        value = number(row, key) * scale
        grouped.setdefault(particles, []).append(value)

    return [
        (particles, float(np.mean(values)), float(np.std(values)))
        for particles, values in sorted(grouped.items())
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


def _throughput_steps_per_s(row: dict[str, Any]) -> float:
    """Filter iterations per second."""
    mean_ms = number(row, "mean_inference_loop_wall_time_ms", default=0.0)
    if mean_ms > 0.0:
        return 1000.0 / mean_ms
    duration_s = number(row, "duration_s", default=0.0)
    steps = number(row, "num_filter_steps", default=0.0)
    if duration_s > 0.0 and steps > 0.0:
        return steps / duration_s
    return 0.0


def _throughput_world_steps_per_s(row: dict[str, Any]) -> float:
    """World-steps per second: filter steps/s * num_particles."""
    return _throughput_steps_per_s(row) * number(row, "num_particles", default=1.0)


def plot_throughput_by_workers(
    rows: list[dict[str, Any]],
    output_path: Path,
) -> None:
    throughput_rows = [
        {**row, "_throughput_steps_per_s": _throughput_steps_per_s(row)}
        for row in rows
    ]
    groups = group_metric_by_workers(throughput_rows, "_throughput_steps_per_s")
    if not groups:
        return

    x = np.array([item[0] for item in groups], dtype=int)
    y = np.array([item[1] for item in groups], dtype=float)

    plt.rcParams.update({
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    })
    fig, ax = plt.subplots(figsize=(7.0, 4.4), layout="constrained")
    ax.plot(x, y, marker="o", linewidth=1.8, color="#111827")
    ax.set_title("Simulation throughput by workers")
    ax.set_xlabel("Number of workers")
    ax.set_ylabel("Steps / second")
    ax.set_xticks(x)
    ax.grid(True, axis="y", color="#e5e7eb", linewidth=0.8)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_throughput_by_particles(
    rows: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """Steps/sec vs particle count — shows where the GPU saturates."""
    throughput_rows = [
        {**row, "_throughput_steps_per_s": _throughput_steps_per_s(row)}
        for row in rows
    ]
    groups = group_metric_by_particles(throughput_rows, "_throughput_steps_per_s")
    if not groups:
        return

    x = np.array([item[0] for item in groups], dtype=int)
    y = np.array([item[1] for item in groups], dtype=float)
    yerr = np.array([item[2] for item in groups], dtype=float)

    plt.rcParams.update({
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    })
    fig, ax = plt.subplots(figsize=(7.0, 4.4), layout="constrained")
    ax.plot(x, y, marker="o", linewidth=1.8, color="#111827")
    if np.any(yerr > 0.0):
        ax.fill_between(x, y - yerr, y + yerr, color="#9ca3af", alpha=0.18)
    ax.set_title("Simulation throughput by particle count")
    ax.set_xlabel("Number of particles")
    ax.set_ylabel("Steps / second")
    ax.set_xticks(x)
    ax.tick_params(axis="x", rotation=30)
    ax.grid(True, axis="y", color="#e5e7eb", linewidth=0.8)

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

    throughput_workers_path = output_dir / "throughput_steps_per_s_by_workers.png"
    plot_throughput_by_workers(rows, throughput_workers_path)
    if throughput_workers_path.exists():
        generated.append(throughput_workers_path)

    throughput_particles_path = output_dir / "throughput_steps_per_s_by_particles.png"
    plot_throughput_by_particles(rows, throughput_particles_path)
    if throughput_particles_path.exists():
        generated.append(throughput_particles_path)

    csv_path = output_dir / "throughput_summary.csv"
    export_throughput_csv(rows, csv_path)
    generated.append(csv_path)

    return generated


THROUGHPUT_CSV_COLUMNS = [
    "benchmark_timestamp",
    "num_workers",
    "num_particles",
    "throughput_steps_per_s",
    "world_steps_per_s",
    "sim_seconds_per_s",
    "mean_inference_loop_wall_time_ms",
    "peak_gpu_utilization_pct",
    "peak_gpu_memory_mib",
    "peak_cpu_memory_mib",
]


def export_throughput_csv(rows: list[dict[str, Any]], output_path: Path) -> Path:
    """Write one CSV row per benchmark row with throughput + resource summary."""
    mib = 1.0 / (1024.0 * 1024.0)
    records = []
    for row in rows:
        filter_steps_per_s = _throughput_steps_per_s(row)
        num_particles = int(number(row, "num_particles", default=1))
        dt = number(row, "dt", default=0.001)
        substeps = int(number(row, "substeps", default=1))
        world_steps_per_s = filter_steps_per_s * num_particles
        sim_seconds_per_s = filter_steps_per_s * dt * substeps
        records.append({
            "benchmark_timestamp": row.get("benchmark_timestamp", ""),
            "num_workers": int(number(row, "num_actors", number(row, "num_workers", default=1))),
            "num_particles": num_particles,
            "throughput_steps_per_s": round(filter_steps_per_s, 4),
            "world_steps_per_s": round(world_steps_per_s, 2),
            "sim_seconds_per_s": round(sim_seconds_per_s, 6),
            "mean_inference_loop_wall_time_ms": round(
                number(row, "mean_inference_loop_wall_time_ms", default=0.0), 4
            ),
            "peak_gpu_utilization_pct": round(
                number(row, "peak_gpu_utilization_pct", default=0.0), 2
            ),
            "peak_gpu_memory_mib": round(
                number(row, "peak_gpu_memory_bytes", default=0.0) * mib, 2
            ),
            "peak_cpu_memory_mib": round(
                number(row, "peak_cpu_memory_bytes", default=0.0) * mib, 2
            ),
        })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=THROUGHPUT_CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(records)
    return output_path


def plot_throughput_overlay(
    csv_paths: list[Path],
    output_path: Path,
    *,
    x_key: str = "num_particles",
    xlabel: str = "Number of particles",
    title: str = "Simulation throughput — multi-run overlay",
) -> None:
    """Overlay throughput curves from multiple CSV exports on one axes."""
    plt.rcParams.update({
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    })
    fig, ax = plt.subplots(figsize=(8.0, 5.0), layout="constrained")
    colors = ["#111827", "#2563eb", "#059669", "#d97706", "#7c3aed", "#dc2626"]

    for idx, csv_path in enumerate(csv_paths):
        with csv_path.open(newline="") as f:
            reader = csv.DictReader(f)
            csv_rows = list(reader)
        if not csv_rows:
            continue

        grouped: dict[float, list[float]] = {}
        for row in csv_rows:
            x_val = float(row.get(x_key, 0))
            y_val = float(row.get("throughput_steps_per_s", 0))
            grouped.setdefault(x_val, []).append(y_val)

        points = sorted(grouped.items())
        x = np.array([p[0] for p in points])
        y = np.array([float(np.mean(v)) for _, v in points])

        # Use timestamp or filename as label, falling back to index
        label = csv_rows[0].get("benchmark_timestamp") or csv_path.stem
        color = colors[idx % len(colors)]
        ax.plot(x, y, marker="o", linewidth=1.8, color=color, label=label)

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Steps / second")
    ax.grid(True, axis="y", color="#e5e7eb", linewidth=0.8)
    ax.legend(loc="upper right", frameon=False, fontsize=9)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot mass benchmark resource JSONL output.",
    )
    parser.add_argument(
        "input",
        type=Path,
        nargs="?",
        help="Benchmark JSONL file, e.g. demo/out/mass_single_node_scaling_gpu.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override output directory. By default, plots are saved beside the JSONL.",
    )
    parser.add_argument(
        "--overlay",
        type=Path,
        nargs="+",
        metavar="CSV",
        help=(
            "Overlay throughput curves from multiple throughput_summary.csv files. "
            "When set, --input is optional and a single overlay PNG is written to --output-dir."
        ),
    )
    args = parser.parse_args()

    if args.overlay:
        output_dir = args.output_dir or Path("demo/out")
        output_dir.mkdir(parents=True, exist_ok=True)
        out = output_dir / "throughput_overlay.png"
        plot_throughput_overlay(args.overlay, out)
        print(out)
        if not args.input:
            return

    if not args.input:
        parser.error("input JSONL is required unless --overlay is used alone")

    rows = load_jsonl(args.input)
    output_dir = args.output_dir or output_dir_for_rows(args.input, rows)
    for path in plot_all(rows, output_dir):
        print(path)


if __name__ == "__main__":
    main()
