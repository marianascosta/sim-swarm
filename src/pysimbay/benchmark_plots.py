from __future__ import annotations

import csv
import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def load_benchmark_rows(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Load scaling benchmark rows from CSV, JSON, or JSONL."""
    benchmark_path = Path(path)
    suffix = benchmark_path.suffix.lower()
    if suffix == ".csv":
        with benchmark_path.open(newline="") as f:
            return [dict(row) for row in csv.DictReader(f)]
    if suffix == ".jsonl":
        with benchmark_path.open() as f:
            return [json.loads(line) for line in f if line.strip()]
    if suffix == ".json":
        with benchmark_path.open() as f:
            data = json.load(f)
        if isinstance(data, dict):
            data = data.get("runs", data.get("rows", []))
        return list(data)
    raise ValueError(f"Unsupported benchmark file type: {benchmark_path.suffix}")


def plot_scaling_benchmarks(
    rows_or_path: Iterable[dict[str, Any]] | str | os.PathLike[str],
    output_dir: str | os.PathLike[str] = "saved_plots/scaling",
    *,
    control_deadline_ms: float | None = None,
) -> list[Path]:
    """Write minimalist scaling plots and return the generated files."""
    rows = (
        load_benchmark_rows(rows_or_path)
        if isinstance(rows_or_path, (str, os.PathLike))
        else list(rows_or_path)
    )
    if not rows:
        raise ValueError("No benchmark rows to plot.")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    prepared = [_prepare_row(row, control_deadline_ms) for row in rows]

    plots = [
        (
            "latency_vs_particles.png",
            "num_particles",
            "step_time_ms",
            "Particles",
            "Step latency (ms)",
            "Latency as N scales",
        ),
        (
            "throughput_vs_particles.png",
            "num_particles",
            "throughput_particles_per_s",
            "Particles",
            "Particles / s",
            "Throughput as N scales",
        ),
        (
            "memory_vs_particles.png",
            "num_particles",
            "process_rss_mb",
            "Particles",
            "Process RSS (MB)",
            "Memory as N scales",
        ),
        (
            "deadline_margin_vs_particles.png",
            "num_particles",
            "deadline_margin_ms",
            "Particles",
            "Deadline margin (ms)",
            "Control-deadline headroom",
        ),
        (
            "latency_by_shard_size.png",
            "shard_size",
            "step_time_ms",
            "Shard size P",
            "Step latency (ms)",
            "Effect of shard size",
        ),
        (
            "latency_by_gpu_fraction.png",
            "num_gpus_per_actor",
            "step_time_ms",
            "GPU fraction / actor",
            "Step latency (ms)",
            "Effect of fractional GPU allocation",
        ),
    ]

    generated: list[Path] = []
    for filename, x_key, y_key, xlabel, ylabel, title in plots:
        groups = _group_rows(prepared, x_key, y_key)
        if len(groups) < 2:
            continue
        file_path = output_path / filename
        _line_plot(groups, xlabel, ylabel, title, file_path)
        generated.append(file_path)
    return generated


def _prepare_row(
    row: dict[str, Any],
    control_deadline_ms: float | None,
) -> dict[str, float]:
    num_particles = _number(row, "num_particles", "N")
    step_time_ms = _number(row, "step_time_ms", "latency_ms")
    deadline_ms = _number(row, "control_deadline_ms", default=control_deadline_ms or 0.0)
    throughput = _number(row, "throughput_particles_per_s", default=0.0)
    if throughput <= 0.0 and step_time_ms > 0.0:
        throughput = num_particles / (step_time_ms / 1000.0)
    rss_mb = _number(row, "process_rss_mb", default=0.0)
    if rss_mb <= 0.0:
        rss_mb = _number(row, "process_rss_bytes", "memory_rss_bytes", default=0.0)
        rss_mb /= 1024.0 * 1024.0

    return {
        "num_particles": num_particles,
        "shard_size": _number(row, "shard_size", "P", default=num_particles),
        "num_gpus_per_actor": _number(row, "num_gpus_per_actor", "gpu_fraction"),
        "step_time_ms": step_time_ms,
        "throughput_particles_per_s": throughput,
        "process_rss_mb": rss_mb,
        "deadline_margin_ms": deadline_ms - step_time_ms if deadline_ms > 0.0 else 0.0,
    }


def _number(
    row: dict[str, Any],
    *names: str,
    default: float | None = None,
) -> float:
    for name in names:
        value = row.get(name)
        if value not in (None, ""):
            return float(value)
    if default is not None:
        return float(default)
    raise ValueError(f"Missing numeric field; tried {', '.join(names)}")


def _group_rows(
    rows: list[dict[str, float]],
    x_key: str,
    y_key: str,
) -> list[tuple[float, float, float]]:
    grouped: dict[float, list[float]] = {}
    for row in rows:
        grouped.setdefault(row[x_key], []).append(row[y_key])
    return [
        (x_value, float(np.mean(values)), float(np.std(values)))
        for x_value, values in sorted(grouped.items())
    ]


def _line_plot(
    groups: list[tuple[float, float, float]],
    xlabel: str,
    ylabel: str,
    title: str,
    output_path: Path,
) -> None:
    x = np.array([item[0] for item in groups], dtype=float)
    y = np.array([item[1] for item in groups], dtype=float)
    yerr = np.array([item[2] for item in groups], dtype=float)

    plt.rcParams.update({
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "font.size": 10,
    })
    fig, ax = plt.subplots(figsize=(7.5, 4.6), layout="constrained")
    ax.plot(x, y, color="#111827", linewidth=1.8, marker="o", markersize=4)
    if np.any(yerr > 0.0):
        ax.fill_between(x, y - yerr, y + yerr, color="#9ca3af", alpha=0.18)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", color="#e5e7eb", linewidth=0.8)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
