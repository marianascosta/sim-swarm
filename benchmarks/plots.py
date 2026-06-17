"""Throughput comparison plots from persisted benchmark sweeps.

Reads a sweep's `summary.jsonl` (one row per run) and draws steps/second
throughput. Each point is one run's steady-state throughput; curves are grouped
by a category key (e.g. physics) when comparing.

    python benchmarks/plots.py warp-vs-cpu  benchmarks/results/<sweep>   # 2 curves
    python benchmarks/plots.py particles    benchmarks/results/<sweep>   # 1 curve
    python benchmarks/plots.py workers      benchmarks/results/<sweep>   # 1 curve
    python benchmarks/plots.py mujoco-backend-summary benchmarks/results/<sweep>
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

COLORS = ["#111827", "#2563eb", "#059669", "#d97706", "#7c3aed", "#dc2626"]
MIB = 1.0 / (1024.0 * 1024.0)
MUJOCO_BACKEND_ORDER = ["mujoco", "mujoco-warp", "pysimbay-ray"]
MUJOCO_BACKEND_LABELS = {
    "mujoco": "MuJoCo",
    "mujoco-warp": "MuJoCo-Warp",
    "pysimbay-ray": "MuJoCo-Warp + Ray.io (PySimbay)",
}


def load_rows(path: Path) -> list[dict[str, Any]]:
    """Accept a sweep directory or a summary.jsonl path."""
    if path.is_dir():
        path = path / "summary.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [r for r in rows if r.get("status", "ok") == "ok"]


def _num(row: dict[str, Any], key: str, default: float = 0.0) -> float:
    value = row.get(key, default)
    return float(value) if value not in (None, "") else default


def plot_throughput(
    rows: list[dict[str, Any]],
    output_path: Path,
    *,
    x_key: str,
    xlabel: str,
    title: str,
    group_key: str | None = None,
    y_key: str = "throughput_steps_per_s",
    ylabel: str = "Filter steps / second",
) -> Path:
    """One line per `group_key` value; x = `x_key`, y = mean `y_key`."""
    if not rows:
        raise ValueError("no benchmark rows to plot")

    groups: dict[Any, list[dict[str, Any]]] = {}
    for row in rows:
        key = row.get(group_key) if group_key else None
        groups.setdefault(key, []).append(row)

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    fig, ax = plt.subplots(figsize=(7.5, 4.6), layout="constrained")

    for index, (group_value, group_rows) in enumerate(sorted(groups.items(), key=lambda kv: str(kv[0]))):
        # Average runs that share the same x (repeats), then sort by x.
        by_x: dict[float, list[float]] = {}
        for row in group_rows:
            by_x.setdefault(_num(row, x_key), []).append(_num(row, y_key))
        points = sorted(by_x.items())
        xs = np.array([p[0] for p in points])
        ys = np.array([float(np.mean(p[1])) for p in points])
        label = None if group_key is None else f"{group_value}"
        ax.plot(xs, ys, marker="o", linewidth=1.8, color=COLORS[index % len(COLORS)], label=label)

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", color="#e5e7eb", linewidth=0.8)
    if group_key is not None:
        ax.legend(frameon=False, title=group_key)
    # Integer-ish axes get integer ticks.
    all_x = sorted({_num(r, x_key) for r in rows})
    if all_x and all(x.is_integer() for x in all_x):
        ax.set_xticks(all_x)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


# Basic sweep comparison plots.
PLOTS = {
    "warp-vs-cpu": dict(
        x_key="num_particles", xlabel="Number of particles", group_key="physics",
        title="Control-loop throughput: MuJoCo-Warp vs MuJoCo",
        filename="throughput_warp_vs_cpu.png",
    ),
    "particles": dict(
        x_key="num_particles", xlabel="Number of particles", group_key=None,
        title="Control-loop throughput by particle count", filename="throughput_by_particles.png",
    ),
    "world-particles": dict(
        x_key="num_particles", xlabel="Number of particles", group_key=None,
        y_key="world_steps_per_s", ylabel="World steps / second",
        title="Simulation throughput by particle count", filename="world_throughput_by_particles.png",
    ),
    "workers": dict(
        x_key="num_workers", xlabel="Number of workers", group_key=None,
        title="Control-loop throughput by workers (distributed)", filename="throughput_by_workers.png",
    ),
    # Same data as "workers", relabelled: each worker stands in for one node.
    "nodes": dict(
        x_key="num_workers", xlabel="Number of nodes", group_key=None,
        title="Control-loop throughput by nodes (distributed)", filename="throughput_by_nodes.png",
    ),
}


def render(plot: str, sweep: Path, output_path: Path | None = None) -> Path:
    spec = PLOTS[plot]
    rows = load_rows(sweep)
    out = output_path or (sweep if sweep.is_dir() else sweep.parent) / str(spec["filename"])
    return plot_throughput(
        rows, out,
        x_key=str(spec["x_key"]), xlabel=str(spec["xlabel"]),
        title=str(spec["title"]), group_key=spec["group_key"],
        y_key=str(spec.get("y_key", "throughput_steps_per_s")),
        ylabel=str(spec.get("ylabel", "Filter steps / second")),
    )


# ---------------------------------------------------------------------------
# Per-run analysis plots (read one run's result.json)
# ---------------------------------------------------------------------------

def load_run(path: Path) -> dict[str, Any]:
    """Accept a run directory or a result.json path."""
    if path.is_dir():
        path = path / "result.json"
    return json.loads(path.read_text())


def _steady(seq: list, warmup: int) -> list:
    return seq[warmup:] if len(seq) > warmup else seq


def _estimate_series(metrics: list[dict[str, Any]]) -> tuple[list[float], list[float]]:
    """First-dimension weighted estimate mean and std per step."""
    means, stds = [], []
    for m in metrics:
        em, es = m.get("estimate_mean"), m.get("estimate_std")
        means.append(float(em[0]) if isinstance(em, list) and em else float(em or 0.0))
        stds.append(float(es[0]) if isinstance(es, list) and es else float(es or 0.0))
    return means, stds


def plot_resample_throughput(run: dict[str, Any], output_path: Path) -> Path:
    """Correlation between resampling and per-step throughput.

    Each point is one filter step: x = resample-phase time (ms, ~0 when the step
    did not resample), y = instantaneous throughput (1000 / step wall time).
    Points are coloured by whether the step resampled.
    """
    warmup = int(run.get("warmup_steps", 1) or 0)
    metrics = _steady(run.get("metrics_history", []), warmup)
    if not metrics:
        raise ValueError("no per-step metrics to plot")

    step_ms = np.array([float(m.get("step_time_ms", 0.0) or 0.0) for m in metrics])
    resample_ms = np.array([float(m.get("resample_time_ms", 0.0) or 0.0) for m in metrics])
    resampled = np.array([bool(m.get("resampled", False)) for m in metrics])
    steps_per_s = np.where(step_ms > 0, 1000.0 / np.where(step_ms > 0, step_ms, 1.0), 0.0)

    # Pearson correlation between "did resample" and throughput.
    r = float(np.corrcoef(resampled.astype(float), steps_per_s)[0, 1]) if resampled.any() and not resampled.all() else float("nan")

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    fig, ax = plt.subplots(figsize=(7.5, 4.6), layout="constrained")
    for mask, color, label in [(~resampled, "#2563eb", "no resample"), (resampled, "#dc2626", "resample")]:
        if mask.any():
            ax.scatter(resample_ms[mask], steps_per_s[mask], s=28, color=color, alpha=0.75, label=label)
            ax.axhline(float(np.mean(steps_per_s[mask])), color=color, linewidth=1.0, linestyle="--", alpha=0.6)

    subtitle = f"  (Pearson r = {r:.2f})" if not np.isnan(r) else ""
    ax.set_title("Resampling vs throughput" + subtitle)
    ax.set_xlabel("Resample-phase time per step (ms)")
    ax.set_ylabel("Instantaneous steps / second")
    ax.grid(True, axis="y", color="#e5e7eb", linewidth=0.8)
    ax.legend(frameon=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_estimation(run: dict[str, Any], output_path: Path) -> Path:
    """Filter math: estimate convergence (±std band) and relative error per step."""
    metrics = run.get("metrics_history", [])
    if not metrics:
        raise ValueError("no per-step metrics to plot")
    truth = float(run.get("object_mass", 0.0) or 0.0)
    means, stds = _estimate_series(metrics)
    steps = np.arange(1, len(means) + 1)
    means_a, stds_a = np.array(means), np.array(stds)
    rel_err_pct = np.abs(means_a - truth) / abs(truth) * 100.0 if truth else np.zeros_like(means_a)

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(7.5, 6.4), layout="constrained", sharex=True)

    ax_top.plot(steps, means_a, color="#111827", linewidth=1.8, label="estimate")
    ax_top.fill_between(steps, means_a - stds_a, means_a + stds_a, color="#9ca3af", alpha=0.25, label="±1 std")
    if truth:
        ax_top.axhline(truth, color="#059669", linewidth=1.4, linestyle="--", label=f"true ({truth:g})")
    ax_top.set_title("Estimate convergence")
    ax_top.set_ylabel("Estimated mass (kg)")
    ax_top.grid(True, axis="y", color="#e5e7eb", linewidth=0.8)
    ax_top.legend(frameon=False)

    ax_bot.plot(steps, rel_err_pct, color="#2563eb", linewidth=1.8)
    ax_bot.set_title("Relative error")
    ax_bot.set_xlabel("Filter step")
    ax_bot.set_ylabel("Relative error (%)")
    ax_bot.grid(True, axis="y", color="#e5e7eb", linewidth=0.8)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


# Internal stage -> public, paper-facing span name. Ordered by execution.
PIPELINE_SPANS = [
    ("state_sync_time_ms", "State sync"),        # propagate world state to particles
    ("predict_time_ms", "Physics rollout"),      # advance the simulation
    ("likelihood_time_ms", "Likelihood eval"),   # score particles against observation
    ("normalize_time_ms", "Weight update"),      # normalise importance weights
    ("resample_time_ms", "Resampling"),          # systematic resample (when triggered)
]


def plot_latency_spans(run: dict[str, Any], output_path: Path) -> Path:
    """End-to-end pipeline latency as sequential spans (an OpenTelemetry-style
    trace of one filter step), averaged over the steady-state steps."""
    warmup = int(run.get("warmup_steps", 1) or 0)
    metrics = _steady(run.get("metrics_history", []), warmup)
    wall = _steady([float(v) for v in run.get("inference_loop_wall_times_ms", [])], warmup)
    if not metrics:
        raise ValueError("no per-step metrics to plot")

    def mean(key: str) -> float:
        return float(np.mean([float(m.get(key, 0.0) or 0.0) for m in metrics]))

    spans = [(label, mean(key)) for key, label in PIPELINE_SPANS]
    step_ms = mean("step_time_ms")
    filter_overhead = max(0.0, step_ms - sum(d for _, d in spans))
    spans.append(("Filter overhead", filter_overhead))
    # Driver-side cost outside the filter step: control/observation extraction,
    # state copy, and (distributed) the round-trip to collect the snapshot.
    end_to_end = float(np.mean(wall)) if wall else step_ms
    driver = max(0.0, end_to_end - step_ms)
    spans.append(("Orchestration", driver))

    labels = [s[0] for s in spans]
    durations = [s[1] for s in spans]
    starts = np.cumsum([0.0] + durations[:-1])
    colors = ["#2563eb", "#059669", "#d97706", "#7c3aed", "#dc2626", "#6b7280", "#9ca3af"]
    y = np.arange(len(spans))[::-1]  # first span on top, like a trace view

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    fig, ax = plt.subplots(figsize=(8.5, 4.8), layout="constrained")
    for i, (label, dur) in enumerate(spans):
        ax.barh(y[i], dur, left=starts[i], height=0.62, color=colors[i % len(colors)])
        pct = dur / end_to_end * 100.0 if end_to_end else 0.0
        ax.text(starts[i] + dur + end_to_end * 0.01, y[i], f"{dur:.2f} ms ({pct:.0f}%)", va="center", fontsize=9)

    ax.set_title(f"End-to-end pipeline latency — {end_to_end:.2f} ms / step")
    ax.set_xlabel("Cumulative wall-clock time (ms)")
    ax.set_yticks(y, labels)
    ax.set_xlim(0, end_to_end * 1.18)
    ax.grid(True, axis="x", color="#e5e7eb", linewidth=0.8)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


RUN_PLOTS = {
    "resample-throughput": (plot_resample_throughput, "resample_vs_throughput.png"),
    "estimation": (plot_estimation, "estimation_and_error.png"),
    "latency-spans": (plot_latency_spans, "pipeline_latency_spans.png"),
}


def render_run(plot: str, run_path: Path, output_path: Path | None = None) -> Path:
    fn, filename = RUN_PLOTS[plot]
    run = load_run(run_path)
    out = output_path or (run_path if run_path.is_dir() else run_path.parent) / filename
    return fn(run, out)


# ---------------------------------------------------------------------------
# Backend comparison: local CPU, local Warp, distributed Warp
# ---------------------------------------------------------------------------

def _mujoco_backend_key(row: dict[str, Any]) -> str | None:
    execution = str(row.get("execution", "local"))
    physics = str(row.get("physics", ""))

    if execution == "local" and physics == "cpu":
        return "mujoco"
    if execution == "local" and physics == "warp":
        return "mujoco-warp"
    if execution == "distributed" and physics == "warp":
        return "pysimbay-ray"
    return None


def _mujoco_backend_groups(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {key: [] for key in MUJOCO_BACKEND_ORDER}
    for row in rows:
        key = _mujoco_backend_key(row)
        if key:
            grouped[key].append(row)
    if not any(grouped.values()):
        raise ValueError("no MuJoCo/MuJoCo-Warp/Ray.io benchmark rows to plot")
    return grouped


def _mujoco_backend_label(key: str, rows: list[dict[str, Any]]) -> str:
    label = MUJOCO_BACKEND_LABELS[key]
    if key == "pysimbay-ray":
        actors = sorted({int(_num(row, "num_actors", _num(row, "num_workers", 1.0))) for row in rows})
        if len(actors) == 1:
            return f"{label}, {actors[0]} actors"
    return label


def _metric_by_particles(
    rows: list[dict[str, Any]],
    y_key: str,
    *,
    scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    by_particles: dict[float, list[float]] = {}
    for row in rows:
        by_particles.setdefault(_num(row, "num_particles"), []).append(_num(row, y_key) * scale)
    points = sorted(by_particles.items())
    particles = np.array([point[0] for point in points])
    means = np.array([float(np.mean(point[1])) for point in points])
    stds = np.array([
        float(np.std(point[1], ddof=1)) if len(point[1]) > 1 else 0.0
        for point in points
    ])
    counts = np.array([len(point[1]) for point in points])
    return particles, means, stds, counts


def _draw_backend_metric(
    ax: Any,
    groups: dict[str, list[dict[str, Any]]],
    y_key: str,
    *,
    title: str,
    ylabel: str,
    scale: float = 1.0,
) -> None:
    all_particles: list[float] = []
    for index, key in enumerate(MUJOCO_BACKEND_ORDER):
        rows = groups[key]
        if not rows:
            continue
        particles, means, stds, counts = _metric_by_particles(rows, y_key, scale=scale)
        all_particles.extend(float(p) for p in particles)
        label = _mujoco_backend_label(key, rows)
        color = COLORS[index % len(COLORS)]
        if np.any(counts > 1):
            ax.errorbar(
                particles,
                means,
                yerr=stds,
                marker="o",
                linewidth=1.8,
                capsize=3,
                color=color,
                label=label,
            )
        else:
            ax.plot(particles, means, marker="o", linewidth=1.8, color=color, label=label)

    ax.set_title(title)
    ax.set_xlabel("Number of particles")
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", color="#e5e7eb", linewidth=0.8)
    if all_particles and all(x.is_integer() for x in all_particles):
        ax.set_xticks(sorted(set(all_particles)))


def plot_mujoco_backends(rows: list[dict[str, Any]], output_path: Path) -> Path:
    """Control-loop throughput for MuJoCo, local MuJoCo-Warp, and Ray.io Warp."""
    groups = _mujoco_backend_groups(rows)

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    fig, ax = plt.subplots(figsize=(7.8, 4.8), layout="constrained")
    _draw_backend_metric(
        ax,
        groups,
        "throughput_steps_per_s",
        title="Backend comparison: control-loop throughput",
        ylabel="Filter steps / second",
    )
    ax.legend(frameon=False)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_mujoco_backend_summary(rows: list[dict[str, Any]], output_path: Path) -> Path:
    """Publication-facing backend comparison: speed, engine work, latency, accuracy."""
    groups = _mujoco_backend_groups(rows)

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.2), layout="constrained")
    panels = [
        ("throughput_steps_per_s", "Control-loop throughput", "Filter steps / second", 1.0),
        ("world_steps_per_s", "Simulation throughput", "World steps / second", 1.0),
        ("median_steady_wall_time_ms", "Per-step latency", "Median steady-state latency (ms)", 1.0),
        ("abs_error", "Estimator accuracy", "Final absolute error (kg)", 1.0),
    ]
    for ax, (key, title, ylabel, scale) in zip(axes.flat, panels):
        _draw_backend_metric(ax, groups, key, title=title, ylabel=ylabel, scale=scale)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=min(3, len(labels)), frameon=False)
    fig.suptitle("MuJoCo vs MuJoCo-Warp vs MuJoCo-Warp + Ray.io (PySimbay)", fontsize=12)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_mujoco_backend_speedup(rows: list[dict[str, Any]], output_path: Path) -> Path:
    """Speedup of accelerated backends over matched-particle MuJoCo CPU runs."""
    groups = _mujoco_backend_groups(rows)
    baseline_rows = groups["mujoco"]
    if not baseline_rows:
        raise ValueError("need MuJoCo baseline rows for backend speedup")

    base_particles, base_throughput, _, _ = _metric_by_particles(
        baseline_rows,
        "throughput_steps_per_s",
    )
    baseline = {
        float(particle): float(throughput)
        for particle, throughput in zip(base_particles, base_throughput)
        if throughput > 0
    }
    if not baseline:
        raise ValueError("MuJoCo baseline throughput is zero or missing")

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    fig, ax = plt.subplots(figsize=(7.8, 4.8), layout="constrained")
    ax.axhline(1.0, color="#9ca3af", linestyle="--", linewidth=1.3, label="MuJoCo baseline")

    plotted = False
    for index, key in enumerate(MUJOCO_BACKEND_ORDER[1:], start=1):
        rows_ = groups[key]
        if not rows_:
            continue
        particles, throughput, _, _ = _metric_by_particles(rows_, "throughput_steps_per_s")
        matched = [
            (float(particle), float(value) / baseline[float(particle)])
            for particle, value in zip(particles, throughput)
            if float(particle) in baseline and baseline[float(particle)] > 0
        ]
        if not matched:
            continue
        plotted = True
        xs = np.array([point[0] for point in matched])
        ys = np.array([point[1] for point in matched])
        ax.plot(
            xs,
            ys,
            marker="o",
            linewidth=1.8,
            color=COLORS[index % len(COLORS)],
            label=_mujoco_backend_label(key, rows_),
        )

    if not plotted:
        raise ValueError("need accelerated rows with particle counts matching the MuJoCo baseline")

    particles = sorted(baseline)
    ax.set_title("Backend speedup over MuJoCo")
    ax.set_xlabel("Number of particles")
    ax.set_ylabel("Speedup over MuJoCo (x)")
    if particles and all(float(p).is_integer() for p in particles):
        ax.set_xticks(particles)
    ax.grid(True, axis="y", color="#e5e7eb", linewidth=0.8)
    ax.legend(frameon=False)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_mujoco_backend_resources(rows: list[dict[str, Any]], output_path: Path) -> Path:
    """Resource cost side-by-side for the three MuJoCo execution modes."""
    groups = _mujoco_backend_groups(rows)

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.2), layout="constrained")
    panels = [
        ("total_cpu_time_seconds", "CPU work", "CPU time (CPU-seconds)", 1.0),
        ("peak_cpu_memory_bytes", "Host RAM", "Peak node RAM (MiB)", MIB),
        ("peak_gpu_memory_bytes", "GPU memory", "Peak VRAM (MiB)", MIB),
        ("peak_gpu_utilization_pct", "GPU activity", "Peak GPU utilization (%)", 1.0),
    ]
    for ax, (key, title, ylabel, scale) in zip(axes.flat, panels):
        _draw_backend_metric(ax, groups, key, title=title, ylabel=ylabel, scale=scale)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=min(3, len(labels)), frameon=False)
    fig.suptitle("Backend resource cost by particle count", fontsize=12)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


# ---------------------------------------------------------------------------
# Physical resource usage across a sweep (absolute values, not percentages)
# ---------------------------------------------------------------------------

# (summary key, panel title, y-axis label, scale)
RESOURCE_PANELS = [
    ("peak_cpu_memory_bytes", "RAM", "Peak RAM used (MiB)", MIB),
    ("peak_gpu_memory_bytes", "VRAM", "Peak VRAM used (MiB)", MIB),
    ("total_cpu_time_seconds", "CPU", "CPU time (CPU-seconds)", 1.0),
    ("peak_gpu_memory_bytes", "GPU memory", "Peak GPU memory used (MiB)", MIB),
]


def _grouped_mean(rows: list[dict[str, Any]], x_key: str, y_key: str, scale: float) -> tuple[np.ndarray, np.ndarray]:
    by_x: dict[float, list[float]] = {}
    for row in rows:
        by_x.setdefault(_num(row, x_key), []).append(_num(row, y_key) * scale)
    points = sorted(by_x.items())
    return np.array([p[0] for p in points]), np.array([float(np.mean(p[1])) for p in points])


def plot_resources(
    rows: list[dict[str, Any]],
    output_path: Path,
    *,
    x_key: str = "num_workers",
    xlabel: str = "Number of workers",
) -> Path:
    """2x2 panel of absolute physical resource usage vs the swept axis."""
    if not rows:
        raise ValueError("no benchmark rows to plot")
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.8), layout="constrained")
    particles = sorted({int(_num(r, "num_particles")) for r in rows})
    suffix = f" — {particles[0]} particles" if len(particles) == 1 else ""
    fig.suptitle(f"Physical resource usage vs {xlabel.lower()}{suffix}", fontsize=12)

    for ax, (key, title, ylabel, scale) in zip(axes.flat, RESOURCE_PANELS):
        x, y = _grouped_mean(rows, x_key, key, scale)
        ax.plot(x, y, marker="o", linewidth=1.8, color="#111827")
        if key == "peak_gpu_memory_bytes" and title == "GPU memory":
            _, total = _grouped_mean(rows, x_key, "gpu_memory_total_bytes", scale)
            if total.size and total.max() > 0:
                ax.plot(x, total, linewidth=1.2, linestyle="--", color="#9ca3af", label="GPU capacity")
                ax.legend(frameon=False, fontsize=8)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.grid(True, axis="y", color="#e5e7eb", linewidth=0.8)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


RESOURCE_CSV_COLUMNS = [
    "num_workers", "num_particles",
    "ram_used_mib", "vram_used_mib", "cpu_time_seconds",
    "gpu_memory_used_mib", "gpu_memory_total_mib",
]


def write_resources_csv(rows: list[dict[str, Any]], output_path: Path) -> Path:
    """One row per run with absolute physical resource usage."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESOURCE_CSV_COLUMNS)
        writer.writeheader()
        for row in sorted(rows, key=lambda r: (_num(r, "num_workers"), _num(r, "num_particles"))):
            writer.writerow({
                "num_workers": int(_num(row, "num_workers")),
                "num_particles": int(_num(row, "num_particles")),
                "ram_used_mib": round(_num(row, "peak_cpu_memory_bytes") * MIB, 2),
                "vram_used_mib": round(_num(row, "peak_gpu_memory_bytes") * MIB, 2),
                "cpu_time_seconds": round(_num(row, "total_cpu_time_seconds"), 3),
                "gpu_memory_used_mib": round(_num(row, "peak_gpu_memory_bytes") * MIB, 2),
                "gpu_memory_total_mib": round(_num(row, "gpu_memory_total_bytes") * MIB, 2),
            })
    return output_path


def render_resources(sweep: Path, output_path: Path | None = None) -> Path:
    """Draw the resource panels and write resources.csv alongside."""
    rows = load_rows(sweep)
    base = sweep if sweep.is_dir() else sweep.parent
    write_resources_csv(rows, base / "resources.csv")
    out = output_path or base / "resources_by_workers.png"
    return plot_resources(rows, out)


# ---------------------------------------------------------------------------
# Scaling-model plots (fit the per-step cost law from a sweep)
# ---------------------------------------------------------------------------

def _step_time_fit(
    rows: list[dict[str, Any]],
    *,
    max_particles: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Fit median step time vs particle count: step_ms = a + b*N.

    Returns (particles, mean_step_ms_per_particle_count, a_fixed_ms, b_marginal_ms).
    """
    by_n: dict[float, list[float]] = {}
    for row in rows:
        particles = _num(row, "num_particles")
        if max_particles is not None and particles > max_particles:
            continue
        ms = _num(row, "median_steady_wall_time_ms")
        if ms > 0:
            by_n.setdefault(particles, []).append(ms)
    points = sorted(by_n.items())
    if len(points) < 2:
        raise ValueError("need >=2 distinct particle counts to fit the scaling model")
    particles = np.array([p[0] for p in points])
    step_ms = np.array([float(np.mean(p[1])) for p in points])
    b, a = np.polyfit(particles, step_ms, 1)  # ms = a + b*N
    return particles, step_ms, float(a), float(b)


def _particle_axis_limit(particles: np.ndarray, *, cap: float = 5000.0) -> float:
    """Right x-limit for paper figures: just beyond data, never beyond cap."""
    measured_max = float(np.max(particles))
    padded = measured_max * 1.08
    return min(cap, max(measured_max, padded))


def _nice_ylim(values: np.ndarray, *, lower: float = 0.0, pad: float = 0.12) -> tuple[float, float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return lower, 1.0
    upper = float(np.max(finite))
    if upper <= lower:
        upper = lower + 1.0
    return lower, upper * (1.0 + pad)


def _padded_ylim(values: np.ndarray, *, pad: float = 0.12) -> tuple[float, float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0, 1.0
    low = float(np.min(finite))
    high = float(np.max(finite))
    if high <= low:
        margin = max(1.0, abs(high) * pad)
        return low - margin, high + margin
    margin = (high - low) * pad
    return max(0.0, low - margin), high + margin


def plot_steptime_fit(rows: list[dict[str, Any]], output_path: Path) -> Path:
    """Paper-facing latency model: measured step time and a compact linear fit."""
    particles, step_ms, a, b = _step_time_fit(rows, max_particles=5000.0)
    x_max = _particle_axis_limit(particles)
    grid = np.linspace(0, x_max, 200)
    fitted = a + b * grid
    marginal_at_max = b * float(np.max(particles))

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 11})
    fig, ax = plt.subplots(figsize=(6.8, 4.2), layout="constrained")
    ax.plot(grid, fitted, color="#2563eb", linewidth=2.0, label="Linear fit")
    ax.scatter(particles, step_ms, s=42, color="#111827", zorder=3, label="Measured")
    ax.axhline(a, color="#9ca3af", linestyle="--", linewidth=1.2)

    annotation = (
        f"step time = {a:.0f} ms + {b * 1000:.1f} us x particles\n"
        f"fixed term: {a:.0f} ms\n"
        f"particle term at {int(np.max(particles)):,}: {marginal_at_max:.0f} ms"
    )
    ax.text(
        0.03,
        0.97,
        annotation,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9.5,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#e5e7eb"},
    )

    ax.set_title("Single-GPU step latency model")
    ax.set_xlabel("Number of particles")
    ax.set_ylabel("Median filter-step latency (ms)")
    ax.set_xlim(float(np.min(particles)) * 0.92, x_max)
    ax.set_ylim(*_padded_ylim(np.concatenate([step_ms, fitted]), pad=0.12))
    ax.grid(True, axis="y", color="#e5e7eb", linewidth=0.8)
    ax.legend(frameon=False, loc="lower right")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_throughput_model(rows: list[dict[str, Any]], output_path: Path) -> Path:
    """Paper-facing world-throughput model, bounded to the measured particle regime."""
    particles, step_ms, a, b = _step_time_fit(rows, max_particles=5000.0)
    measured = particles * 1000.0 / step_ms
    asymptote = 1000.0 / b if b > 0 else float("inf")
    knee = a / b if b > 0 else 0.0
    x_max = _particle_axis_limit(particles)
    grid = np.linspace(float(np.min(particles)), x_max, 200)
    model = grid * 1000.0 / (a + b * grid)
    show_knee = 0 < knee <= x_max

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 11})
    fig, ax = plt.subplots(figsize=(6.8, 4.2), layout="constrained")
    ax.plot(grid, model, color="#2563eb", linewidth=2.0, label="Fitted model")
    ax.scatter(particles, measured, s=42, color="#111827", zorder=3, label="Measured")
    if np.isfinite(asymptote):
        ax.axhline(asymptote, color="#9ca3af", linestyle="--", linewidth=1.2)
    if show_knee:
        ax.axvline(knee, color="#059669", linestyle=":", linewidth=1.2)

    annotation = f"ceiling: {asymptote:,.0f} world steps/s"
    if show_knee:
        annotation += f"\nknee: {knee:,.0f} particles"
    else:
        annotation += f"\nknee beyond plotted range ({knee:,.0f})"
    ax.text(
        0.03,
        0.97,
        annotation,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9.5,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#e5e7eb"},
    )

    ax.set_title("Single-GPU simulation throughput model")
    ax.set_xlabel("Number of particles")
    ax.set_ylabel("World steps / second")
    ax.set_xlim(float(np.min(particles)) * 0.92, x_max)
    y_values = model
    if np.isfinite(asymptote) and asymptote < np.max(model) * 1.35:
        y_values = np.concatenate([model, np.array([asymptote])])
    ax.set_ylim(*_padded_ylim(np.concatenate([measured, y_values]), pad=0.12))
    ax.grid(True, axis="y", color="#e5e7eb", linewidth=0.8)
    ax.legend(frameon=False, loc="lower right")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def plot_speedup(rows: list[dict[str, Any]], output_path: Path, *, xlabel: str = "Number of nodes") -> Path:
    """Speedup and parallel efficiency vs node count, against the ideal linear line."""
    by_n: dict[float, list[float]] = {}
    for row in rows:
        t = _num(row, "throughput_steps_per_s")
        if t > 0:
            by_n.setdefault(_num(row, "num_workers"), []).append(t)
    points = sorted(by_n.items())
    if len(points) < 2:
        raise ValueError("need >=2 distinct node counts for a speedup plot")
    nodes = np.array([p[0] for p in points])
    thru = np.array([float(np.mean(p[1])) for p in points])
    speedup = thru / thru[0]                      # relative to the smallest node count
    efficiency = speedup / (nodes / nodes[0]) * 100.0

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    fig, (ax_s, ax_e) = plt.subplots(1, 2, figsize=(10.0, 4.4), layout="constrained")

    ax_s.plot(nodes, nodes / nodes[0], color="#9ca3af", linestyle="--", linewidth=1.4, label="ideal (linear)")
    ax_s.plot(nodes, speedup, marker="o", color="#111827", linewidth=1.8, label="measured")
    ax_s.set_title("Speedup")
    ax_s.set_xlabel(xlabel)
    ax_s.set_ylabel(f"Speedup (× over {int(nodes[0])})")
    ax_s.set_xticks(nodes)
    ax_s.grid(True, axis="y", color="#e5e7eb", linewidth=0.8)
    ax_s.legend(frameon=False)

    ax_e.axhline(100.0, color="#9ca3af", linestyle="--", linewidth=1.4, label="ideal (100%)")
    ax_e.plot(nodes, efficiency, marker="o", color="#2563eb", linewidth=1.8)
    ax_e.set_title("Parallel efficiency")
    ax_e.set_xlabel(xlabel)
    ax_e.set_ylabel("Efficiency (%)")
    ax_e.set_xticks(nodes)
    ax_e.set_ylim(0, 110)
    ax_e.grid(True, axis="y", color="#e5e7eb", linewidth=0.8)
    ax_e.legend(frameon=False)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


# Sweep-level custom plots: name -> (function, output filename).
SWEEP_PLOTS = {
    "mujoco-backends": (plot_mujoco_backends, "throughput_mujoco_backends.png"),
    "mujoco-backend-summary": (plot_mujoco_backend_summary, "mujoco_backend_summary.png"),
    "mujoco-backend-speedup": (plot_mujoco_backend_speedup, "mujoco_backend_speedup.png"),
    "mujoco-backend-resources": (plot_mujoco_backend_resources, "mujoco_backend_resources.png"),
    "throughput-model": (plot_throughput_model, "throughput_model.png"),
    "steptime-fit": (plot_steptime_fit, "steptime_fit.png"),
    "speedup": (plot_speedup, "speedup_efficiency.png"),
}


def render_sweep_plot(plot: str, sweep: Path, output_path: Path | None = None) -> Path:
    fn, filename = SWEEP_PLOTS[plot]
    rows = load_rows(sweep)
    out = output_path or (sweep if sweep.is_dir() else sweep.parent) / filename
    return fn(rows, out)


def render_any(plot: str, target: Path, output_path: Path | None = None) -> Path:
    """Dispatch any plot name to its renderer (sweep- or run-level)."""
    if plot in RUN_PLOTS:
        return render_run(plot, target, output_path)
    if plot in SWEEP_PLOTS:
        return render_sweep_plot(plot, target, output_path)
    if plot == "resources":
        return render_resources(target, output_path)
    return render(plot, target, output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("plot", choices=list(PLOTS) + ["resources"] + list(SWEEP_PLOTS) + list(RUN_PLOTS))
    parser.add_argument(
        "target", type=Path,
        help="sweep dir / summary.jsonl for throughput plots; run dir / result.json for per-run plots",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    print(render_any(args.plot, args.target, args.out))


if __name__ == "__main__":
    main()
