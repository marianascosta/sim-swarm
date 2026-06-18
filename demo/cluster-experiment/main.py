"""Cluster-scale mass estimation demo.

This demo is intentionally self-contained under ``demo/cluster-experiment``.
It builds a contact-heavy MuJoCo scene, runs a mass-estimation particle filter
on Ray/Warp with 1, 2, and 4 full-GPU actors, persists every run, and generates
all plots automatically.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import socket
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")
os.environ.setdefault("PYSIMBAY_RESOURCE_SAMPLING", "1")

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEMO_DIR = Path(__file__).resolve().parent
SCENE_DIR = DEMO_DIR / "scene"
RESULTS_DIR = DEMO_DIR / "results"
LOCAL_MODEL = SCENE_DIR / "scene_cluster.xml"
PROPS_XML = SCENE_DIR / "props_cluster.xml"

sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pysimbay import Backend, Scene, Step, run  # noqa: E402
from pysimbay.examples.mass import MassProblem  # noqa: E402
from pysimbay.kinematics.franka import FrankaKinematics  # noqa: E402
from pysimbay.kinematics.grasp import plan_grab_and_lift  # noqa: E402
from pysimbay.kinematics.trajectory import plan_joints_trajectory  # noqa: E402
from pysimbay.robot.mujoco import MujocoRobot  # noqa: E402
from pysimbay.utils.mujoco_utils import load_mujoco_model, modify_object_properties  # noqa: E402

GIB = 1.0 / (1024.0 * 1024.0 * 1024.0)


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    actors: int
    particles: int
    particles_per_actor: int
    execution: str
    device: str
    steps: int
    substeps: int
    true_mass: float
    min_mass: float
    max_mass: float
    mass_sigma: float
    clutter_bodies: int
    ray_address: str
    local_model: str
    worker_model: str
    placement_strategy: str = "SPREAD"
    gpus_per_actor: float = 1.0
    cpus_per_actor: float = 1.0
    nconmax: int = 2048
    njmax: int = 16000
    nccdmax: int = 2048
    naccdmax: int = 16000
    ccd_iterations: int = 50

    @property
    def label(self) -> str:
        return f"{self.name}_g{self.actors}_p{self.particles}"


def write_contact_scene(clutter_bodies: int, object_mass: float) -> None:
    """Write the contact-heavy props XML inside this demo folder.

    The extra bodies are primitive boxes with free joints. They create solver and
    contact work without loading extra mesh assets, so the scene is compute-heavy
    rather than memory-heavy.
    """
    rows = max(1, int(math.sqrt(clutter_bodies)))
    spacing = 0.038
    center_x, center_y = 0.55, 0.15
    bodies: list[str] = []
    for i in range(int(clutter_bodies)):
        row, col = divmod(i, rows)
        x = center_x + (col - rows / 2) * spacing
        y = center_y + (row - rows / 2) * spacing
        # Leave a small clear pocket around the grasped object.
        if abs(x - center_x) < 0.055 and abs(y - center_y) < 0.055:
            x += 0.11
        z = 0.055 + 0.004 * ((row + col) % 3)
        sx = 0.010 + 0.002 * (i % 3)
        sy = 0.012 + 0.002 * ((i + 1) % 3)
        sz = 0.010 + 0.001 * ((i + 2) % 4)
        material = "clutter_blue" if i % 2 else "clutter_red"
        bodies.append(
            f"""
    <body name="clutter_{i:03d}" pos="{x:.4f} {y:.4f} {z:.4f}">
      <freejoint/>
      <geom type="box" size="{sx:.4f} {sy:.4f} {sz:.4f}"
            material="{material}" mass="0.012"
            condim="6" friction="1.4 0.05 0.002"/>
    </body>""".rstrip()
        )

    text = f"""<mujoco model="cluster_experiment_props">
  <asset>
    <material name="object_green" rgba="0.05 0.75 0.20 0.65"/>
    <material name="clutter_blue" rgba="0.1 0.25 0.85 0.55"/>
    <material name="clutter_red" rgba="0.8 0.1 0.1 0.55"/>
    <material name="tray_gray" rgba="0.25 0.25 0.28 1"/>
  </asset>

  <worldbody>
    <body name="object" pos="0.55 0.15 0.041">
      <freejoint/>
      <geom type="box" size="0.035 0.035 0.035" pos="0 0 0"
            material="object_green" mass="{object_mass:.6f}"
            condim="6" friction="1.2 0.05 0.002"/>
    </body>

    <body name="tray" pos="0.55 0.15 0.025">
      <geom name="tray_base" type="box" size="0.24 0.24 0.012" pos="0 0 -0.012"
            material="tray_gray" mass="0" contype="1" conaffinity="1"/>
      <geom name="tray_wall_n" type="box" size="0.25 0.008 0.035" pos="0 0.25 0.02"
            material="tray_gray" mass="0" contype="1" conaffinity="1"/>
      <geom name="tray_wall_s" type="box" size="0.25 0.008 0.035" pos="0 -0.25 0.02"
            material="tray_gray" mass="0" contype="1" conaffinity="1"/>
      <geom name="tray_wall_e" type="box" size="0.008 0.25 0.035" pos="0.25 0 0.02"
            material="tray_gray" mass="0" contype="1" conaffinity="1"/>
      <geom name="tray_wall_w" type="box" size="0.008 0.25 0.035" pos="-0.25 0 0.02"
            material="tray_gray" mass="0" contype="1" conaffinity="1"/>
    </body>
{chr(10).join(bodies)}
  </worldbody>
</mujoco>
"""
    PROPS_XML.write_text(text)


def build_control_robot(config: ExperimentConfig) -> MujocoRobot:
    model, data = load_mujoco_model(config.local_model)
    modify_object_properties(model, data, "object", {
        "mass": config.true_mass,
        "friction": [1.2, 0.05, 0.002],
    })
    return MujocoRobot(model, data, dt=0.005, viewer=None)


def build_pickup_and_measurement_steps(
    robot: MujocoRobot,
    *,
    steps: int,
) -> tuple[list[dict[str, Any]], list[Step]]:
    FrankaKinematics.configure(str(SCENE_DIR / "fr3v2_nohand.xml"), "gripper")
    object_pos = np.asarray([0.55, 0.15, 0.041], dtype=float)
    grab_controls, _ = plan_grab_and_lift(
        robot.get_joints_pos(),
        object_pos,
        lift_height=0.12,
        dt=robot.dt,
        max_velocity=2.2,
        settle_time=0.6,
        close_time=0.35,
        hold_time=0.0,
    )

    current_joints = np.asarray(grab_controls[-1]["joints"], dtype=float)
    current_pos, _ = FrankaKinematics.forward(current_joints)
    target_pos = current_pos + np.array([0.0, 0.14, 0.12])
    forward_quat = np.array([0.5, 0.5, 0.5, 0.5])
    target_joints = FrankaKinematics.inverse(current_joints, target_pos, forward_quat)[:7]
    present = plan_joints_trajectory(current_joints, target_joints, max_velocity=0.45, dt=robot.dt)
    present_controls = [{"joints": q[:7].tolist(), "gripper": 0.0} for q in present]

    n_measure = min(int(steps), len(present_controls))
    warmup_controls = grab_controls + (present_controls[:-n_measure] if n_measure else present_controls)
    measurement = [Step(control=c) for c in (present_controls[-n_measure:] if n_measure else [])]
    return warmup_controls, measurement


def run_control_warmup(robot: MujocoRobot, controls: list[dict[str, Any]]) -> None:
    import mujoco

    for control in controls:
        robot.apply_control(control)
        mujoco.mj_step(robot.model, robot.data)


def build_backend(config: ExperimentConfig) -> Backend:
    return Backend(
        particles=config.particles,
        execution=config.execution,
        physics="warp",
        device=config.device,
        num_actors=config.actors,
        gpus_per_actor=config.gpus_per_actor,
        cpus_per_actor=config.cpus_per_actor,
        ray_address=config.ray_address,
        placement_strategy=config.placement_strategy,
        runtime_env={
            "working_dir": str(DEMO_DIR),
            "py_modules": [str(PROJECT_ROOT / "src" / "pysimbay")],
            "excludes": [
                "results/**",
                "__pycache__/**",
                "scene/*Task_Board*.stl",
                "scene/assets/*Task_Board*.stl",
                "scene/*task_board*.stl",
                "scene/assets/*task_board*.stl",
            ],
            "pip": [f"numpy=={np.__version__}"],
            "env_vars": {
                "PYTHONUNBUFFERED": "1",
                "PYSIMBAY_RESOURCE_SAMPLING": "1",
                "MUJOCO_GL": os.environ.get("MUJOCO_GL", "egl"),
                "PYOPENGL_PLATFORM": os.environ.get("PYOPENGL_PLATFORM", "egl"),
            },
        },
        substeps=config.substeps,
        nconmax=config.nconmax,
        njmax=config.njmax,
        nccdmax=config.nccdmax,
        naccdmax=config.naccdmax,
        ccd_iterations=config.ccd_iterations,
    )


def run_one(config: ExperimentConfig, output_dir: Path) -> dict[str, Any]:
    run_dir = output_dir / config.label
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(asdict(config), indent=2, sort_keys=True))

    print(f"[run] {config.label}: particles={config.particles} actors={config.actors}", flush=True)
    write_contact_scene(config.clutter_bodies, config.true_mass)
    robot = build_control_robot(config)
    try:
        warmup_controls, measurement_steps = build_pickup_and_measurement_steps(robot, steps=config.steps)
        print(f"[run] pickup controls={len(warmup_controls)} measurement steps={len(measurement_steps)}", flush=True)
        run_control_warmup(robot, warmup_controls)

        scene = Scene(
            model=config.worker_model,
            object_props={"mass": config.true_mass},
            dt=robot.dt,
            object_body="object",
        )
        backend = build_backend(config)
        problem = MassProblem(
            prior=(config.min_mass, config.max_mass),
            sensor="torque_y",
            sigma=config.mass_sigma,
            resample_ess_ratio=0.5,
        )

        started = time.perf_counter()
        result = run(problem=problem, steps=measurement_steps, backend=backend, scene=scene, robot=robot)
        duration_s = time.perf_counter() - started
        row = summarize_result(config, result, duration_s)
        row["status"] = "ok"
    except Exception as exc:  # noqa: BLE001 - persist failure and continue sweep
        row = {
            "status": "error",
            "config": asdict(config),
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
        print(f"[run] FAILED {config.label}: {row['error']}", flush=True)
    finally:
        viewer = getattr(robot, "viewer", None)
        if viewer is not None:
            viewer.close()

    (run_dir / "result.json").write_text(json.dumps(json_safe(row), indent=2, sort_keys=True))
    return row


def summarize_result(config: ExperimentConfig, result: Any, duration_s: float) -> dict[str, Any]:
    estimate = float(np.asarray(result.estimate).reshape(-1)[0])
    wall_ms = [float(v) for v in result.inference_loop_wall_times_ms]
    median_wall_ms = float(np.median(wall_ms)) if wall_ms else 0.0
    steps_per_s = 1000.0 / median_wall_ms if median_wall_ms > 0 else 0.0
    return {
        "config": asdict(config),
        "estimated_mass": estimate,
        "true_mass": config.true_mass,
        "abs_error": abs(estimate - config.true_mass),
        "duration_s": float(duration_s),
        "median_wall_time_ms": median_wall_ms,
        "steps_per_s": steps_per_s,
        "world_steps_per_s": steps_per_s * config.particles,
        "estimate": json_safe(result.estimate),
        "particles": json_safe(result.particles),
        "weights": json_safe(result.weights),
        "history": json_safe(result.history),
        "metrics": json_safe(result.metrics),
        "metrics_history": json_safe(result.metrics_history),
        "resources": json_safe(result.resources),
        "driver": {
            "hostname": socket.gethostname(),
        },
        "inference_loop_wall_times_ms": wall_ms,
        "inference_loop_stage_times_ms": json_safe(result.inference_loop_stage_times_ms),
    }


def json_safe(value: Any) -> Any:
    if hasattr(value, "as_dict"):
        return json_safe(value.as_dict())
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def load_successful_runs(output_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(output_dir.glob("*/result.json")):
        row = json.loads(path.read_text())
        if row.get("status") == "ok":
            row["_run_dir"] = str(path.parent)
            rows.append(row)
    return rows


def worker_series(row: dict[str, Any]) -> list[dict[str, Any]]:
    resources = row.get("resources") or {}
    workers = resources.get("workers") or []
    placement = resources.get("placement") or []
    config = row["config"]
    shard = config["particles"] / max(1, config["actors"])
    series = []
    if "snapshots" in resources:
        driver = row.get("driver") or {}
        driver_name = driver.get("hostname") or "local"
        return [{
            "label": f"local {driver_name}",
            "node": driver_name,
            "shard_id": 0,
            "shard_particles": float(config["particles"]),
            "snapshots": resources.get("snapshots") or [],
        }]
    controller = resources.get("controller")
    if isinstance(controller, dict):
        driver = row.get("driver") or {}
        driver_name = driver.get("hostname") or "driver"
        series.append({
            "label": f"driver {driver_name}",
            "node": driver_name,
            "shard_id": None,
            "shard_particles": 0.0,
            "snapshots": controller.get("snapshots") or [],
        })
    for index, worker in enumerate(workers):
        place = placement[index] if index < len(placement) else {}
        node = place.get("node_ip") or place.get("node_id") or f"worker-{index}"
        series.append({
            "label": f"node {node} / shard {index}",
            "node": node,
            "shard_id": index,
            "shard_particles": shard,
            "snapshots": worker.get("snapshots") or [],
        })
    return series


def plot_resampling_trace(row: dict[str, Any], plot_dir: Path) -> Path:
    metrics = row.get("metrics_history") or []
    history = row.get("history") or {}
    estimates = history.get("estimates") or []
    n = len(metrics)
    steps = np.arange(n)
    ess = np.asarray([m.get("ess_ratio", 0.0) for m in metrics], dtype=float)
    resampled = np.asarray([bool(m.get("resampled", False)) for m in metrics])
    truth = float(row.get("true_mass", 0.0))
    est_ys = np.asarray(estimates, dtype=float).reshape(n, -1)[:, 0] if len(estimates) == n else np.array([])

    fig, ax1 = plt.subplots(figsize=(9.0, 4.4), layout="constrained")
    ax1.plot(steps, ess, color="#2563eb", linewidth=1.8, label="ESS ratio")
    ax1.axhline(0.5, color="#111827", linestyle="--", linewidth=1.0, alpha=0.6, label="threshold (0.5)")
    if resampled.any():
        ax1.plot(steps[resampled], ess[resampled], "o", color="#dc2626", markersize=5,
                 markerfacecolor="none", markeredgewidth=1.5, label="resampled")
    else:
        ax1.plot([], [], "o", color="#dc2626", markersize=5,
                 markerfacecolor="none", markeredgewidth=1.5, label="resampled")
    ax1.set_ylim(-0.05, 1.05)
    ax1.set_xlabel("Filter step")
    ax1.set_ylabel("ESS ratio")
    ax1.grid(True, axis="y", color="#e5e7eb", linewidth=0.8)

    if est_ys.size == n:
        ax2 = ax1.twinx()
        ax2.plot(steps, est_ys, color="#059669", linewidth=1.4, alpha=0.7, label="estimate")
        ax2.axhline(truth, color="#059669", linestyle=":", linewidth=1.0, alpha=0.5, label=f"true {truth:.3f}")
        ax2.set_ylabel("Estimated mass (kg)", color="#059669")
        ax2.tick_params(axis="y", labelcolor="#059669")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels() if est_ys.size == n else ([], [])
    fig.legend(lines1 + lines2, labels1 + labels2, loc="outside lower center", ncols=4, frameon=False, fontsize=8)

    fig.suptitle(f"ESS ratio and resampling events: {row['config']['name']}", fontsize=12)
    output = plot_dir / f"resampling_{row['config']['name']}.png"
    fig.savefig(output, dpi=220)
    plt.close(fig)
    return output


def plot_stage_tradeoff(row: dict[str, Any], plot_dir: Path) -> Path:
    metrics = row.get("metrics_history") or []
    history = row.get("history") or {}
    estimates = history.get("estimates") or []
    n = len(metrics)
    y = np.arange(n)[::-1]
    stage_keys = ["predict_time_ms", "likelihood_time_ms", "normalize_time_ms", "resample_time_ms"]
    stage_labels = ["Predict", "Estimate", "Normalize", "Resample"]
    stage_colors = ["#2563eb", "#059669", "#d97706", "#dc2626"]
    stages = {k: np.asarray([m.get(k, 0.0) for m in metrics], dtype=float) for k in stage_keys}
    truth = float(row.get("true_mass", 0.0))
    est_ys = np.asarray(estimates, dtype=float).reshape(n, -1)[:, 0] if len(estimates) == n else np.array([])

    bar_width = 0.7
    fig, ax1 = plt.subplots(figsize=(9.0, max(2.5, n * 0.35) + 1.2), layout="constrained")
    left = np.zeros(n)
    for key, label, color in zip(stage_keys, stage_labels, stage_colors):
        vals = stages[key]
        ax1.barh(y, vals, bar_width, left=left, label=label, color=color, alpha=0.8)
        left += vals

    ax1.set_xlabel("Stage wall time (ms)")
    ax1.set_ylabel("Filter step")
    ax1.set_yticks(y)
    ax1.set_yticklabels([str(i) for i in range(n)])
    ax1.set_ylim(-0.6, n - 0.4)
    ax1.grid(True, axis="x", color="#e5e7eb", linewidth=0.8)
    ax1.invert_yaxis()

    if est_ys.size == n:
        ax2 = ax1.twiny()
        ax2.plot(est_ys, y, color="#111827", linewidth=2.0, marker="o", markersize=3.5, label="estimate")
        ax2.axvline(truth, color="#111827", linestyle="--", linewidth=1.0, alpha=0.5, label=f"true {truth:.3f}")
        ax2.set_xlabel("Estimated mass (kg)")
        ax2.xaxis.set_label_position("top")
        ax2.xaxis.tick_top()
        lines2, labels2 = ax2.get_legend_handles_labels()
    else:
        lines2, labels2 = [], []

    lines1, labels1 = ax1.get_legend_handles_labels()
    fig.legend(lines1 + lines2, labels1 + labels2, loc="outside lower center", ncols=5, frameon=False, fontsize=8)
    fig.suptitle(f"Stage time per filter step (no setup/orchestration): {row['config']['name']}", fontsize=12)
    output = plot_dir / f"stage_tradeoff_{row['config']['name']}.png"
    fig.savefig(output, dpi=220)
    plt.close(fig)
    return output


def plot_posterior_uncertainty(row: dict[str, Any], plot_dir: Path) -> Path:
    metrics = row.get("metrics_history") or []
    history = row.get("history") or {}
    estimates = history.get("estimates") or []
    n = len(metrics)

    fig, ax = plt.subplots(figsize=(9.0, 4.4), layout="constrained")

    if n > 0:
        steps = np.arange(n)
        mean_vals = np.asarray([
            float(m.get("estimate_mean", [0.0])[0])
            for m in metrics
        ], dtype=float)
        std_vals = np.asarray([
            float(m.get("estimate_std", [0.0])[0])
            for m in metrics
        ], dtype=float)

        ax.plot(steps, mean_vals, color="#2563eb", linewidth=2.5, label="Posterior mean")
        ax.fill_between(steps, mean_vals - 2.0 * std_vals, mean_vals + 2.0 * std_vals,
                        color="#2563eb", alpha=0.12, label="95% confidence (2σ)")
        ax.fill_between(steps, mean_vals - std_vals, mean_vals + std_vals,
                        color="#2563eb", alpha=0.22, label="66% confidence (1σ)")

    if estimates:
        est_ys = np.asarray(estimates, dtype=float).reshape(len(estimates), -1)[:, 0]
        ax.plot(np.arange(len(est_ys)), est_ys, color="#dc2626", linewidth=0.9,
                marker="o", markersize=2.8, label="Point estimates")

    truth = float(row.get("true_mass", 0.0))
    ax.axhline(truth, color="#111827", linestyle="--", linewidth=1.3,
               label=f"True mass {truth:.3f} kg")

    ax.set_xlabel("Filter step")
    ax.set_ylabel("Estimated mass (kg)")
    ax.set_title(f"Posterior uncertainty: {row['config']['name']}")
    ax.grid(True, axis="y", color="#e5e7eb", linewidth=0.8)
    ax.legend(frameon=False, fontsize=8)

    output = plot_dir / f"posterior_uncertainty_{row['config']['name']}.png"
    fig.savefig(output, dpi=220)
    plt.close(fig)
    return output


def plot_weight_diagnostics(row: dict[str, Any], plot_dir: Path) -> Path:
    metrics = row.get("metrics_history") or []
    n = len(metrics)
    weight_entropy = np.asarray([m.get("weight_entropy", 0.0) for m in metrics], dtype=float)
    weight_max = np.asarray([m.get("weight_max", 0.0) for m in metrics], dtype=float)
    num_zero = np.asarray([m.get("num_zero_likelihood_particles", 0) for m in metrics], dtype=float)
    extinction_resets = [i for i, m in enumerate(metrics) if m.get("extinction_reset", False)]
    N = row.get("config", {}).get("particles", 500)
    uniform_entropy = math.log(N)
    steps = np.arange(n)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.0, 6.0), layout="constrained", sharex=True)
    color_e = "#2563eb"
    color_m = "#dc2626"
    ax1.plot(steps, weight_entropy, color=color_e, linewidth=1.8, label="Weight entropy")
    ax1.axhline(uniform_entropy, color=color_e, linestyle="--", linewidth=1.0, alpha=0.6,
                label=f"Uniform (log({N})={uniform_entropy:.2f})")
    ax1.set_ylabel("Weight entropy", color=color_e)
    ax1.tick_params(axis="y", colors=color_e)
    ax1b = ax1.twinx()
    ax1b.plot(steps, weight_max, color=color_m, linewidth=1.8, label="Max weight")
    ax1b.set_ylabel("Max weight", color=color_m)
    ax1b.tick_params(axis="y", colors=color_m)
    for i in extinction_resets:
        ax1.axvline(i, color="#d97706", linestyle=":", linewidth=1.2, alpha=0.8)
    l1, la1 = ax1.get_legend_handles_labels()
    l2, la2 = ax1b.get_legend_handles_labels()
    ax1.legend(l1 + l2, la1 + la2, loc="upper right", frameon=False, fontsize=8)

    ax2.bar(steps, num_zero, color="#d97706", alpha=0.8, width=0.8)
    ax2.set_xlabel("Filter step")
    ax2.set_ylabel("Zero-likelihood particles")
    ax2.grid(True, axis="y", color="#e5e7eb", linewidth=0.8)

    fig.suptitle(f"Weight diagnostics: {row['config']['name']}", fontsize=12)
    output = plot_dir / f"weight_diagnostics_{row['config']['name']}.png"
    fig.savefig(output, dpi=220)
    plt.close(fig)
    return output


def plot_all(output_dir: Path) -> list[Path]:
    rows = load_successful_runs(output_dir)
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for row in rows:
        paths.append(plot_resource_run(row, plot_dir))
        paths.append(plot_wall_clock_run(row, plot_dir))
        paths.append(plot_steps_per_second_run(row, plot_dir))
        paths.append(plot_resampling_trace(row, plot_dir))
        paths.append(plot_stage_tradeoff(row, plot_dir))
        paths.append(plot_weight_diagnostics(row, plot_dir))
        paths.append(plot_posterior_uncertainty(row, plot_dir))
    if rows:
        paths.append(plot_mass_estimation(rows, plot_dir))
        paths.append(plot_scaling_summary(rows, plot_dir))
        if len(set(r["config"]["actors"] for r in rows)) > 1:
            paths.append(plot_strong_scaling(rows, plot_dir))
        if len(set(r["true_mass"] for r in rows)) > 1:
            paths.append(plot_accuracy_sweep(rows, plot_dir))
        n_particles = set(r["config"]["particles"] for r in rows)
        if all(r["config"]["actors"] == 1 for r in rows) and len(n_particles) > 1:
            paths.append(plot_particle_sweep(rows, plot_dir))
    return paths


def resource_x_axis(row: dict[str, Any], snapshots: list[dict[str, Any]]) -> tuple[np.ndarray, bool]:
    if not snapshots:
        return np.asarray([], dtype=float), False
    if "elapsed_s" in snapshots[0]:
        return (
            np.asarray([float(s.get("elapsed_s", i)) for i, s in enumerate(snapshots)]),
            True,
        )
    duration_s = float(row.get("duration_s") or 0.0)
    if duration_s > 0.0 and len(snapshots) > 1:
        return np.linspace(0.0, duration_s, len(snapshots)), True
    return np.arange(len(snapshots), dtype=float), False


def plot_resource_run(row: dict[str, Any], plot_dir: Path) -> Path:
    series = worker_series(row)
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.0), layout="constrained")
    panels = [
        ("cpu_utilization_pct", "CPU utilization", "CPU (%)", 1.0),
        ("cpu_memory_bytes", "RAM used", "RAM (GiB)", GIB),
        ("gpu_utilization_pct", "GPU utilization", "GPU (%)", 1.0),
        ("gpu_memory_used_bytes", "VRAM used", "VRAM (GiB)", GIB),
    ]
    for ax, (key, title, ylabel, scale) in zip(axes.flat, panels):
        total_by_sample: dict[int, float] = {}
        has_time_axis = False
        for item in series:
            snaps = item["snapshots"]
            xs, item_has_time_axis = resource_x_axis(row, snaps)
            has_time_axis = has_time_axis or item_has_time_axis
            ys = np.asarray([float(s.get(key, 0.0) or 0.0) * scale for s in snaps])
            if ys.size:
                ax.plot(xs, ys, linewidth=1.4, alpha=0.85, label=item["label"])
                for sample_idx, y in enumerate(ys):
                    total_by_sample[sample_idx] = total_by_sample.get(sample_idx, 0.0) + float(y)
        if total_by_sample:
            sample_indexes = sorted(total_by_sample)
            xs = np.asarray(sample_indexes, dtype=float)
            ys = np.asarray([total_by_sample[i] for i in sample_indexes])
            base = series[0]["snapshots"] if series else []
            base_xs, base_has_time_axis = resource_x_axis(row, base)
            if base_has_time_axis:
                has_time_axis = True
                xs = np.asarray([
                    float(base_xs[i]) if i < len(base_xs) else float(i)
                    for i in sample_indexes
                ])
            ax.plot(xs, ys, color="#111827", linewidth=2.2, label="total")
        ax.set_title(title)
        ax.set_xlabel("Elapsed time (s)" if has_time_axis else "Resource sample")
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", color="#e5e7eb", linewidth=0.8)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False, fontsize=8)
    fig.suptitle(f"Resource usage by node: {row['config']['name']}", fontsize=12)
    output = plot_dir / f"resources_{row['config']['name']}.png"
    fig.savefig(output, dpi=220)
    plt.close(fig)
    return output


def plot_wall_clock_run(row: dict[str, Any], plot_dir: Path) -> Path:
    wall_ms = np.asarray(row.get("inference_loop_wall_times_ms") or [], dtype=float)
    steps = np.arange(1, wall_ms.size + 1)
    fig, ax = plt.subplots(figsize=(8.0, 4.4), layout="constrained")
    if wall_ms.size:
        ax.plot(steps, wall_ms, color="#111827", linewidth=1.8, label="total barrier")
        ax.axhline(float(np.median(wall_ms)), color="#2563eb", linestyle="--", linewidth=1.2,
                   label=f"median {np.median(wall_ms):.1f} ms")
    nodes = ", ".join(item["node"] for item in worker_series(row)) or "unknown"
    ax.text(0.02, 0.96, f"nodes: {nodes}", transform=ax.transAxes, va="top", fontsize=9,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#e5e7eb"})
    ax.set_title(f"Wall-clock time per filter step: {row['config']['name']}")
    ax.set_xlabel("Filter step")
    ax.set_ylabel("Wall-clock time (ms)")
    ax.grid(True, axis="y", color="#e5e7eb", linewidth=0.8)
    ax.legend(frameon=False)
    output = plot_dir / f"wall_clock_{row['config']['name']}.png"
    fig.savefig(output, dpi=220)
    plt.close(fig)
    return output


def plot_steps_per_second_run(row: dict[str, Any], plot_dir: Path) -> Path:
    wall_ms = np.asarray(row.get("inference_loop_wall_times_ms") or [], dtype=float)
    steps = np.arange(1, wall_ms.size + 1)
    filter_steps_s = np.where(wall_ms > 0, 1000.0 / wall_ms, 0.0)
    fig, ax = plt.subplots(figsize=(8.0, 4.4), layout="constrained")
    for item in worker_series(row):
        if float(item["shard_particles"]) <= 0.0:
            continue
        ax.plot(
            steps,
            filter_steps_s * float(item["shard_particles"]),
            linewidth=1.3,
            alpha=0.85,
            label=item["label"],
        )
    ax.plot(
        steps,
        filter_steps_s * float(row["config"]["particles"]),
        color="#111827",
        linewidth=2.2,
        label="total",
    )
    ax.set_title(f"Simulated world steps per second: {row['config']['name']}")
    ax.set_xlabel("Filter step")
    ax.set_ylabel("World steps / second")
    ax.grid(True, axis="y", color="#e5e7eb", linewidth=0.8)
    ax.legend(frameon=False, fontsize=8)
    output = plot_dir / f"steps_per_second_{row['config']['name']}.png"
    fig.savefig(output, dpi=220)
    plt.close(fig)
    return output


def plot_mass_estimation(rows: list[dict[str, Any]], plot_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8.0, 4.6), layout="constrained")
    truth = float(rows[0]["true_mass"])
    for row in rows:
        estimates = row.get("history", {}).get("estimates") or []
        if not estimates:
            continue
        ys = np.asarray(estimates, dtype=float).reshape(len(estimates), -1)[:, 0]
        ax.plot(np.arange(len(ys)), ys, linewidth=1.6, label=row["config"]["name"])
    ax.axhline(truth, color="#111827", linestyle="--", linewidth=1.3, label=f"true mass {truth:.3f} kg")
    ax.set_title("Mass estimate convergence")
    ax.set_xlabel("Filter record")
    ax.set_ylabel("Estimated mass (kg)")
    ax.grid(True, axis="y", color="#e5e7eb", linewidth=0.8)
    ax.legend(frameon=False, fontsize=8)
    output = plot_dir / "mass_estimation.png"
    fig.savefig(output, dpi=220)
    plt.close(fig)
    return output


def plot_strong_scaling(rows: list[dict[str, Any]], plot_dir: Path) -> Path:
    sorted_rows = sorted(rows, key=lambda r: r["config"]["actors"])
    actors = np.asarray([r["config"]["actors"] for r in sorted_rows], dtype=float)
    duration = np.asarray([r["duration_s"] for r in sorted_rows], dtype=float)
    base_duration = duration[0]
    speedup = base_duration / duration
    efficiency = speedup / actors

    fig, ax1 = plt.subplots(figsize=(8.0, 4.6), layout="constrained")
    ax1.bar(np.arange(len(actors)), duration, color="#2563eb", alpha=0.8, label="Duration")
    ax1.set_xlabel("GPU actors")
    ax1.set_ylabel("End-to-end duration (s)", color="#2563eb")
    ax1.tick_params(axis="y", labelcolor="#2563eb")
    ax1.set_xticks(np.arange(len(actors)), [f"{int(a)}" for a in actors])

    ax2 = ax1.twinx()
    ax2.plot(np.arange(len(actors)), speedup, color="#111827", marker="o", linewidth=1.8, label="Speedup")
    ax2.plot(np.arange(len(actors)), actors, color="#111827", linestyle="--", linewidth=1.0, alpha=0.5, label="Ideal")
    ax2.set_ylabel("Speedup", color="#111827")
    ax2.tick_params(axis="y", labelcolor="#111827")

    for i, (a, dur, sp, eff) in enumerate(zip(actors, duration, speedup, efficiency)):
        ax1.text(i, dur, f"{dur:.0f}s", ha="center", va="bottom", fontsize=7)
        ax2.annotate(f"{eff*100:.0f}%", xy=(i, sp), xytext=(i, sp + 0.15),
                     ha="center", fontsize=7, color="#059669")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    fig.legend(lines1 + lines2, labels1 + labels2, loc="outside lower center", ncols=3, frameon=False, fontsize=8)
    fig.suptitle("Strong scaling: fixed problem size", fontsize=12)
    output = plot_dir / "strong_scaling.png"
    fig.savefig(output, dpi=220)
    plt.close(fig)
    return output


def plot_accuracy_sweep(rows: list[dict[str, Any]], plot_dir: Path) -> Path:
    true_masses = np.asarray([r["true_mass"] for r in rows], dtype=float)
    est_masses = np.asarray([r["estimated_mass"] for r in rows], dtype=float)

    fig, ax = plt.subplots(figsize=(8.0, 4.6), layout="constrained")
    ax.scatter(true_masses, est_masses, color="#2563eb", alpha=0.7, s=30, label="Estimates")

    mass_range = [min(true_masses.min(), est_masses.min()) * 0.95,
                  max(true_masses.max(), est_masses.max()) * 1.05]
    ax.plot(mass_range, mass_range, color="#111827", linestyle="--", linewidth=1.0, alpha=0.5, label="y = x")

    unique_masses = sorted(set(true_masses))
    for um in unique_masses:
        mask = true_masses == um
        if mask.sum() > 1:
            mean = est_masses[mask].mean()
            std = est_masses[mask].std()
            ax.errorbar(um, mean, yerr=std, fmt="none", color="#dc2626", capsize=3, capthick=1.2, ecolor="#dc2626")

    ax.set_xlabel("True mass (kg)")
    ax.set_ylabel("Estimated mass (kg)")
    ax.set_title("Estimation accuracy across masses")
    ax.grid(True, axis="both", color="#e5e7eb", linewidth=0.8)
    ax.legend(frameon=False, fontsize=8)
    output = plot_dir / "accuracy_sweep.png"
    fig.savefig(output, dpi=220)
    plt.close(fig)
    return output


def plot_particle_sweep(rows: list[dict[str, Any]], plot_dir: Path) -> Path:
    sorted_rows = sorted(rows, key=lambda r: r["config"]["particles"])
    particles = np.asarray([r["config"]["particles"] for r in sorted_rows], dtype=float)
    errors = np.asarray([r["abs_error"] for r in sorted_rows], dtype=float)
    duration = np.asarray([r["duration_s"] for r in sorted_rows], dtype=float)
    estimates = np.asarray([r["estimated_mass"] for r in sorted_rows], dtype=float)
    truth = float(sorted_rows[0]["true_mass"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.2), layout="constrained")
    ax1.plot(particles, errors, color="#dc2626", marker="o", linewidth=1.8, label="|error|")
    ax1.set_xlabel("Particles")
    ax1.set_ylabel("Absolute error (kg)", color="#dc2626")
    ax1.tick_params(axis="y", labelcolor="#dc2626")
    ax1.grid(True, axis="y", color="#e5e7eb", linewidth=0.8)

    ax1b = ax1.twinx()
    ax1b.plot(particles, duration, color="#2563eb", marker="s", linewidth=1.8, label="duration")
    ax1b.set_ylabel("Duration (s)", color="#2563eb")
    ax1b.tick_params(axis="y", labelcolor="#2563eb")
    l1, la1 = ax1.get_legend_handles_labels()
    l2, la2 = ax1b.get_legend_handles_labels()
    ax1.legend(l1 + l2, la1 + la2, loc="upper right", frameon=False, fontsize=8)

    ax2.axhline(truth, color="#111827", linestyle="--", linewidth=1.0, alpha=0.5, label=f"true {truth:.3f}")
    ax2.plot(particles, estimates, color="#059669", marker="o", linewidth=1.8, label="estimate")
    ax2.set_xlabel("Particles")
    ax2.set_ylabel("Estimated mass (kg)")
    ax2.grid(True, axis="y", color="#e5e7eb", linewidth=0.8)
    ax2.legend(frameon=False, fontsize=8)

    fig.suptitle("Accuracy and runtime vs particle count", fontsize=12)
    output = plot_dir / "particle_sweep.png"
    fig.savefig(output, dpi=220)
    plt.close(fig)
    return output


def plot_scaling_summary(rows: list[dict[str, Any]], plot_dir: Path) -> Path:
    labels = [row["config"]["name"] for row in rows]
    actors = np.asarray([row["config"]["actors"] for row in rows], dtype=float)
    duration = np.asarray([row["duration_s"] for row in rows], dtype=float)
    world_steps = np.asarray([row["world_steps_per_s"] for row in rows], dtype=float)
    x = np.arange(len(rows))

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2), layout="constrained")
    axes[0].bar(x, duration, color="#2563eb")
    axes[0].set_title("End-to-end run time")
    axes[0].set_ylabel("Seconds")
    axes[0].set_xticks(x, labels, rotation=25, ha="right")
    axes[0].grid(True, axis="y", color="#e5e7eb", linewidth=0.8)

    axes[1].plot(actors, world_steps, marker="o", color="#111827", linewidth=1.8)
    axes[1].set_title("Cluster throughput")
    axes[1].set_xlabel("GPU actors")
    axes[1].set_ylabel("World steps / second")
    axes[1].set_xticks(sorted(set(actors)))
    axes[1].grid(True, axis="y", color="#e5e7eb", linewidth=0.8)

    output = plot_dir / "scaling_summary.png"
    fig.savefig(output, dpi=220)
    plt.close(fig)
    return output


def parse_actor_sweep(value: str) -> list[int]:
    actors = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not actors:
        raise ValueError("actor sweep cannot be empty")
    if any(actor < 1 for actor in actors):
        raise ValueError("actor counts must be >= 1")
    return actors


def build_configs(args: argparse.Namespace, output_dir: Path) -> list[ExperimentConfig]:
    if args.particle_sweep:
        return build_particle_sweep_configs(args, output_dir)
    actors = parse_actor_sweep(args.actors)
    configs: list[ExperimentConfig] = []
    local_model = str((Path(args.local_model) if args.local_model else LOCAL_MODEL).resolve())
    worker_model = args.worker_model or ("scene/scene_cluster.xml" if args.execution == "distributed" else local_model)
    for actor_count in actors:
        particles = int(args.particles_per_gpu) * actor_count
        name = f"weak-{actor_count}gpu"
        if args.execution == "local":
            name = f"local-warp-{actor_count}actor"
        configs.append(ExperimentConfig(
            name=name,
            actors=actor_count,
            particles=particles,
            particles_per_actor=int(args.particles_per_gpu),
            execution=str(args.execution),
            device=str(args.device),
            steps=int(args.steps),
            substeps=int(args.substeps),
            true_mass=float(args.true_mass),
            min_mass=float(args.min_mass),
            max_mass=float(args.max_mass),
            mass_sigma=float(args.mass_sigma),
            clutter_bodies=int(args.clutter_bodies),
            ray_address=str(args.ray_address),
            local_model=local_model,
            worker_model=worker_model,
        ))
    if not args.skip_stress:
        configs.append(ExperimentConfig(
            name=f"stress-1gpu-p{int(args.stress_particles)}",
            actors=1,
            particles=int(args.stress_particles),
            particles_per_actor=int(args.stress_particles),
            execution=str(args.execution),
            device=str(args.device),
            steps=int(args.steps),
            substeps=int(args.substeps),
            true_mass=float(args.true_mass),
            min_mass=float(args.min_mass),
            max_mass=float(args.max_mass),
            mass_sigma=float(args.mass_sigma),
            clutter_bodies=int(args.clutter_bodies),
            ray_address=str(args.ray_address),
            local_model=local_model,
            worker_model=worker_model,
        ))
    (output_dir / "sweep.json").write_text(json.dumps([asdict(c) for c in configs], indent=2, sort_keys=True))
    return configs


def build_particle_sweep_configs(args: argparse.Namespace, output_dir: Path) -> list[ExperimentConfig]:
    particles_list = [int(p.strip()) for p in args.particle_sweep.split(",")]
    if not particles_list:
        raise ValueError("particle sweep cannot be empty")
    configs = []
    local_model = str((Path(args.local_model) if args.local_model else LOCAL_MODEL).resolve())
    worker_model = args.worker_model or local_model
    for n in particles_list:
        configs.append(ExperimentConfig(
            name=f"p-{n}",
            actors=1,
            particles=n,
            particles_per_actor=n,
            execution=str(args.execution),
            device=str(args.device),
            steps=int(args.steps),
            substeps=int(args.substeps),
            true_mass=float(args.true_mass),
            min_mass=float(args.min_mass),
            max_mass=float(args.max_mass),
            mass_sigma=float(args.mass_sigma),
            clutter_bodies=int(args.clutter_bodies),
            ray_address=str(args.ray_address),
            local_model=local_model,
            worker_model=worker_model,
        ))
    (output_dir / "sweep.json").write_text(json.dumps([asdict(c) for c in configs], indent=2, sort_keys=True))
    return configs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actors", default=os.environ.get("CLUSTER_ACTORS", "1,2,4"),
                        help="comma-separated GPU actor counts")
    parser.add_argument("--particles-per-gpu", type=int, default=int(os.environ.get("PARTICLES_PER_GPU", "5000")))
    parser.add_argument("--stress-particles", type=int, default=int(os.environ.get("STRESS_PARTICLES", "20000")))
    parser.add_argument("--steps", type=int, default=int(os.environ.get("NUM_FILTER_STEPS", "200")))
    parser.add_argument("--substeps", type=int, default=int(os.environ.get("SUBSTEPS", "1")))
    parser.add_argument("--clutter-bodies", type=int, default=int(os.environ.get("CLUTTER_BODIES", "96")))
    parser.add_argument("--execution", choices=("distributed", "local"),
                        default=os.environ.get("PYSIMBAY_EXECUTION", "distributed"))
    parser.add_argument("--device", choices=("cuda", "cpu"),
                        default=os.environ.get("PYSIMBAY_DEVICE", "cuda"))
    parser.add_argument("--true-mass", type=float, default=float(os.environ.get("OBJECT_MASS", "0.18")))
    parser.add_argument("--min-mass", type=float, default=float(os.environ.get("MIN_MASS", "0.08")))
    parser.add_argument("--max-mass", type=float, default=float(os.environ.get("MAX_MASS", "0.32")))
    parser.add_argument("--mass-sigma", type=float, default=float(os.environ.get("MASS_SIGMA", "0.03")))
    parser.add_argument("--ray-address", default=os.environ.get("RAY_ADDRESS", "ray://127.0.0.1:10001"))
    parser.add_argument("--local-model", default=os.environ.get("LOCAL_MODEL"))
    parser.add_argument("--worker-model", default=os.environ.get("WORKER_MODEL"))
    parser.add_argument("--particle-sweep", default=None,
                        help="comma-separated particle counts (e.g. 200,400,600,800,1000)")
    parser.add_argument("--skip-stress", action="store_true")
    parser.add_argument("--quick", action="store_true", help="small smoke run that still generates every plot")
    parser.add_argument("--dry-run", action="store_true", help="write scene and plan, but do not start Ray")
    args = parser.parse_args()

    if args.quick:
        args.actors = "1"
        args.particles_per_gpu = 64
        args.stress_particles = 128
        args.particle_sweep = args.particle_sweep or "64,128"
        args.steps = 4
        args.substeps = 1
        args.clutter_bodies = 12

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = RESULTS_DIR / f"{stamp}_cluster_experiment"
    output_dir.mkdir(parents=True, exist_ok=True)
    write_contact_scene(int(args.clutter_bodies), float(args.true_mass))
    configs = build_configs(args, output_dir)

    if args.dry_run:
        robot = build_control_robot(configs[0])
        warmup, steps = build_pickup_and_measurement_steps(robot, steps=min(4, int(args.steps)))
        print(f"dry-run ok: warmup_controls={len(warmup)} measurement_steps={len(steps)}")
        print(f"scene: {LOCAL_MODEL}")
        print(f"results: {output_dir}")
        return

    summary_jsonl = output_dir / "summary.jsonl"
    rows: list[dict[str, Any]] = []
    for config in configs:
        row = run_one(config, output_dir)
        rows.append(row)
        with summary_jsonl.open("a") as f:
            f.write(json.dumps(json_safe(row), sort_keys=True) + "\n")

    plot_paths = plot_all(output_dir)
    (output_dir / "plots.json").write_text(json.dumps([str(p) for p in plot_paths], indent=2))
    ok = sum(1 for row in rows if row.get("status") == "ok")
    print(f"complete: {ok}/{len(rows)} runs succeeded")
    print(f"results: {output_dir}")
    for path in plot_paths:
        print(f"plot: {path}")


if __name__ == "__main__":
    main()
