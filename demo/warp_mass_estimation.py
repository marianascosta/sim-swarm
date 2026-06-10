from __future__ import annotations

import csv
import logging
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco.viewer
import numpy as np

# --- path bootstrap (mirrors parent scripts/warp_mass_estimation.py) ----------
REPO_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT_STR = str(REPO_ROOT)
PYSIMBAY_SRC_STR = str(REPO_ROOT / "pysimbay" / "src")

sys.path = [p for p in sys.path if p not in ("", REPO_ROOT_STR, PYSIMBAY_SRC_STR)]
sys.path.insert(0, PYSIMBAY_SRC_STR)
sys.path.insert(0, REPO_ROOT_STR)
# ------------------------------------------------------------------------------

from pysimbay import MassMeasurementModel, MassMotionModel, ParticleFilter
from pysimbay.robots.warp_mujoco_robot import initialize_mujoco_warp_env
from src.planning import FrankaKinematics
from src.planning import plan_joints_trajectory
from src.planning import plan_settle_trajectory
from src.planning import stitch_trajectories
from src.utils import DEFAULT_OBJECT_PROPS2
from src.utils import execute_trajectory
from src.utils import plot_estimation_cloud
from src.utils import plot_performance_metrics

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
HEADLESS = True
WARP_DEVICE = os.environ.get("SIMBAY_WARP_DEVICE", "cuda:0")

NUM_PARTICLES = int(os.environ.get("NUM_PARTICLES", "1000"))
ESS_THRESHOLD = float(os.environ.get("ESS_THRESHOLD", "0.65"))
NUM_FILTER_STEPS = int(os.environ.get("NUM_FILTER_STEPS", "250"))

OBJECT_MASS = float(os.environ.get("OBJECT_MASS", "1.200"))
MIN_MASS = float(os.environ.get("MIN_MASS", "0.800"))
MAX_MASS = float(os.environ.get("MAX_MASS", "2.400"))
TORQUE_NOISE_STD = float(os.environ.get("TORQUE_NOISE_STD", "0.30"))
MASS_TORQUE_STD = float(os.environ.get("MASS_TORQUE_STD", str(max(TORQUE_NOISE_STD, 0.12))))
MASS_SENSOR = os.environ.get("MASS_SENSOR", "torque_norm")
CALIBRATE_TORQUE_OFFSET = os.environ.get(
    "CALIBRATE_TORQUE_OFFSET", "true"
).lower() not in {"0", "false", "no", "off"}

LIFT_HEIGHT = float(os.environ.get("LIFT_HEIGHT", "0.10"))

_G = 9.80665

NCONMAX = 64
NJMAX = 512
NCCDMAX = 64
CCD_ITERATIONS = 12
METRICS_SCRAPE_GRACE_SECONDS = 2
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "demo/out")
ESTIMATION_METRICS_CSV = os.environ.get(
    "ESTIMATION_METRICS_CSV",
    str(Path(OUTPUT_DIR) / "warp_mass_estimation_metrics.csv"),
)
RUN_TIMESTAMP = time.strftime("%Y%m%d_%H%M%S")
RUN_PREFIX = f"{RUN_TIMESTAMP}_n{NUM_PARTICLES}_steps{NUM_FILTER_STEPS}"

OBJECT_PROPS = {**DEFAULT_OBJECT_PROPS2, "mass": OBJECT_MASS}

# Gripper width constants (metres)
_GRIPPER_OPEN = 0.08
_GRIPPER_CLOSED = 0.00

# EE orientation for top-down grasp and forward presentation
_GRASP_QUAT = np.array([0.0, 1.0, 0.0, 0.0])
_FORWARD_QUAT = np.array([0.5, 0.5, 0.5, 0.5])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Initializing Warp mass estimation...")
    robot = build_robot()
    true_mass = float(OBJECT_PROPS["mass"])
    print(f"[Debug] Ground truth mass: {true_mass:.3f} kg")
    print(f"[Debug] Mass prior: [{MIN_MASS:.3f}, {MAX_MASS:.3f}] kg")
    print(f"[Debug] Mass sensor: {MASS_SENSOR}")
    print(f"[Debug] Mass likelihood sigma: {MASS_TORQUE_STD:.3f}")
    print(f"[Debug] Output prefix: {RUN_PREFIX}")

    particle_filter = build_mass_filter(robot.dt)
    particle_filter.update_internal_state(current_state(robot))

    # -----------------------------------------------------------------------
    # Phase 1: compute pick-up trajectory with IK, execute on robot
    # -----------------------------------------------------------------------
    obj_pos = np.asarray(OBJECT_PROPS["pos"], dtype=float)
    above_pos = obj_pos + np.array([0.0, 0.0, LIFT_HEIGHT])

    # Solve joint targets for the two key poses
    home_joints = robot.get_joints_pos()
    above_joints = FrankaKinematics.inverse(home_joints, above_pos, _GRASP_QUAT)
    grasp_joints = FrankaKinematics.inverse(above_joints, obj_pos, _GRASP_QUAT)

    # Plan: home → above object (approach)
    approach_move = plan_joints_trajectory(
        home_joints, above_joints, max_velocity=2.5, dt=robot.dt
    )
    approach_traj = stitch_trajectories(
        approach_move,
        plan_settle_trajectory(approach_move[-1], time=0.5, dt=robot.dt),
    )

    # Plan: above → at object (descend)
    descend_move = plan_joints_trajectory(
        approach_move[-1], grasp_joints, max_velocity=2.5, dt=robot.dt
    )
    descend_traj = stitch_trajectories(
        descend_move,
        plan_settle_trajectory(descend_move[-1], time=0.5, dt=robot.dt),
    )

    print("\n--- Phase 1: Grab and lift ---")
    robot.move_gripper(_GRIPPER_OPEN)
    print("  Moving to approach position...")
    execute_trajectory(robot, approach_traj)
    print("  Descending to object...")
    execute_trajectory(robot, descend_traj)
    print("  Closing gripper...")
    robot.move_gripper(_GRIPPER_CLOSED)
    print("  Lifting...")
    execute_trajectory(robot, descend_traj[::-1])  # reverse descend = lift

    # -----------------------------------------------------------------------
    # Phase 2: IK to forward presentation pose, execute on robot
    # -----------------------------------------------------------------------
    current_joints = robot.get_joints_pos()
    forward_pos = robot.get_ee_pos() + np.array([0.0, 0.15, 0.15])
    forward_joints = FrankaKinematics.inverse(current_joints, forward_pos, _FORWARD_QUAT)

    forward_move = plan_joints_trajectory(
        current_joints, forward_joints, max_velocity=0.5, dt=robot.dt
    )
    forward_traj = stitch_trajectories(
        forward_move,
        plan_settle_trajectory(forward_move[-1], time=0.5, dt=robot.dt),
    )

    print("\n--- Phase 2: Present object forward ---")
    execute_trajectory(robot, forward_traj)

    # -----------------------------------------------------------------------
    # Phase 3: hold current pose, run particle filter via pysimbay
    # -----------------------------------------------------------------------
    torque_offset, sensor_bias = calibrate_torque_offset(robot)
    if CALIBRATE_TORQUE_OFFSET:
        print(f"[Debug] Torque offset correction: {torque_offset:+.6f}")
    if MASS_SENSOR == "mass_from_force":
        print(f"[Debug] Sensor bias (arm/gripper): {sensor_bias:+.6f} kg")

    hold = current_control_input(robot)
    trajectory = [hold] * NUM_FILTER_STEPS

    print("\n--- Phase 3: Mass particle filter ---")
    particle_filter.run(
        robot,
        trajectory,
        noise_std=TORQUE_NOISE_STD,
        torque_offset=torque_offset,
        sensor_bias=sensor_bias,
    )

    print_results(particle_filter, true_mass)
    time.sleep(METRICS_SCRAPE_GRACE_SECONDS)


# ---------------------------------------------------------------------------
# Robot
# ---------------------------------------------------------------------------

def build_robot():
    robot = initialize_mujoco_warp_env(
        object_properties=OBJECT_PROPS,
        dt=0.001,
        nworld=1,
        nconmax=NCONMAX,
        njmax=NJMAX,
        nccdmax=NCCDMAX,
        ccd_iterations=CCD_ITERATIONS,
        device=WARP_DEVICE,
        xml_path=str(REPO_ROOT / "models" / "scene.xml"),
    )
    if not HEADLESS and os.environ.get("DISPLAY"):
        robot.viewer = mujoco.viewer.launch_passive(robot.model, robot.data)
    return robot


# ---------------------------------------------------------------------------
# Particle filter
# ---------------------------------------------------------------------------

def build_mass_filter(dt: float) -> ParticleFilter:
    return ParticleFilter(
        num_particles=NUM_PARTICLES,
        limits=(MIN_MASS, MAX_MASS),
        object_props=OBJECT_PROPS,
        dt=dt,
        mujoco_model=str(REPO_ROOT / "models" / "scene.xml"),
        motion_model=MassMotionModel(),
        measurement_model=MassMeasurementModel(
            None,
            torque_std=MASS_TORQUE_STD,
            sensor=MASS_SENSOR,
        ),
        ess_threshold=ESS_THRESHOLD,
        mujoco_backend="none",
        headless=HEADLESS,
    )


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

def calibrate_torque_offset(robot) -> tuple[float, float]:
    reference_mass = float(OBJECT_PROPS["mass"])
    observed = _read_mass_sensor(robot)
    if MASS_SENSOR == "mass_from_force":
        return 0.0, observed - reference_mass
    if MASS_SENSOR in ("force_z", "force_norm"):
        reference = reference_mass * _G
    else:
        reference = observed  # torque sensors: no analytic baseline
    return reference - observed, 0.0


def _read_mass_sensor(robot) -> float:
    if MASS_SENSOR == "mass_from_force":
        return abs(float(robot.get_force_reads()[2])) / _G
    if MASS_SENSOR == "force_z":
        return float(robot.get_force_reads()[2])
    if MASS_SENSOR == "force_norm":
        return float(np.linalg.norm(robot.get_force_reads()))
    if MASS_SENSOR == "torque_y":
        return float(robot.get_torque_reads()[1])
    if MASS_SENSOR == "torque_norm":
        return float(np.linalg.norm(robot.get_torque_reads()))
    raise ValueError(f"Unknown MASS_SENSOR: {MASS_SENSOR!r}")


# ---------------------------------------------------------------------------
# Robot state helpers
# ---------------------------------------------------------------------------

def current_control_input(robot) -> dict:
    gripper = 0.0
    if getattr(robot.data, "ctrl", None) is not None and robot.data.ctrl.size > 7:
        gripper = float(robot.data.ctrl[7] * (0.08 / 255.0))
    return {"joints": robot.data.ctrl[:7].copy(), "gripper": gripper}


def current_state(robot) -> dict:
    if hasattr(robot, "sync_host"):
        robot.sync_host()
    return {"qpos": robot.data.qpos.copy(), "qvel": robot.data.qvel.copy()}


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

def print_results(particle_filter: ParticleFilter, true_mass: float) -> None:
    estimate = particle_filter.estimate()
    final_mass = float(estimate[0] if isinstance(estimate, np.ndarray) else estimate)

    particles = np.asarray(particle_filter.particles).reshape(-1)
    weights = np.asarray(particle_filter.weights).reshape(-1)
    q05 = _weighted_quantile(particles, weights, 0.05)
    q50 = _weighted_quantile(particles, weights, 0.50)
    q95 = _weighted_quantile(particles, weights, 0.95)

    print("\n" + "=" * 40)
    print("FINAL WARP MASS ESTIMATION RESULTS")
    print("=" * 40)
    print(f"True Object Mass : {true_mass:.3f} kg")
    print(f"Filter Est. Mass : {final_mass:.3f} kg")
    print(f"Posterior p05/p50/p95: {q05:.3f} / {q50:.3f} / {q95:.3f} kg")
    print("=" * 40 + "\n")

    _write_estimation_metrics_csv(
        particle_filter,
        output_path("estimation_metrics.csv", ESTIMATION_METRICS_CSV),
    )
    plot_estimation_cloud(
        particle_filter,
        dimension=0,
        ylabel="Estimated mass (kg)",
        true_pos=true_mass,
        min_val=MIN_MASS,
        max_val=MAX_MASS,
        save_path=output_path("mass_estimation.png"),
        max_steps=NUM_FILTER_STEPS,
        title="Object mass estimation convergence",
    )
    plot_performance_metrics(
        getattr(particle_filter, "gpu_metrics", []),
        getattr(particle_filter, "step_metrics", []),
        save_path=output_path("performance_metrics.png"),
    )


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, quantile: float) -> float:
    if float(np.sum(weights)) <= 0.0:
        return float(np.quantile(values, quantile))
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    cumulative /= cumulative[-1]
    return float(np.interp(quantile, cumulative, values[order]))


def output_path(plot_name: str, override_path: str | None = None) -> str:
    if override_path:
        path = Path(override_path)
        if path.name.startswith(RUN_PREFIX):
            return str(path)
        return str(path.with_name(f"{RUN_PREFIX}_{path.name}"))
    return str(Path(OUTPUT_DIR) / f"{RUN_PREFIX}_{plot_name}")


def _write_estimation_metrics_csv(particle_filter: ParticleFilter, save_path: str) -> None:
    history = particle_filter.get_history()
    particles_h = np.asarray(history["particles"])
    estimates_h = np.asarray(history["estimates"])
    weights_h = np.asarray(history["weights"])
    if particles_h.size == 0:
        return

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    steps = np.linspace(0, NUM_FILTER_STEPS, len(particles_h), dtype=int)
    with open(save_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "step", "estimate", "true_value", "absolute_error",
            "particle_p05", "particle_p50", "particle_p95",
        ])
        writer.writeheader()
        for step, particles, estimate, weights in zip(steps, particles_h, estimates_h, weights_h):
            particles = np.asarray(particles).reshape(-1)
            weights = np.asarray(weights).reshape(-1)
            est = float(np.asarray(estimate).reshape(-1)[0])
            writer.writerow({
                "step": int(step),
                "estimate": est,
                "true_value": float(OBJECT_PROPS["mass"]),
                "absolute_error": abs(est - float(OBJECT_PROPS["mass"])),
                "particle_p05": _weighted_quantile(particles, weights, 0.05),
                "particle_p50": _weighted_quantile(particles, weights, 0.50),
                "particle_p95": _weighted_quantile(particles, weights, 0.95),
            })
    print(f"[Metrics] Saved estimation metrics to: {save_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
