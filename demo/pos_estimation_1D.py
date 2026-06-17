"""1D object-position estimation (new pysimbay API).

The robot sweeps along the Y axis until it contacts the object; each contact
event prunes the particle cloud. Ported from the Simbay master
pos_estimation_1D scenario onto Position1DProblem + LocalFilter.

Env knobs: NUM_PARTICLES, MIN_Y, MAX_Y, USE_REAL_ROBOT, HEADLESS.
"""
from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")

import mujoco
import mujoco.viewer
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO_DIR))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pysimbay.examples.position_1d import Position1DProblem
from pysimbay.filter.local import LocalFilter
from pysimbay.filter.worker import Worker
from pysimbay.robot.mujoco import MujocoRobot
from pysimbay.robot.real import RealRobot
from pysimbay.simulation.null import NullSimulation
from pysimbay.utils.mujoco_utils import load_mujoco_model

from utils import (
    DEFAULT_OBJECT_PROPS,
    modify_object_properties,
    move_to_home,
    plot_particle_evolution,
    sweep_until_contact,
)

USE_REAL_ROBOT = os.environ.get("USE_REAL_ROBOT", "false").lower() in {"1", "true", "yes", "on"}
HEADLESS = os.environ.get("HEADLESS", "true").lower() not in {"0", "false", "no", "off"}


@dataclass(frozen=True)
class SweepSettings:
    fixed_x: float = 0.55
    fixed_z: float = 0.08
    block_half_size: float = 0.075
    safety_distance: float = 0.01
    velocity: float = 0.05


def main() -> None:
    robot = build_robot()
    problem = Position1DProblem(
        axis=(float(os.environ.get("MIN_Y", "0.1")), float(os.environ.get("MAX_Y", "0.2"))),
    )
    sweeps = SweepSettings()

    true_y = track_ground_truth(robot)
    if true_y is not None:
        print(f"[Debug] Initial Ground Truth: Y={true_y:.3f}")

    pf = build_filter(problem)
    run_contact_sweeps(robot, pf, problem, sweeps, true_y)
    print_results(pf, true_y)
    plot_particle_evolution(
        pf, axis="y", true_pos=true_y,
        min_val=problem.axis[0], max_val=problem.axis[1],
        title="1D object position estimation: Y coordinate",
        save_path="saved_plots/pos_1d_y_evolution.png",
    )


def build_robot():
    if USE_REAL_ROBOT:
        robot = RealRobot()
        robot.dt = 0.001
        return robot
    model, data = load_mujoco_model(str(DEMO_DIR / "scene" / "scene.xml"))
    modify_object_properties(model, data, "object", DEFAULT_OBJECT_PROPS)
    robot = MujocoRobot(model, data, dt=0.001)
    if not HEADLESS and os.environ.get("DISPLAY"):
        robot.viewer = mujoco.viewer.launch_passive(robot.model, robot.data)
    return robot


def build_filter(problem: Position1DProblem) -> LocalFilter:
    n = int(os.environ.get("NUM_PARTICLES", "1000"))
    lower, upper = problem.bounds()
    rng = np.random.default_rng()
    particles = rng.uniform(lower, upper, size=(n, len(lower)))
    weights = np.full(n, 1.0 / n, dtype=float)
    likelihood = problem.likelihood()
    worker = Worker(
        particles=particles, weights=weights, problem=problem,
        likelihood=likelihood, simulation=NullSimulation(n),
    )
    return LocalFilter(workers=[worker], likelihood=likelihood, bounds=(lower, upper), rng=rng)


def run_contact_sweeps(robot, pf, problem, sweeps, true_y) -> None:
    min_y, max_y = problem.axis
    quat_y = np.array([0.0, 1.0, 0.0, 0.0])

    print("\n--- Phase 1: Sweep Forward (+Y) ---")
    _sweep(robot, pf,
           np.array([sweeps.fixed_x, min_y - sweeps.block_half_size - sweeps.safety_distance, sweeps.fixed_z]),
           np.array([sweeps.fixed_x, max_y, sweeps.fixed_z]), quat_y, sweeps)

    print("\n--- Phase 2: Sweep Backward (-Y) ---")
    _sweep(robot, pf,
           np.array([sweeps.fixed_x, max_y + sweeps.block_half_size + sweeps.safety_distance, sweeps.fixed_z]),
           np.array([sweeps.fixed_x, min_y, sweeps.fixed_z]), quat_y, sweeps)

    move_to_home(robot, real=USE_REAL_ROBOT)


def _sweep(robot, pf, start_pos, end_pos, target_quat, settings) -> None:
    sweep_until_contact(
        robot=robot, particle_filter=pf, start_pos=start_pos, end_pos=end_pos,
        target_quat=target_quat, sweep_vel=settings.velocity,
        safety_distance=settings.safety_distance,
        visualize=not USE_REAL_ROBOT and not HEADLESS,
        object_half_size=settings.block_half_size,
    )


def track_ground_truth(robot) -> float | None:
    if USE_REAL_ROBOT:
        return None
    if hasattr(robot, "sync_host"):
        robot.sync_host()
    block_id = mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_BODY, "object")
    return float(robot.data.xpos[block_id][1])


def print_results(pf, true_y: float | None) -> None:
    est = float(pf.estimate()[0])
    print("\n" + "=" * 40)
    print("FINAL 1D ESTIMATION RESULTS")
    print("=" * 40)
    if true_y is not None:
        print(f"True Object Y : {true_y:.3f}")
    print(f"Filter Est. Y : {est:.3f}")
    print("=" * 40 + "\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
