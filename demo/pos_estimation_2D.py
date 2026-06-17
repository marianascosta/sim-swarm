from __future__ import annotations

import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")

import mujoco
import mujoco.viewer
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = Path(__file__).resolve().parent
PROJECT_ROOT_STR = str(PROJECT_ROOT)
PYSIMBAY_SRC_STR = str(PROJECT_ROOT / "src")
ROOT_SCENE_MESH_EXCLUDES = [
    f"scene/{path.name}"
    for path in (DEMO_DIR / "scene").iterdir()
    if path.suffix in {".obj", ".stl"}
]

sys.path = [
    path
    for path in sys.path
    if path not in ("", PROJECT_ROOT_STR, PYSIMBAY_SRC_STR)
]
sys.path.insert(0, str(DEMO_DIR))
sys.path.insert(0, PYSIMBAY_SRC_STR)

from pysimbay import Backend, Scene, Step
from pysimbay.robot.mujoco import MujocoRobot
from pysimbay.robot.real import RealRobot
from pysimbay.examples.position_2d import Position2DProblem
from pysimbay.filter.local import LocalFilter
from pysimbay.filter.worker import Worker
from pysimbay.simulation.null import NullSimulation
from pysimbay.utils.mujoco_utils import load_mujoco_model

from utils import DEFAULT_OBJECT_PROPS
from utils import modify_object_properties
from utils import move_to_home
from utils import plot_particle_evolution
from utils import sweep_until_contact


@dataclass(frozen=True)
class SweepSettings:
    fixed_z: float = 0.08
    block_half_size: float = 0.125
    safety_distance: float = 0.01
    velocity: float = 0.01


USE_REAL_ROBOT = os.environ.get("USE_REAL_ROBOT", "false").lower() in {
    "1", "true", "yes", "on",
}
HEADLESS = os.environ.get("HEADLESS", "true").lower() not in {
    "0", "false", "no", "off",
}


def main() -> None:
    robot = build_robot()
    problem = build_problem()
    sweeps = SweepSettings()

    true_x, true_y = track_ground_truth(robot)
    if true_x is not None and true_y is not None:
        print(f"[Debug] Initial Ground Truth: X={true_x:.3f}, Y={true_y:.3f}")

    particle_filter = build_filter(problem)

    run_contact_sweeps(
        robot=robot,
        particle_filter=particle_filter,
        problem=problem,
        sweeps=sweeps,
        true_position=(true_x, true_y),
    )
    print_results(particle_filter, true_x, true_y)
    plot_results(particle_filter, true_x, true_y)


def build_robot():
    if USE_REAL_ROBOT:
        robot = RealRobot()
        robot.dt = 0.001
        return robot

    problem = build_problem()
    true_pos = _true_object_position(problem)
    object_props = dict(DEFAULT_OBJECT_PROPS)
    object_props["pos"] = (true_pos[0], true_pos[1], object_props["pos"][2])

    model, data = load_mujoco_model(str(DEMO_DIR / "scene" / "scene.xml"))
    modify_object_properties(model, data, "object", object_props)
    robot = MujocoRobot(model, data, dt=0.001)
    if not HEADLESS and os.environ.get("DISPLAY"):
        robot.viewer = mujoco.viewer.launch_passive(robot.model, robot.data)
    return robot


def build_problem() -> Position2DProblem:
    return Position2DProblem(
        x=(
            float(os.environ.get("MIN_X", "0.5")),
            float(os.environ.get("MAX_X", "0.6")),
        ),
        y=(
            float(os.environ.get("MIN_Y", "0.1")),
            float(os.environ.get("MAX_Y", "0.2")),
        ),
        bandwidth=float(os.environ.get("POSITION_BANDWIDTH", "0.0004")),
        resample_ess_ratio=float(os.environ.get("POSITION_RESAMPLE_ESS_RATIO", "0.9")),
    )


def _true_object_position(problem: Position2DProblem) -> tuple[float, float]:
    min_x, max_x = problem.x
    min_y, max_y = problem.y
    return (
        float(os.environ.get("TRUE_X", min_x + 0.8 * (max_x - min_x))),
        float(os.environ.get("TRUE_Y", min_y + 0.8 * (max_y - min_y))),
    )


def build_filter(problem: Position2DProblem) -> LocalFilter:
    num_particles = int(os.environ.get("NUM_PARTICLES", "1000"))
    lower, upper = problem.bounds()
    rng = np.random.default_rng()
    particles = rng.uniform(lower, upper, size=(num_particles, len(lower)))
    weights = np.full(num_particles, 1.0 / num_particles, dtype=float)
    likelihood = problem.likelihood()

    simulation = NullSimulation(num_particles)
    worker = Worker(
        particles=particles,
        weights=weights,
        problem=problem,
        likelihood=likelihood,
        simulation=simulation,
    )
    return LocalFilter(
        workers=[worker],
        likelihood=likelihood,
        bounds=(lower, upper),
        rng=rng,
    )


def run_contact_sweeps(
    *,
    robot,
    particle_filter: LocalFilter,
    problem: Position2DProblem,
    sweeps: SweepSettings,
    true_position: tuple[float | None, float | None],
) -> None:
    min_x, max_x = problem.x
    min_y, max_y = problem.y
    mid_x = (min_x + max_x) / 2.0
    true_x, true_y = true_position
    quat_y = np.array([0.0, 1.0, 0.0, 0.0])
    quat_x = np.array([0.0, np.sqrt(2) / 2, np.sqrt(2) / 2, 0.0])

    print("\n--- Phase 1: Sweep Forward (+Y) ---")
    sweep(
        robot, particle_filter,
        np.array([mid_x, min_y - sweeps.block_half_size - sweeps.safety_distance, sweeps.fixed_z]),
        np.array([mid_x, max_y, sweeps.fixed_z]),
        quat_y, sweeps, true_position=(true_x, true_y),
    )
    print_ground_truth("Swipe 1", true_x, true_y)

    print("\n--- Phase 2: Sweep Backward (-Y) ---")
    sweep(
        robot, particle_filter,
        np.array([mid_x, max_y + sweeps.block_half_size + sweeps.safety_distance, sweeps.fixed_z]),
        np.array([mid_x, min_y, sweeps.fixed_z]),
        quat_y, sweeps, true_position=(true_x, true_y),
    )
    print_ground_truth("Swipe 2", true_x, true_y)

    print("\n--- Phase 3: Sweep Backward (-X) ---")
    estimate_y = float(particle_filter.estimate()[1])
    sweep(
        robot, particle_filter,
        np.array([max_x + sweeps.block_half_size + sweeps.safety_distance, estimate_y, sweeps.fixed_z]),
        np.array([min_x, estimate_y, sweeps.fixed_z]),
        quat_x, sweeps, true_position=(true_x, true_y),
    )
    print_ground_truth("Swipe 3", true_x, true_y)

    print("\n--- Phase 4: Sweep Forward (+X) ---")
    estimate_y = float(particle_filter.estimate()[1])
    sweep(
        robot, particle_filter,
        np.array([min_x - sweeps.block_half_size - sweeps.safety_distance, estimate_y, sweeps.fixed_z]),
        np.array([max_x, estimate_y, sweeps.fixed_z]),
        quat_x, sweeps, true_position=(true_x, true_y),
    )
    print_ground_truth("Swipe 4", true_x, true_y)
    move_to_home(robot, real=USE_REAL_ROBOT)


def sweep(
    robot,
    particle_filter,
    start_pos,
    end_pos,
    target_quat,
    settings,
    true_position: tuple[float | None, float | None] = (None, None),
) -> None:
    true_x, true_y = true_position
    contact_position = None
    if true_x is not None and true_y is not None:
        contact_position = np.array([true_x, true_y, settings.fixed_z], dtype=float)
    sweep_until_contact(
        robot=robot,
        particle_filter=particle_filter,
        start_pos=start_pos,
        end_pos=end_pos,
        target_quat=target_quat,
        sweep_vel=settings.velocity,
        safety_distance=settings.safety_distance,
        visualize=not USE_REAL_ROBOT and not HEADLESS,
        object_half_size=settings.block_half_size,
        contact_position=contact_position,
    )


def track_ground_truth(robot) -> tuple[float | None, float | None]:
    if USE_REAL_ROBOT:
        return None, None
    if hasattr(robot, "sync_host"):
        robot.sync_host()
    block_id = mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_BODY, "object")
    return float(robot.data.xpos[block_id][0]), float(robot.data.xpos[block_id][1])


def print_ground_truth(label: str, true_x: float | None, true_y: float | None) -> None:
    if true_x is not None and true_y is not None:
        print(f"[Debug] Ground Truth After {label}: X={true_x:.3f}, Y={true_y:.3f}")


def print_results(particle_filter, true_x: float | None, true_y: float | None) -> None:
    final_x, final_y = particle_filter.estimate()
    print("\n" + "=" * 40)
    print("FINAL 2D ESTIMATION RESULTS")
    print("=" * 40)
    if true_x is not None and true_y is not None:
        print(f"True Object Position : ({true_x:.3f}, {true_y:.3f})")
    print(f"Filter Center Est.   : ({final_x:.3f}, {final_y:.3f})")
    print("=" * 40 + "\n")


def plot_results(particle_filter, true_x: float | None, true_y: float | None) -> None:
    output_folder = "saved_plots"
    plot_particle_evolution(
        particle_filter, axis="y", true_pos=true_y,
        min_val=float(os.environ.get("MIN_Y", "0.1")),
        max_val=float(os.environ.get("MAX_Y", "0.2")),
        title="2D object position estimation: Y coordinate",
        save_path=f"{output_folder}/new_api_y_axis_evolution.png",
    )
    plot_particle_evolution(
        particle_filter, axis="x", true_pos=true_x,
        min_val=float(os.environ.get("MIN_X", "0.5")),
        max_val=float(os.environ.get("MAX_X", "0.6")),
        title="2D object position estimation: X coordinate",
        save_path=f"{output_folder}/new_api_x_axis_evolution.png",
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
