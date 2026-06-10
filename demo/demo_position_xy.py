from __future__ import annotations

import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")

import mujoco
import mujoco.viewer
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = Path(__file__).resolve().parent
PROJECT_ROOT_STR = str(PROJECT_ROOT)
DEMO_DIR_STR = str(DEMO_DIR)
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

from pysimbay import BackendSettings
from pysimbay import MujocoNames
from pysimbay import MujocoRobot
from pysimbay import Position2DProblem
from pysimbay import RealRobot
from pysimbay import SceneSpec
from pysimbay import build_filter
from pysimbay import load_mujoco_model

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
    "1",
    "true",
    "yes",
    "on",
}
HEADLESS = os.environ.get("HEADLESS", "true").lower() not in {
    "0",
    "false",
    "no",
    "off",
}


def main() -> None:
    robot = build_robot()
    scene = build_scene()
    backend = build_backend()
    sweeps = SweepSettings()

    true_x, true_y = track_ground_truth(robot)
    if true_x is not None and true_y is not None:
        print(f"[Debug] Initial Ground Truth: X={true_x:.3f}, Y={true_y:.3f}")

    particle_filter = build_filter(
        robot=robot,
        scene=scene,
        backend=backend,
    )

    try:
        run_contact_sweeps(
            robot=robot,
            particle_filter=particle_filter,
            scene=scene,
            sweeps=sweeps,
            true_position=(true_x, true_y),
        )
        print_results(particle_filter, true_x, true_y)
        plot_results(particle_filter, true_x, true_y)
        time.sleep(float(os.environ.get("METRICS_SCRAPE_GRACE_SECONDS", "10")))
    finally:
        close = getattr(particle_filter, "close", None)
        if close is not None:
            close()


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


def build_scene() -> SceneSpec:
    execution = os.environ.get("PYSIMBAY_EXECUTION", "auto").lower()
    ray_address = os.environ.get(
        "PYSIMBAY_RAY_ADDRESS",
        os.environ.get("SIMBAY_RAY_IP", "ray://localhost:10001"),
    ).strip()
    ray_requested = execution != "local" and bool(ray_address)
    mujoco_model = (
        "scene/scene.xml"
        if ray_requested
        else str(DEMO_DIR / "scene" / "scene.xml")
    )
    return SceneSpec(
        mujoco_model=mujoco_model,
        object_props=DEFAULT_OBJECT_PROPS,
        problem=Position2DProblem(
            x=(
                float(os.environ.get("MIN_X", "0.5")),
                float(os.environ.get("MAX_X", "0.6")),
            ),
            y=(
                float(os.environ.get("MIN_Y", "0.1")),
                float(os.environ.get("MAX_Y", "0.2")),
            ),
        ),
        names=MujocoNames(
            object_body="object",
            force_sensor="hand_force",
            torque_sensor="hand_torque",
            ee_site="pinch_site",
        ),
    )


def build_backend() -> BackendSettings:
    use_gpu = os.environ.get("USE_GPU", "true").lower() not in {
        "0",
        "false",
        "no",
        "off",
    }
    ray_address = os.environ.get(
        "PYSIMBAY_RAY_ADDRESS",
        os.environ.get("SIMBAY_RAY_IP", "ray://localhost:10001"),
    ).strip() or None
    return BackendSettings(
        num_particles=int(os.environ.get("NUM_PARTICLES", "1000")),
        ess_threshold=float(os.environ.get("ESS_THRESHOLD", "0.5")),
        execution=os.environ.get("PYSIMBAY_EXECUTION", "auto").lower(),
        mujoco_backend=os.environ.get("PYSIMBAY_MUJOCO_BACKEND", "warp").lower(),
        device=os.environ.get("PYSIMBAY_DEVICE", "cuda:0" if use_gpu else "cpu"),
        headless=HEADLESS,
        particles_per_actor=int(os.environ.get("PYSIMBAY_PARTICLES_PER_ACTOR", "1000")),
        num_gpus_per_actor=float(os.environ.get("PYSIMBAY_NUM_GPUS_PER_ACTOR", "1")),
        num_cpus_per_actor=float(os.environ.get("PYSIMBAY_NUM_CPUS_PER_ACTOR", "1.0")),
        ray_address=ray_address,
        runtime_env={
            "working_dir": DEMO_DIR_STR,
            "excludes": ROOT_SCENE_MESH_EXCLUDES,
        },
        nconmax=64,
        njmax=512,
        nccdmax=64,
        ccd_iterations=12,
    )


def run_contact_sweeps(
    *,
    robot,
    particle_filter,
    scene: SceneSpec,
    sweeps: SweepSettings,
    true_position: tuple[float | None, float | None],
) -> None:
    problem = scene.problem
    min_x, max_x = problem.x
    min_y, max_y = problem.y
    mid_x = (min_x + max_x) / 2.0
    true_x, true_y = true_position
    quat_y = np.array([0.0, 1.0, 0.0, 0.0])
    quat_x = np.array([0.0, np.sqrt(2) / 2, np.sqrt(2) / 2, 0.0])

    print("\n--- Phase 1: Sweep Forward (+Y) ---")
    sweep(
        robot,
        particle_filter,
        np.array([
            mid_x,
            min_y - sweeps.block_half_size - sweeps.safety_distance,
            sweeps.fixed_z,
        ]),
        np.array([mid_x, max_y, sweeps.fixed_z]),
        quat_y,
        sweeps,
    )
    print_ground_truth("Swipe 1", true_x, true_y)

    print("\n--- Phase 2: Sweep Backward (-Y) ---")
    sweep(
        robot,
        particle_filter,
        np.array([
            mid_x,
            max_y + sweeps.block_half_size + sweeps.safety_distance,
            sweeps.fixed_z,
        ]),
        np.array([mid_x, min_y, sweeps.fixed_z]),
        quat_y,
        sweeps,
    )
    print_ground_truth("Swipe 2", true_x, true_y)

    print("\n--- Phase 3: Sweep Backward (-X) ---")
    estimate_y = float(particle_filter.estimate()[1])
    sweep(
        robot,
        particle_filter,
        np.array([
            max_x + sweeps.block_half_size + sweeps.safety_distance,
            estimate_y,
            sweeps.fixed_z,
        ]),
        np.array([min_x, estimate_y, sweeps.fixed_z]),
        quat_x,
        sweeps,
    )
    print_ground_truth("Swipe 3", true_x, true_y)

    print("\n--- Phase 4: Sweep Forward (+X) ---")
    estimate_y = float(particle_filter.estimate()[1])
    sweep(
        robot,
        particle_filter,
        np.array([
            min_x - sweeps.block_half_size - sweeps.safety_distance,
            estimate_y,
            sweeps.fixed_z,
        ]),
        np.array([max_x, estimate_y, sweeps.fixed_z]),
        quat_x,
        sweeps,
    )
    print_ground_truth("Swipe 4", true_x, true_y)
    move_to_home(robot, real=USE_REAL_ROBOT)


def sweep(robot, particle_filter, start_pos, end_pos, target_quat, settings) -> None:
    sweep_until_contact(
        robot=robot,
        particle_filter=particle_filter,
        start_pos=start_pos,
        end_pos=end_pos,
        target_quat=target_quat,
        sweep_vel=settings.velocity,
        safety_distance=settings.safety_distance,
        visualize=not USE_REAL_ROBOT and not HEADLESS,
    )


def track_ground_truth(robot) -> tuple[float | None, float | None]:
    if USE_REAL_ROBOT:
        return None, None
    if hasattr(robot, "sync_host"):
        robot.sync_host()
    block_id = mujoco.mj_name2id(
        robot.model,
        mujoco.mjtObj.mjOBJ_BODY,
        "object",
    )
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


def plot_results(
    particle_filter,
    true_x: float | None,
    true_y: float | None,
) -> None:
    output_folder = "saved_plots"
    plot_particle_evolution(
        particle_filter,
        axis="y",
        true_pos=true_y,
        min_val=float(os.environ.get("MIN_Y", "0.1")),
        max_val=float(os.environ.get("MAX_Y", "0.2")),
        title="2D object position estimation: Y coordinate",
        save_path=f"{output_folder}/new_api_y_axis_evolution.png",
    )
    plot_particle_evolution(
        particle_filter,
        axis="x",
        true_pos=true_x,
        min_val=float(os.environ.get("MIN_X", "0.5")),
        max_val=float(os.environ.get("MAX_X", "0.6")),
        title="2D object position estimation: X coordinate",
        save_path=f"{output_folder}/new_api_x_axis_evolution.png",
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
