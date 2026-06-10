from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco.viewer
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT_STR = str(REPO_ROOT)
PYSIMBAY_SRC_STR = str(REPO_ROOT / "pysimbay" / "src")
RAY_RUNTIME_ENV = {"working_dir": REPO_ROOT_STR}

# Import the local pysimbay package before adding the repo root to sys.path.
# The repo contains a top-level pysimbay/ project directory. Leaving the repo
# root ahead of pysimbay/src turns that directory into a namespace package that
# shadows the actual module package.
sys.path = [path for path in sys.path if path not in ("", REPO_ROOT_STR, PYSIMBAY_SRC_STR)]
sys.path.insert(0, PYSIMBAY_SRC_STR)

from pysimbay import ContactMeasurementModel
from pysimbay import PositionMotionModel
from pysimbay import build_particle_filter

sys.path.insert(0, REPO_ROOT_STR)

from src.robots import MujocoRobot
from src.robots import RealRobot
from src.skills import move_to_home
from src.skills.sweep import sweep_until_contact
from src.utils import DEFAULT_OBJECT_PROPS
from src.utils import load_mujoco_model
from src.utils import modify_object_properties
from src.utils import plot_particle_evolution

# ==========================================
# NEW PYSIMBAY API CONFIG
# ==========================================


def initialize_mujoco_env(object_properties=DEFAULT_OBJECT_PROPS, dt=0.002):
    xml_path = REPO_ROOT / "pysimbay" / "demo" / "scene" / "scene.xml"
    model, data = load_mujoco_model(str(xml_path))
    modify_object_properties(model, data, "object", object_properties)
    return MujocoRobot(model, data, dt=dt)

EXECUTION = os.environ.get("PYSIMBAY_EXECUTION", "auto").lower()
RAY_ADDRESS = os.environ.get(
    "PYSIMBAY_RAY_ADDRESS",
    os.environ.get("SIMBAY_RAY_IP", "ray://localhost:10001"),
).strip() or None
PARTICLES_PER_ACTOR = int(os.environ.get("PYSIMBAY_PARTICLES_PER_ACTOR", "1000"))
NUM_GPUS_PER_ACTOR = float(os.environ.get("PYSIMBAY_NUM_GPUS_PER_ACTOR", "0.25"))
NUM_CPUS_PER_ACTOR = float(os.environ.get("PYSIMBAY_NUM_CPUS_PER_ACTOR", "1.0"))
MUJOCO_BACKEND = os.environ.get("PYSIMBAY_MUJOCO_BACKEND", "warp").lower()
USE_GPU = os.environ.get("USE_GPU", "true").lower() not in {"0", "false", "no", "off"}
WARP_DEVICE = os.environ.get("PYSIMBAY_DEVICE", "cuda:0" if USE_GPU else "cpu")
METRICS_SCRAPE_GRACE_SECONDS = 10

# ==========================================
# CONFIGURATION
# ==========================================
USE_REAL_ROBOT = False
HEADLESS = True
NUM_PARTICLES = 500
ESS_THRESHOLD = 0.5

# Workspace Limits (X, Y)
MIN_X, MAX_X = 0.5, 0.6
MIN_Y, MAX_Y = 0.1, 0.2

# Sweep Parameters
FIXED_Z = 0.08
MAX_BLOCK_HALF_SIZE = 0.125
SAFETY_DISTANCE = 0.01
SWEEP_VEL = 0.01


def track_ground_truth(robot):
    if USE_REAL_ROBOT:
        return None, None
    if hasattr(robot, "sync_host"):
        robot.sync_host()
    block_id = mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_BODY, "object")  # type: ignore[attr-defined]
    return robot.data.xpos[block_id][0], robot.data.xpos[block_id][1]


def main():
    print("Initializing Environment...")
    if USE_REAL_ROBOT:
        robot = RealRobot()
        robot.dt = 0.001
    else:
        robot = initialize_mujoco_env()
        robot.dt = 0.001
        if not HEADLESS and os.environ.get("DISPLAY"):
            viewer = mujoco.viewer.launch_passive(robot.model, robot.data)
            robot.viewer = viewer

    true_x, true_y = track_ground_truth(robot)
    if not USE_REAL_ROBOT:
        print(f"[Debug] Initial Ground Truth: X={true_x:.3f}, Y={true_y:.3f}")

    limits = (np.array([MIN_X, MIN_Y]), np.array([MAX_X, MAX_Y]))

    particle_filter = build_particle_filter(
        num_particles=NUM_PARTICLES,
        limits=limits,
        object_props=DEFAULT_OBJECT_PROPS,
        dt=robot.dt,
        ess_threshold=ESS_THRESHOLD,
        mujoco_model=str(REPO_ROOT / "scene" / "scene.xml"),
        motion_model=PositionMotionModel,
        measurement_model=ContactMeasurementModel,
        mujoco_backend=MUJOCO_BACKEND,
        headless=HEADLESS,
        object_body_name="object",
        force_sensor_name="hand_force",
        torque_sensor_name="hand_torque",
        ee_site_name="pinch_site",
        nconmax=64,
        njmax=512,
        nccdmax=64,
        ccd_iterations=12,
        device=WARP_DEVICE,
        execution=EXECUTION,
        particles_per_actor=PARTICLES_PER_ACTOR,
        num_gpus_per_actor=NUM_GPUS_PER_ACTOR,
        num_cpus_per_actor=NUM_CPUS_PER_ACTOR,
        ray_address=RAY_ADDRESS,
        runtime_env=RAY_RUNTIME_ENV,
    )

    mid_x = (MIN_X + MAX_X) / 2.0
    quat_y = np.array([0.0, 1.0, 0.0, 0.0])
    quat_x = np.array([0.0, np.sqrt(2) / 2, np.sqrt(2) / 2, 0.0])

    try:
        # ==========================================
        # PHASE 1: SWEEP FORWARD (+Y)
        # ==========================================
        print("\n--- Phase 1: Sweep Forward (+Y) ---")
        start_pos_y1 = np.array([mid_x, MIN_Y - MAX_BLOCK_HALF_SIZE - SAFETY_DISTANCE, FIXED_Z])
        end_pos_y1 = np.array([mid_x, MAX_Y, FIXED_Z])

        sweep_until_contact(
            robot=robot,
            particle_filter=particle_filter,
            start_pos=start_pos_y1,
            end_pos=end_pos_y1,
            target_quat=quat_y,
            sweep_vel=SWEEP_VEL,
            safety_distance=SAFETY_DISTANCE,
            visualize=not USE_REAL_ROBOT and not HEADLESS,
        )

        if not USE_REAL_ROBOT:
            print(f"[Debug] Ground Truth After Swipe 1: X={true_x:.3f}, Y={true_y:.3f}")

        max_y = np.max(particle_filter.particles[:, 1])
        print(f"\nPOST-PHASE 1 CHECK: The highest surviving particle is at Y = {max_y:.3f}")

        # ==========================================
        # PHASE 2: SWEEP BACKWARD (-Y)
        # ==========================================
        print("\n--- Phase 2: Sweep Backward (-Y) ---")
        start_pos_y2 = np.array([mid_x, MAX_Y + MAX_BLOCK_HALF_SIZE + SAFETY_DISTANCE, FIXED_Z])
        end_pos_y2 = np.array([mid_x, MIN_Y, FIXED_Z])

        sweep_until_contact(
            robot=robot,
            particle_filter=particle_filter,
            start_pos=start_pos_y2,
            end_pos=end_pos_y2,
            target_quat=quat_y,
            sweep_vel=SWEEP_VEL,
            safety_distance=SAFETY_DISTANCE,
            visualize=not USE_REAL_ROBOT and not HEADLESS,
        )

        if not USE_REAL_ROBOT:
            print(f"[Debug] Ground Truth After Swipe 2: X={true_x:.3f}, Y={true_y:.3f}")

        # ==========================================
        # PHASE 3: SWEEP BACKWARD (-X)
        # ==========================================
        print("\n--- Phase 3: Sweep Backward (-X) ---")
        estimate_y = particle_filter.estimate()[1]
        start_pos_x1 = np.array([MAX_X + MAX_BLOCK_HALF_SIZE + SAFETY_DISTANCE, estimate_y, FIXED_Z])
        end_pos_x1 = np.array([MIN_X, estimate_y, FIXED_Z])

        sweep_until_contact(
            robot=robot,
            particle_filter=particle_filter,
            start_pos=start_pos_x1,
            end_pos=end_pos_x1,
            target_quat=quat_x,
            sweep_vel=SWEEP_VEL,
            safety_distance=SAFETY_DISTANCE,
            visualize=not USE_REAL_ROBOT and not HEADLESS,
        )

        if not USE_REAL_ROBOT:
            print(f"[Debug] Ground Truth After Swipe 3: X={true_x:.3f}, Y={true_y:.3f}")

        # ==========================================
        # PHASE 4: SWEEP FORWARD (+X)
        # ==========================================
        print("\n--- Phase 4: Sweep Forward (+X) ---")
        estimate_y = particle_filter.estimate()[1]
        start_pos_x2 = np.array([MIN_X - MAX_BLOCK_HALF_SIZE - SAFETY_DISTANCE, estimate_y, FIXED_Z])
        end_pos_x2 = np.array([MAX_X, estimate_y, FIXED_Z])

        sweep_until_contact(
            robot=robot,
            particle_filter=particle_filter,
            start_pos=start_pos_x2,
            end_pos=end_pos_x2,
            target_quat=quat_x,
            sweep_vel=SWEEP_VEL,
            safety_distance=SAFETY_DISTANCE,
            visualize=not USE_REAL_ROBOT and not HEADLESS,
        )

        if not USE_REAL_ROBOT:
            print(f"[Debug] Ground Truth After Swipe 4: X={true_x:.3f}, Y={true_y:.3f}")

        # ==========================================
        # FINISH & RESULTS
        # ==========================================
        move_to_home(robot, real=USE_REAL_ROBOT)

        final_x = particle_filter.estimate()[0]
        final_y = particle_filter.estimate()[1]

        print("\n" + "=" * 40)
        print("FINAL 2D ESTIMATION RESULTS")
        print("=" * 40)
        if not USE_REAL_ROBOT:
            print(f"True Object Position : ({true_x:.3f}, {true_y:.3f})")
        print(f"Filter Center Est.   : ({final_x:.3f}, {final_y:.3f})")
        print("=" * 40 + "\n")

        output_folder = "saved_plots"

        particle_filter.get_history()

        plot_particle_evolution(
            particle_filter,
            axis="y",
            true_pos=true_y,
            min_val=MIN_Y,
            max_val=MAX_Y,
            title="2D object position estimation: Y coordinate",
            save_path=f"{output_folder}/y_axis_evolution.png",
        )

        plot_particle_evolution(
            particle_filter,
            axis="x",
            true_pos=true_x,
            min_val=MIN_X,
            max_val=MAX_X,
            title="2D object position estimation: X coordinate",
            save_path=f"{output_folder}/x_axis_evolution.png",
        )

        time.sleep(METRICS_SCRAPE_GRACE_SECONDS)
    finally:
        close = getattr(particle_filter, "close", None)
        if close is not None:
            close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
