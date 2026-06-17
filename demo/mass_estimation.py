"""Mass estimation demo, ported from parent master to new pysimbay API.

Flow mirrors the legacy script:
1. Spawn the small cube scene.
2. Grab and lift the cube with the driver/control simulation.
3. Rotate the wrist forward to present the object.
4. Turn on measurement updates while holding the object.

The driver/control simulation is always MuJoCo and acts as the development
stand-in for the real robot. The particle backend is selected independently via
PHYSICS/EXECUTION.
"""
from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")

import mujoco.viewer
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(DEMO_DIR))

from pysimbay import Backend, Scene, Step, run
from pysimbay.examples.mass import MassProblem
from pysimbay.kinematics.franka import FrankaKinematics
from pysimbay.kinematics.grasp import plan_grab_and_lift
from pysimbay.kinematics.trajectory import (
    plan_joints_trajectory,
    plan_settle_trajectory,
    stitch_trajectories,
)
from pysimbay.robot.mujoco import MujocoRobot
from pysimbay.utils.constants import FRANKA_HOME_QPOS
from utils import DEFAULT_OBJECT_PROPS2
from utils import load_mujoco_model
from utils import modify_object_properties
from utils import plot_particle_evolution

MASS_OBJECT_PROPS = dict(DEFAULT_OBJECT_PROPS2)
MIN_MASS = float(os.environ.get("MIN_MASS", "0.100"))
MAX_MASS = float(os.environ.get("MAX_MASS", "0.250"))
OBJECT_MASS = float(os.environ.get("OBJECT_MASS", str(MASS_OBJECT_PROPS["mass"])))
MASS_OBJECT_PROPS["mass"] = OBJECT_MASS

NUM_PARTICLES = int(os.environ.get("NUM_PARTICLES", "100"))
MEASUREMENT_STEPS = int(os.environ.get("NUM_FILTER_STEPS", "1000"))
ESS_THRESHOLD = float(os.environ.get("RESAMPLE_ESS_RATIO", "0.5"))
MASS_SENSOR = os.environ.get("MASS_SENSOR", "torque_y")
MASS_SIGMA = float(os.environ.get("MASS_SIGMA", "0.08"))
NOISE_STD = float(os.environ.get("NOISE_STD", "0.0"))
EXECUTION = os.environ.get("EXECUTION", "local")
PHYSICS = os.environ.get("PHYSICS", "cpu")
DEVICE = os.environ.get("DEVICE") or None
RAY_ADDRESS = os.environ.get("RAY_ADDRESS", "ray://127.0.0.1:10001")
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", "1"))
GPU_PER_WORKER = float(os.environ.get("GPU_PER_WORKER", "0.0"))
HEADLESS = os.environ.get("HEADLESS", "true").lower() not in {"0", "false", "no", "off"}
SHOW_CONTROL_SIM = os.environ.get("SHOW_CONTROL_SIM", "true").lower() in {"1", "true", "yes", "on"}
MODEL = os.environ.get("MODEL", str(DEMO_DIR / "scene" / "scene_mass.xml"))
FAST_WARMUP = os.environ.get("FAST_WARMUP", "true").lower() in {"1", "true", "yes", "on"}
SMOOTH_WARMUP = os.environ.get("SMOOTH_WARMUP", "true").lower() in {"1", "true", "yes", "on"}



def build_control_robot() -> MujocoRobot:
    model, data = load_mujoco_model(MODEL)
    modify_object_properties(model, data, "object", MASS_OBJECT_PROPS)
    viewer = None
    if not HEADLESS and SHOW_CONTROL_SIM and os.environ.get("DISPLAY"):
        print(f"[Viewer] opening MuJoCo control simulation (particle physics={PHYSICS})")
        viewer = mujoco.viewer.launch_passive(model, data)
    elif HEADLESS or not SHOW_CONTROL_SIM:
        print("[Viewer] disabled: requires HEADLESS=0 SHOW_CONTROL_SIM=1")
    else:
        print("[Viewer] disabled: DISPLAY is not set")
    return MujocoRobot(model, data, dt=0.005, viewer=viewer)


def close_control_robot(robot: MujocoRobot) -> None:
    viewer = getattr(robot, "viewer", None)
    if viewer is not None:
        viewer.close()
        robot.viewer = None
        time.sleep(0.2)


def build_plan(robot: MujocoRobot) -> tuple[list[dict], list[Step]]:
    FrankaKinematics.configure(str(DEMO_DIR / "scene" / "fr3v2_nohand.xml"), "gripper")
    obj_pos = np.asarray(MASS_OBJECT_PROPS["pos"], dtype=float)

    print("Planning grab and lift...")
    grab_controls, _ = plan_grab_and_lift(
        robot.get_joints_pos(),
        obj_pos,
        lift_height=0.1,
        dt=robot.dt,
        max_velocity=2.5,
        settle_time=0.5,
        close_time=0.3,
        hold_time=0.0,
    )

    print("Planning forward presentation...")
    forward_quat = np.array([0.5, 0.5, 0.5, 0.5])
    current_joints = np.asarray(grab_controls[-1]["joints"], dtype=float)
    current_pos, _ = FrankaKinematics.forward(current_joints)
    target_pos = current_pos + np.array([0.0, 0.15, 0.15])
    target_joints = FrankaKinematics.inverse(current_joints, target_pos, forward_quat)[:7]
    traj_move = plan_joints_trajectory(current_joints, target_joints, max_velocity=0.5, dt=robot.dt)
    present_controls = [
        {"joints": joints[:7].tolist(), "gripper": 0.0}
        for joints in traj_move
    ]

    # Measurement happens on the final moving part of the presentation trajectory.
    # There is no repeated hold/settle tail: when these controls end, the PF loop ends.
    n_measure = min(MEASUREMENT_STEPS, len(present_controls))
    warmup_controls = grab_controls + (present_controls[:-n_measure] if n_measure else present_controls)
    measured_controls = present_controls[-n_measure:] if n_measure else []
    measured_trajectory = [Step(control=control) for control in measured_controls]
    return warmup_controls, measured_trajectory


def run_warmup_controls(robot: MujocoRobot, controls: list[dict], *, smooth: bool) -> None:
    import mujoco

    for control in controls:
        robot.apply_control(control)
        mujoco.mj_step(robot.model, robot.data)
        step_num = int(robot.data.time / robot.model.opt.timestep)
        logging.info(f"[CONTROL] step={step_num}")
        if smooth:
            robot.sync()
    if robot.viewer is not None and not smooth:
        robot.viewer.sync()


def warm_particle_backend(scene: Scene, backend: Backend, problem: MassProblem, robot: MujocoRobot) -> None:
    print("[Startup] waiting for particle backend before starting control simulation...", flush=True)
    started = time.perf_counter()
    # One no-op step forces the first simulator rollout. For Warp this is where
    # CUDA kernels/modules may compile; doing it here avoids a visible pause
    # when the smooth control simulation starts or when measurement begins.
    run(problem=problem, steps=[Step(control={}, observation={})], backend=backend, scene=scene, robot=robot)
    print(f"[Startup] particle backend compiled and ready after {time.perf_counter() - started:.3f}s", flush=True)


def build_backend() -> Backend:
    addr = None if EXECUTION == "local" else RAY_ADDRESS
    return Backend(
        particles=NUM_PARTICLES,
        execution=EXECUTION,
        physics=PHYSICS,
        device=DEVICE,
        num_actors=NUM_WORKERS,
        gpus_per_actor=GPU_PER_WORKER,
        cpus_per_actor=1.0,
        ray_address=addr,
    )


def print_results(result, duration_s: float) -> float:
    estimate = float(np.asarray(result.estimate).reshape(-1)[0])
    print("\n" + "=" * 40)
    print("FINAL MASS ESTIMATION RESULTS")
    print("=" * 40)
    print(f"True Object Mass : {OBJECT_MASS:.3f} kg")
    print(f"Filter Est. Mass : {estimate:.3f} kg")
    print(f"Abs error        : {abs(estimate - OBJECT_MASS):.3f} kg")
    print(f"Duration         : {duration_s:.3f} s")
    print("=" * 40 + "\n")
    return estimate


def measurement_result(result):
    history = dict(result.history)
    keep = MEASUREMENT_STEPS + 1
    for key in ("particles", "estimates", "weights", "resampled"):
        values = history.get(key)
        if values is not None and len(values) > keep:
            history[key] = values[-keep:]
    return type(result)(
        estimate=result.estimate,
        particles=result.particles,
        weights=result.weights,
        history=history,
        metrics=result.metrics,
        resources=result.resources,
        metrics_history=result.metrics_history[-MEASUREMENT_STEPS:],
        inference_loop_wall_times_ms=result.inference_loop_wall_times_ms[-MEASUREMENT_STEPS:],
        inference_loop_stage_times_ms=result.inference_loop_stage_times_ms[-MEASUREMENT_STEPS:],
    )


def plot_results(result) -> None:
    output_folder = "saved_plots"
    plot_particle_evolution(
        measurement_result(result),
        dimension=0,
        ylabel="Estimated Mass (kg)",
        true_pos=OBJECT_MASS,
        min_val=MIN_MASS,
        max_val=MAX_MASS,
        save_path=f"{output_folder}/mass_evolution.png",
    )


def main() -> None:
    print("Initializing Environment...")
    print(
        f"[Debug] true mass={OBJECT_MASS:.3f} kg  "
        f"prior=[{MIN_MASS:.3f}, {MAX_MASS:.3f}]  sensor={MASS_SENSOR} "
        f"sigma={MASS_SIGMA:.6f} noise_std={NOISE_STD:.3f}"
    )
    robot = build_control_robot()
    warmup_controls, measured_steps = build_plan(robot)
    scene = Scene(model=MODEL, object_props=dict(MASS_OBJECT_PROPS), dt=robot.dt)
    backend = build_backend()
    problem = MassProblem(
        prior=(MIN_MASS, MAX_MASS),
        sensor=MASS_SENSOR,
        sigma=MASS_SIGMA,
        noise_std=NOISE_STD,
        resample_ess_ratio=ESS_THRESHOLD,
    )
    warm_particle_backend(scene, backend, problem, robot)
    if FAST_WARMUP:
        mode = "smooth" if SMOOTH_WARMUP else "fast"
        print(f"Running {mode} control warmup outside PF: {len(warmup_controls)} steps", flush=True)
        run_warmup_controls(robot, warmup_controls, smooth=SMOOTH_WARMUP)
        steps = measured_steps
        print("[Startup] particle filter will run only the final trajectory controls", flush=True)
    else:
        pre_measure = [Step(control=control, observation={}) for control in warmup_controls]
        print(f"Running full trajectory through PF: {len(warmup_controls) + len(measured_steps)} steps", flush=True)
        steps = pre_measure + measured_steps
        print("[Startup] particle filter will sync before first visible control step", flush=True)
    print(f"Filter steps: {len(steps)} (warmup={0 if FAST_WARMUP else len(warmup_controls)} measurement_trajectory={len(measured_steps)})", flush=True)

    print("Turning on particle filter...")
    started = time.perf_counter()
    try:
        result = run(problem=problem, steps=steps, backend=backend, scene=scene, robot=robot)
    finally:
        close_control_robot(robot)
    duration_s = time.perf_counter() - started

    print_results(result, duration_s)
    plot_results(result)
    sys.exit(0)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
