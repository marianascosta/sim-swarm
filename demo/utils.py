from __future__ import annotations

import os
import threading
import time
from abc import ABC
from abc import abstractmethod
from pathlib import Path
from typing import Callable

import mujoco
import matplotlib.pyplot as plt
import numpy as np


DEMO_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

FRANKA_HOME_QPOS = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])

DEFAULT_OBJECT_PROPS = {
    "mass": 1.0,
    "pos": (0.55, 0.15, 0.07),
    "angle": np.radians(0),
}

DEFAULT_OBJECT_PROPS2 = {
    "type": "box",
    "size": (0.03, 0.03, 0.03),
    "mass": 0.100,
    "pos": (0.55, 0.15, 0.031),
    "angle": np.radians(0),
}


# ---------------------------------------------------------------------------
# Robot execution
# ---------------------------------------------------------------------------

def execute_trajectory(robot, trajectory, callback=None):
    for qpos in trajectory:
        robot.move_joints(qpos)
        if callback:
            callback()
        robot.sync()
    print("[DEBUG] Trajectory execution completed")


# ---------------------------------------------------------------------------
# MuJoCo helpers
# ---------------------------------------------------------------------------

def load_mujoco_model(xml_path):
    try:
        model = mujoco.MjModel.from_xml_path(xml_path)  # type: ignore
        data = mujoco.MjData(model)  # type: ignore
    except ValueError as e:
        raise ValueError(f"Error loading MuJoCo XML from {xml_path}: {e}")
    data.qpos[:7] = FRANKA_HOME_QPOS
    data.ctrl[:7] = FRANKA_HOME_QPOS
    mujoco.mj_forward(model, data)  # type: ignore
    return model, data


def modify_object_properties(model, data, body_name, props):
    try:
        body_id = model.body(body_name).id
        geom_start = model.body_geomadr[body_id]
        geom_num = model.body_geomnum[body_id]
    except KeyError:
        print(f"ERROR: Body {body_name!r} not found!")
        return

    saved_qpos = data.qpos.copy()
    saved_qvel = data.qvel.copy()
    saved_ctrl = data.ctrl.copy()

    type_map = {
        "box": mujoco.mjtGeom.mjGEOM_BOX,
        "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
        "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE,
        "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
    }
    for i in range(geom_num):
        geom_id = geom_start + i
        if "type" in props and props["type"] in type_map:
            model.geom_type[geom_id] = type_map[props["type"]]
        if "size" in props:
            model.geom_size[geom_id] = np.array(props["size"])
        if "friction" in props:
            model.geom_friction[geom_id] = np.array(props["friction"])
        if "solref" in props:
            model.geom_solref[geom_id] = np.array(props["solref"])
        if "solimp" in props:
            model.geom_solimp[geom_id] = np.array(props["solimp"])

    if "mass" in props:
        model.body_mass[body_id] = props["mass"]

    mujoco.mj_setConst(model, data)
    data.qpos[:] = saved_qpos
    data.qvel[:] = saved_qvel
    data.ctrl[:] = saved_ctrl

    if "pos" in props or "angle" in props:
        jnt_adr = model.body_jntadr[body_id]
        if jnt_adr != -1:
            qpos_adr = model.jnt_qposadr[jnt_adr]
            dof_adr = model.jnt_dofadr[jnt_adr]
            if "pos" in props:
                data.qpos[qpos_adr:qpos_adr + 3] = np.array(props["pos"])
            if "angle" in props:
                quat = np.zeros(4)
                mujoco.mju_euler2Quat(quat, np.array([0.0, 0.0, props["angle"]]), "XYZ")
                data.qpos[qpos_adr + 3:qpos_adr + 7] = quat
            data.qvel[dof_adr:dof_adr + 6] = 0.0

    mujoco.mj_forward(model, data)


class MujocoRobot:
    def __init__(self, model, data, dt=0.002, viewer=None):
        self.model = model
        self.data = data
        self.viewer = viewer
        self.dt = dt
        self._last_render_time = time.time()
        self._last_step_time = time.perf_counter()
        self._traj_stop = None
        self._traj_thread = None

        self.force_sensor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "hand_force")
        self.force_address = None if self.force_sensor_id == -1 else model.sensor_adr[self.force_sensor_id]
        self.torque_sensor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "hand_torque")
        self.torque_address = None if self.torque_sensor_id == -1 else model.sensor_adr[self.torque_sensor_id]
        self.ee_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "pinch_site")

    def move_joints(self, pos):
        self.data.ctrl[:7] = pos[:7]
        mujoco.mj_step(self.model, self.data)

    def move_gripper(self, width):
        if self.model.nu > 7:
            self.data.ctrl[7] = width * 255 / 0.08

    def get_joints_pos(self):
        return self.data.qpos[:7].copy()

    def get_joints_vel(self):
        return self.data.qvel[:7].copy()

    def get_ee_pos(self):
        return self.data.site_xpos[self.ee_site_id].copy()

    def get_torque_reads(self):
        local_torque = np.zeros(3) if self.torque_address is None else self.data.sensordata[self.torque_address:self.torque_address + 3]
        return -(self.data.site_xmat[self.ee_site_id].reshape(3, 3) @ local_torque)

    def get_force_reads(self):
        local_force = np.zeros(3) if self.force_address is None else self.data.sensordata[self.force_address:self.force_address + 3]
        return -(self.data.site_xmat[self.ee_site_id].reshape(3, 3) @ local_force)

    def sync(self):
        if self.viewer is not None:
            current_time = time.time()
            if current_time - self._last_render_time > 0.016:
                self.viewer.sync()
                self._last_render_time = current_time
        target_time = self._last_step_time + self.dt
        while time.perf_counter() < target_time:
            pass
        self._last_step_time = time.perf_counter()

    def move_trajectory_async(self, trajectory, dt2=None):
        dt2 = self.dt if dt2 is None else dt2
        self.stop_arm()
        stop_evt = threading.Event()
        self._traj_stop = stop_evt

        def run():
            for qpos in trajectory:
                if stop_evt.is_set():
                    return
                target = time.perf_counter() + dt2
                self.data.ctrl[:7] = qpos[:7]
                mujoco.mj_step(self.model, self.data)
                if self.viewer is not None:
                    self.viewer.sync()
                while time.perf_counter() < target:
                    if stop_evt.is_set():
                        return

        self._traj_thread = threading.Thread(target=run, daemon=True)
        self._traj_thread.start()

    def move_trajectory(self, trajectory, dt2=None):
        for qpos in trajectory:
            self.move_joints(qpos)
            self.sync()

    def stop_arm(self):
        if self._traj_stop is not None:
            self._traj_stop.set()
        if self._traj_thread is not None and self._traj_thread.is_alive():
            self._traj_thread.join()

    def wait_seconds(self, duration):
        time.sleep(duration)


class RealRobot:
    def __init__(self, *args, **kwargs):
        raise ImportError("RealRobot is not bundled in the self-contained demo utilities.")


def initialize_mujoco_env(object_properties=DEFAULT_OBJECT_PROPS, dt=0.002):
    xml_path = DEMO_DIR / "scene" / "scene.xml"
    model, data = load_mujoco_model(str(xml_path))
    modify_object_properties(model, data, "object", object_properties)
    return MujocoRobot(model, data, dt=dt)


# ---------------------------------------------------------------------------
# Kinematics
# ---------------------------------------------------------------------------

class IKProblem(ABC):
    @abstractmethod
    def get_s(self, theta: np.ndarray) -> np.ndarray: ...
    @abstractmethod
    def get_e(self, s: np.ndarray, t: np.ndarray) -> np.ndarray: ...
    @abstractmethod
    def get_jacobian(self, s: np.ndarray, theta: np.ndarray) -> np.ndarray: ...
    @abstractmethod
    def step(self, J: np.ndarray, e: np.ndarray) -> np.ndarray: ...
    @abstractmethod
    def clamp_to_limits(self, theta: np.ndarray) -> np.ndarray: ...


class StepMethods:
    @staticmethod
    def SDLS(J: np.ndarray, e: np.ndarray, gamma_max: float = np.pi / 4, eps: float = 1e-6) -> np.ndarray:
        m, n = J.shape
        num_effectors = m // 3
        U, sigma, Vt = np.linalg.svd(J, full_matrices=False)
        V = Vt.T
        J_reshaped = J.reshape(num_effectors, 3, n)
        rho = np.linalg.norm(J_reshaped, axis=1)
        U_reshaped = U.reshape(num_effectors, 3, -1)
        N = np.sum(np.linalg.norm(U_reshaped, axis=1), axis=0)
        rho_sum = np.sum(rho, axis=0)
        M_unscaled = np.abs(V).T @ rho_sum
        phi = np.zeros(n)
        for i, s_i in enumerate(sigma):
            if s_i < eps:
                continue
            inv_sigma = 1.0 / s_i
            M_i = inv_sigma * M_unscaled[i]
            gamma_i = gamma_max if M_i < 1e-9 else min(1.0, N[i] / M_i) * gamma_max
            alpha_i = np.dot(e, U[:, i])
            w = inv_sigma * alpha_i * V[:, i]
            phi += StepMethods._clamp_max_abs(w, gamma_i)
        return StepMethods._clamp_max_abs(phi, gamma_max)

    @staticmethod
    def _clamp_max_abs(w: np.ndarray, d: float) -> np.ndarray:
        norm = np.max(np.abs(w))
        return w * (d / norm) if norm > d else w


def solve_IKProblem(problem: IKProblem, theta: np.ndarray, t: np.ndarray,
                    tol: float = 1e-6, max_iter: int = 500) -> np.ndarray:
    theta = theta.copy()
    for i in range(max_iter):
        s = problem.get_s(theta)
        e = problem.get_e(s, t)
        error = np.linalg.norm(e)
        if error < tol:
            return theta
        J = problem.get_jacobian(s, theta)
        theta += problem.step(J, e)
        theta = problem.clamp_to_limits(theta)
    print(f"[IK Info] Did not converge in {i} iterations with error: {error:.2e}.")
    return theta


class MujocoPoseIK(IKProblem):
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, site_name: str, step_method: Callable):  # type: ignore
        self.model = model
        self.data = data
        self.step_method = step_method
        try:
            self.site_id = model.site(site_name).id
        except KeyError:
            raise ValueError(f"Site '{site_name}' not found in model.")
        self.J = np.zeros((6, self.model.nv))
        self.jac_pos = self.J[:3, :]
        self.jac_rot = self.J[3:, :]

    def get_s(self, theta: np.ndarray) -> np.ndarray:
        self.data.qpos[:] = theta
        mujoco.mj_forward(self.model, self.data)  # type: ignore
        pos = self.data.site_xpos[self.site_id]
        rmat = self.data.site_xmat[self.site_id]
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, rmat)  # type: ignore
        return np.concatenate([pos, quat])

    def get_e(self, s: np.ndarray, t: np.ndarray) -> np.ndarray:
        curr_quat = np.ascontiguousarray(s[3:], dtype=np.float64)
        targ_quat = np.ascontiguousarray(t[3:], dtype=np.float64)
        e_pos = t[:3] - s[:3]
        e_rot_local = np.zeros(3, dtype=np.float64)
        mujoco.mju_subQuat(e_rot_local, targ_quat, curr_quat)  # type: ignore
        R = self.data.site_xmat[self.site_id].reshape(3, 3)
        e_rot_global = np.zeros(3, dtype=np.float64)
        mujoco.mju_mulMatVec(e_rot_global, R, e_rot_local)  # type: ignore
        return np.concatenate([e_pos, e_rot_global])

    def get_jacobian(self, s: np.ndarray, theta: np.ndarray) -> np.ndarray:
        self.data.qpos[:] = theta
        mujoco.mj_forward(self.model, self.data)  # type: ignore
        mujoco.mj_jacSite(self.model, self.data, self.jac_pos, self.jac_rot, self.site_id)  # type: ignore
        return self.J

    def step(self, J: np.ndarray, e: np.ndarray) -> np.ndarray:
        return self.step_method(J, e)

    def clamp_to_limits(self, theta: np.ndarray) -> np.ndarray:
        for j in range(self.model.nv):
            if self.model.jnt_limited[j]:
                theta[j] = np.clip(theta[j], self.model.jnt_range[j, 0], self.model.jnt_range[j, 1])
        return theta


class FrankaKinematics:
    _model = None
    _data = None
    _solver_instance: MujocoPoseIK
    _ee_site_name = "gripper"

    @classmethod
    def _initialize(cls):
        if cls._model is None:
            xml_path = str(DEMO_DIR / "scene" / "fr3v2_nohand.xml")
            if not os.path.exists(xml_path):
                raise FileNotFoundError(f"Franka XML not found at {xml_path}")
            cls._model, cls._data = load_mujoco_model(xml_path)
            cls._solver_instance = MujocoPoseIK(cls._model, cls._data, cls._ee_site_name, StepMethods.SDLS)

    @classmethod
    def inverse(cls, start_joints, target_pos, target_quat, tolerance=1e-6, max_iterations=500):
        cls._initialize()
        cls._solver_instance.step_method = StepMethods.SDLS
        return solve_IKProblem(
            cls._solver_instance,
            start_joints,
            np.concatenate([target_pos, target_quat]),
            tol=tolerance,
            max_iter=max_iterations,
        )

    @classmethod
    def forward(cls, joints):
        cls._initialize()
        cls._data.qpos[:7] = joints
        mujoco.mj_kinematics(cls._model, cls._data)  # type: ignore
        site_id = mujoco.mj_name2id(cls._model, mujoco.mjtObj.mjOBJ_SITE, cls._ee_site_name)  # type: ignore
        pos = cls._data.site_xpos[site_id].copy()
        mat = cls._data.site_xmat[site_id]
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, mat)  # type: ignore
        return pos, quat


# ---------------------------------------------------------------------------
# Trajectory planning
# ---------------------------------------------------------------------------

def plan_joints_trajectory(start_joints: np.ndarray, target_joints: np.ndarray,
                            max_velocity: float, dt: float) -> np.ndarray:
    distance = np.abs(target_joints - start_joints)
    duration = np.max(distance / max_velocity)
    total_steps = int(np.ceil(duration / dt))
    return np.linspace(start_joints, target_joints, total_steps + 1)[1:]


def plan_settle_trajectory(joints: np.ndarray, time: float, dt: float) -> np.ndarray:
    return np.tile(joints, (int(time / dt), 1))


def stitch_trajectories(*trajectories: np.ndarray) -> np.ndarray:
    return np.concatenate(trajectories, axis=0)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_estimation_cloud(
    particle_filter,
    dimension=0,
    ylabel=None,
    axis=None,
    true_pos=None,
    min_val=None,
    max_val=None,
    save_path=None,
    max_steps=None,
    title=None,
):
    particles_np = np.asarray(particle_filter.history["particles"])
    estimates_np = np.asarray(particle_filter.history["estimates"])
    weights_np = np.asarray(particle_filter.history["weights"])

    if particles_np.size == 0:
        print("[Plotting] Warning: No data in filter history to plot.")
        return None

    if max_steps is not None:
        max_history_len = int(max_steps) + 1
        if max_history_len > 0 and len(particles_np) > max_history_len:
            particles_np = particles_np[-max_history_len:]
            estimates_np = estimates_np[-max_history_len:]
            weights_np = weights_np[-max_history_len:]

    dimension, title_name, ylabel = _resolve_plot_axis(axis, dimension, ylabel)

    if particles_np.ndim == 2:
        num_steps, num_particles = particles_np.shape
        particle_vals = particles_np.reshape(-1)
        estimate_vals = estimates_np.reshape(-1)
    else:
        num_steps, num_particles, particle_dim = particles_np.shape
        if particle_dim == 1:
            dimension = 0
        if dimension >= particle_dim:
            print(f"[Plotting] Error: dimension {dimension} requested but history has {particle_dim}.")
            return None
        particle_vals = particles_np[:, :, dimension].reshape(-1)
        estimate_vals = estimates_np if estimates_np.ndim == 1 else estimates_np[:, dimension]

    if axis == "theta":
        particle_vals = np.degrees(particle_vals)
        estimate_vals = np.degrees(estimate_vals)

    weights = weights_np.reshape(-1)
    particle_steps = particle_vals.reshape(num_steps, num_particles)
    weight_steps = weights.reshape(num_steps, num_particles)

    band_low = np.array([_weighted_quantile(particle_steps[i], weight_steps[i], 0.05) for i in range(num_steps)])
    band_mid_low = np.array([_weighted_quantile(particle_steps[i], weight_steps[i], 0.25) for i in range(num_steps)])
    band_mid_high = np.array([_weighted_quantile(particle_steps[i], weight_steps[i], 0.75) for i in range(num_steps)])
    band_high = np.array([_weighted_quantile(particle_steps[i], weight_steps[i], 0.95) for i in range(num_steps)])

    steps = np.linspace(0, int(max_steps), num_steps) if max_steps is not None else np.arange(num_steps)

    _apply_plot_style()
    fig, ax = plt.subplots(figsize=(10.5, 6.0), dpi=150, constrained_layout=True)

    ax.fill_between(steps, band_low, band_high, color="#56B4E9", alpha=0.14, linewidth=0, label="90% particle interval")
    ax.fill_between(steps, band_mid_low, band_mid_high, color="#56B4E9", alpha=0.26, linewidth=0, label="50% particle interval")
    ax.plot(steps, estimate_vals, color="#0072B2", linewidth=3.2, solid_capstyle="round", label="Estimate", zorder=4)

    if true_pos is not None:
        ax.axhline(y=true_pos, color="#666666", linestyle="--", linewidth=1.6, label="Ground truth", zorder=3)
        final_error = float(abs(estimate_vals[-1] - true_pos))
        ax.annotate(
            f"Final error = {final_error:.3f}",
            xy=(steps[-1], estimate_vals[-1]),
            xytext=(-8, 18),
            textcoords="offset points",
            ha="right",
            va="bottom",
            fontsize=11,
            color="#111111",
            arrowprops={"arrowstyle": "-", "color": "#555555", "linewidth": 0.9, "shrinkA": 0, "shrinkB": 4},
        )

    if min_val is not None and max_val is not None:
        data_low = min(float(np.min(band_low)), float(np.min(estimate_vals)), min_val)
        data_high = max(float(np.max(band_high)), float(np.max(estimate_vals)), max_val)
    else:
        data_low = min(float(np.min(band_low)), float(np.min(estimate_vals)))
        data_high = max(float(np.max(band_high)), float(np.max(estimate_vals)))
    if true_pos is not None:
        data_low = min(data_low, float(true_pos))
        data_high = max(data_high, float(true_pos))
    padding = max((data_high - data_low) * 0.08, 1e-6)
    ax.set_ylim(data_low - padding, data_high + padding)
    ax.set_xlim(steps[0], steps[-1])
    ax.set_title(title or f"{title_name} state estimate convergence")
    ax.set_xlabel("Step")
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="both", which="major", length=5, width=0.9)
    ax.grid(True, which="major", color="#C7C7C7", linewidth=0.8, alpha=0.32)
    ax.legend(loc="upper right", ncol=2, fontsize=10.5, handlelength=2.2, columnspacing=1.2)

    if save_path:
        _save_figure(fig, save_path, title_name)
        plt.close(fig)
    else:
        plt.show()
    return fig


def plot_performance_metrics(gpu_metrics, step_metrics, save_path=None):
    if not step_metrics:
        print("[Plotting] Warning: No step metrics to plot.")
        return []

    steps = np.asarray([r["step"] for r in step_metrics], dtype=int)
    throughput = np.asarray([r["steps_per_second"] for r in step_metrics], dtype=float)
    latency_ms = np.asarray([r["end_to_end_latency_ms"] for r in step_metrics], dtype=float)

    memory_steps = np.asarray([r["step"] for r in gpu_metrics], dtype=int)
    memory_used = np.asarray([r["memory_used_mb"] for r in gpu_metrics], dtype=float)
    utilization = np.asarray([r["utilization_pct"] for r in gpu_metrics], dtype=float)

    valid_memory = np.isfinite(memory_used)
    valid_utilization = np.isfinite(utilization)
    valid_throughput = np.isfinite(throughput)
    valid_latency = np.isfinite(latency_ms)

    base_path = _plot_base_path(save_path)
    _apply_plot_style()
    generated = []

    if np.any(valid_memory):
        generated.append(_plot_single_metric(
            memory_steps[valid_memory], memory_used[valid_memory],
            "GPU memory over filter steps", "Step", "GPU memory (MiB)", "GPU memory", "#084594",
            _plot_metric_path(base_path, "gpu_memory"),
        ))
    if np.any(valid_utilization):
        generated.append(_plot_single_metric(
            memory_steps[valid_utilization], utilization[valid_utilization],
            "CUDA GPU utilisation during propagation", "Step", "GPU utilisation (%)", "CUDA GPU utilisation", "#08519C",
            _plot_metric_path(base_path, "gpu_utilisation_pct"), ylim=(0.0, 100.0),
        ))
    if np.any(valid_throughput):
        generated.append(_plot_single_metric(
            steps[valid_throughput], throughput[valid_throughput],
            "Particle-filter throughput", "Step", "Steps / s", "Steps / second", "#2171B5",
            _plot_metric_path(base_path, "steps_per_second"),
        ))
    if np.any(valid_latency):
        generated.append(_plot_latency(steps[valid_latency], latency_ms[valid_latency],
                                       _plot_metric_path(base_path, "latency")))
    return generated


def _apply_plot_style():
    plt.rcParams.update({
        "axes.edgecolor": "#222222", "axes.facecolor": "white",
        "axes.labelcolor": "#111111", "axes.labelsize": 13,
        "axes.linewidth": 1.0, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlepad": 10, "axes.titlesize": 15, "axes.titleweight": "semibold",
        "figure.facecolor": "white", "font.family": "DejaVu Sans", "font.size": 12,
        "legend.frameon": False,
        "xtick.color": "#222222", "xtick.labelsize": 11,
        "ytick.color": "#222222", "ytick.labelsize": 11,
    })


def _plot_single_metric(x, y, title, xlabel, ylabel, label, color, save_path=None, ylim=None):
    fig, ax = plt.subplots(figsize=(10.0, 5.4), dpi=150, constrained_layout=True)
    ax.plot(x, y, color=color, linewidth=2.6, solid_capstyle="round", label=label)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(True, which="major", color="#C7C7C7", linewidth=0.8, alpha=0.32)
    ax.tick_params(axis="both", which="major", length=5, width=0.9)
    ax.legend(loc="upper right", fontsize=10.5)
    if save_path:
        _save_figure(fig, save_path, "performance metric")
    plt.show()
    return fig


def _plot_latency(x, latency_ms, save_path=None):
    fig, ax = plt.subplots(figsize=(10.0, 5.4), dpi=150, constrained_layout=True)
    ax.plot(x, latency_ms, color="#6BAED6", linewidth=1.6, alpha=0.72, label="End-to-end latency")
    ax.set_title("End-to-end step latency")
    ax.set_xlabel("Step")
    ax.set_ylabel("Latency (ms)")
    ax.grid(True, which="major", color="#C7C7C7", linewidth=0.8, alpha=0.32)
    ax.tick_params(axis="both", which="major", length=5, width=0.9)
    ax.legend(loc="upper right", fontsize=10.0)
    if save_path:
        _save_figure(fig, save_path, "latency metric")
    plt.show()
    return fig


def _plot_base_path(save_path):
    if save_path is None:
        return None
    root, ext = os.path.splitext(save_path)
    return root, ext or ".png"


def _plot_metric_path(base_path, metric_name):
    if base_path is None:
        return None
    root, ext = base_path
    return f"{root}_{metric_name}{ext}"


def _save_figure(fig, save_path, label):
    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"[Plotting] Saved {label} plot to: {save_path}")


def _weighted_quantile(values, weights, quantile):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if values.size == 0:
        return 0.0
    if float(np.sum(weights)) <= 0.0:
        return float(np.quantile(values, quantile))
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    cumulative /= cumulative[-1]
    return float(np.interp(quantile, cumulative, values[order]))


def _resolve_plot_axis(axis, dimension, ylabel):
    if axis is None:
        title_name = f"Dimension {dimension}"
        return dimension, title_name, ylabel or f"Estimate value (dim {dimension})"
    axis = axis.lower()
    if axis == "x":
        return 0, "X", ylabel or "X position (m)"
    if axis == "y":
        return 1, "Y", ylabel or "Y position (m)"
    if axis == "theta":
        return 2, "Theta", ylabel or "Angle (deg)"
    raise ValueError("axis must be one of None, 'x', 'y', or 'theta'")

# ---------------------------------------------------------------------------
# Cartesian planning and sweep skills
# ---------------------------------------------------------------------------

def quaternion_slerp(q0: np.ndarray, q1: np.ndarray, fraction: float) -> np.ndarray:
    q0 = np.asarray(q0, dtype=float) / np.linalg.norm(q0)
    q1 = np.asarray(q1, dtype=float) / np.linalg.norm(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        result = q0 + fraction * (q1 - q0)
        return result / np.linalg.norm(result)
    theta_0 = np.arccos(dot)
    sin_theta_0 = np.sin(theta_0)
    theta_fraction = theta_0 * fraction
    s0 = np.cos(theta_fraction) - dot * np.sin(theta_fraction) / sin_theta_0
    s1 = np.sin(theta_fraction) / sin_theta_0
    return s0 * q0 + s1 * q1


def plan_cartesian_trajectory(
    start_joints: np.ndarray,
    target_pos: np.ndarray,
    target_quat: np.ndarray,
    max_velocity: float,
    dt: float,
) -> np.ndarray:
    start_pos, start_quat = FrankaKinematics.forward(start_joints)
    distance = np.linalg.norm(target_pos - start_pos)
    duration = 1.0 if distance < 1e-4 else distance / max_velocity
    total_steps = int(np.ceil(duration / dt))
    fractions = np.linspace(0.0, 1.0, total_steps + 1)[1:]

    joints_traj = []
    current_joints = start_joints
    for frac in fractions:
        waypoint_pos = start_pos + frac * (target_pos - start_pos)
        waypoint_quat = quaternion_slerp(start_quat, target_quat, frac)
        current_joints = FrankaKinematics.inverse(current_joints, waypoint_pos, waypoint_quat)
        joints_traj.append(current_joints)
    return np.asarray(joints_traj)


def detect_contact(measurements, threshold=0.3):
    return np.linalg.norm(measurements) > threshold


def visualize_particles(viewer, particles, weights, fixed_z=0.04, fixed_x=0.55):
    if viewer is None or len(particles) == 0:
        return

    viewer.user_scn.ngeom = 0
    dim = particles.shape[1] if len(particles.shape) > 1 else 1
    max_w = np.max(weights) if np.max(weights) > 1e-10 else 1e-10
    norm_w = np.clip(weights / max_w, 0.0, 1.0)

    rgba = np.zeros((len(particles), 4))
    rgba[:, 3] = 1.0
    low = norm_w < 0.5
    rgba[low, 1] = norm_w[low] * 2.0
    rgba[low, 2] = 1.0 - norm_w[low] * 2.0
    rgba[~low, 0] = (norm_w[~low] - 0.5) * 2.0
    rgba[~low, 1] = 1.0 - (norm_w[~low] - 0.5) * 2.0

    pos_3d = np.zeros((len(particles), 3))
    if dim == 1:
        pos_3d[:, 0] = fixed_x
        pos_3d[:, 1] = particles[:, 0]
    else:
        pos_3d[:, 0] = particles[:, 0]
        pos_3d[:, 1] = particles[:, 1]
    pos_3d[:, 2] = fixed_z

    mat_3d = np.zeros((len(particles), 9))
    mat_3d[:, 0] = 1.0
    mat_3d[:, 4] = 1.0
    mat_3d[:, 8] = 1.0

    for i in range(len(particles)):
        if viewer.user_scn.ngeom >= viewer.user_scn.maxgeom:
            break
        mujoco.mjv_initGeom(
            viewer.user_scn.geoms[viewer.user_scn.ngeom],
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=np.array([0.005, 0.0, 0.0]),
            pos=pos_3d[i],
            mat=mat_3d[i],
            rgba=rgba[i],
        )
        viewer.user_scn.ngeom += 1


def move_to_home(robot, velocity=0.5, real=True):
    print("Closing Gripper...")
    robot.move_gripper(0.00)
    print("Planning trajectory to Home...")
    traj_move = plan_joints_trajectory(robot.get_joints_pos(), FRANKA_HOME_QPOS, max_velocity=velocity, dt=robot.dt)
    traj_settle = plan_settle_trajectory(traj_move[-1], time=0.5, dt=robot.dt)
    full_home_traj = stitch_trajectories(traj_move, traj_settle)
    print("Moving to Home...")
    if real:
        robot.move_trajectory(full_home_traj, robot.dt)
    else:
        execute_trajectory(robot, full_home_traj)
    print("Robot is homed and settled.")


def _get_interpolated_qpos(trajectory, dt, elapsed_time):
    max_time = (len(trajectory) - 1) * dt
    t = max(0.0, min(elapsed_time, max_time))
    index_float = t / dt
    idx_low = int(np.floor(index_float))
    idx_high = min(int(np.ceil(index_float)), len(trajectory) - 1)
    if idx_low == idx_high:
        return trajectory[idx_low]
    weight = index_float - idx_low
    return (1.0 - weight) * np.asarray(trajectory[idx_low]) + weight * np.asarray(trajectory[idx_high])


def _prepare_sweep(robot, current_joints, start_pos, sweep_direction, target_quat, sweep_vel, safety_distance):
    prep_pos = start_pos - sweep_direction * safety_distance
    hover_pos = prep_pos + np.array([0.0, 0.0, 0.1])

    hover_traj = plan_cartesian_trajectory(current_joints, hover_pos, target_quat, 0.2, robot.dt)
    traj_hover = stitch_trajectories(hover_traj, plan_settle_trajectory(hover_traj[-1], 0.5, robot.dt))

    prep_traj = plan_cartesian_trajectory(traj_hover[-1], prep_pos, target_quat, 0.2, robot.dt)
    traj_prep = stitch_trajectories(prep_traj, plan_settle_trajectory(prep_traj[-1], 0.5, robot.dt))

    start_traj = plan_cartesian_trajectory(traj_prep[-1], start_pos, target_quat, sweep_vel, robot.dt)

    print(f"\n--- Starting Sweep ({int(sweep_direction[0])}, {int(sweep_direction[1])}, {int(sweep_direction[2])}) ---")
    print("Moving to hover position...")
    execute_trajectory(robot, traj_hover)
    print("Moving to prep position...")
    execute_trajectory(robot, traj_prep)
    print("Moving to start position...")
    execute_trajectory(robot, start_traj)
    return start_traj[-1]


def _execute_safe_retreat(robot, sweep_direction):
    current_joints = robot.get_joints_pos()[:7]
    current_pos = robot.get_ee_pos()
    target_pos = current_pos - 0.01 * sweep_direction + np.array([0.0, 0.0, 0.1])
    if sweep_direction[0] != 0:
        target_quat = np.array([0.0, np.sqrt(2) / 2, np.sqrt(2) / 2, 0.0])
    else:
        target_quat = np.array([0.0, 1.0, 0.0, 0.0])
    retreat_traj = plan_cartesian_trajectory(current_joints, target_pos, target_quat, 0.2, robot.dt)
    settle_traj = plan_settle_trajectory(retreat_traj[-1], 0.5, robot.dt)
    execute_trajectory(robot, stitch_trajectories(retreat_traj, settle_traj))


def sweep_until_contact(
    robot,
    particle_filter,
    start_pos,
    end_pos,
    target_quat,
    sweep_vel,
    safety_distance,
    visualize=False,
    object_half_size=0.125,
    contact_position=None,
):
    sweep_direction = (end_pos - start_pos) / np.linalg.norm(end_pos - start_pos)
    current_joints = _prepare_sweep(
        robot,
        robot.get_joints_pos(),
        start_pos,
        sweep_direction,
        target_quat,
        sweep_vel,
        safety_distance,
    )
    sweep_traj = plan_cartesian_trajectory(current_joints, end_pos, target_quat, sweep_vel, robot.dt)
    step_size = robot.dt * sweep_vel

    begin_trace = getattr(particle_filter, "begin_trace", None)
    end_trace = getattr(particle_filter, "end_trace", None)
    if begin_trace is not None:
        begin_trace("sweep")

    timed_out = False
    try:
        initial_state = {"qpos": robot.get_joints_pos(), "qvel": robot.get_joints_vel()}
        particle_filter.initialize(initial_state)
        total_duration = len(sweep_traj) * robot.dt
        robot.move_trajectory_async(sweep_traj, robot.dt)
        start_time = time.perf_counter()
        step = 0

        while True:
            elapsed_time = time.perf_counter() - start_time
            if elapsed_time > total_duration:
                timed_out = True
                break

            planned_qpos = _get_interpolated_qpos(sweep_traj, robot.dt, elapsed_time)
            measurements = robot.get_torque_reads()
            contact = 1 if detect_contact(measurements) else 0

            if step % 10 == 0 or contact == 1:
                arm_pos = robot.get_ee_pos()
                contact_center = arm_pos + sweep_direction * safety_distance
                if contact:
                    if contact_position is not None:
                        contact_center = np.asarray(contact_position, dtype=float)
                    else:
                        contact_center = arm_pos + sweep_direction * object_half_size
                state = {"qpos": robot.get_joints_pos(), "qvel": robot.get_joints_vel()}
                particle_filter.step(
                    {"joints": planned_qpos, "gripper": 0.00},
                    {
                        "torques": measurements,
                        "contact": contact,
                        "direction": sweep_direction,
                        "arm_pos": arm_pos,
                        "position": contact_center,
                        "step_size": step_size,
                    },
                    state,
                )
                if visualize and hasattr(robot, "viewer"):
                    visualize_particles(robot.viewer, particle_filter.particles, particle_filter.weights)

            particle_filter.record()
            if contact:
                print(f"Object detected at step: {step}!")
                robot.stop_arm()
                robot.wait_seconds(0.2)
                _execute_safe_retreat(robot, sweep_direction)
                break
            step += 1
    finally:
        if end_trace is not None:
            end_trace()

    if timed_out:
        robot.stop_arm()


def plot_particle_evolution(*args, **kwargs):
    return plot_estimation_cloud(*args, **kwargs)

