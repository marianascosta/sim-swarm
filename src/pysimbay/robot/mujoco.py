from __future__ import annotations

import threading
import time
from typing import Any

import mujoco
import numpy as np
from numpy.typing import NDArray

from pysimbay.robot.base import Robot


class MujocoRobot(Robot):

    def __init__(self, model: Any, data: Any, dt: float = 0.002, viewer: Any = None):
        self.model = model
        self.data = data
        self.dt = dt
        self.viewer = viewer
        self._last_render_time = time.time()
        self._last_step_time = time.perf_counter()
        self._traj_stop: threading.Event | None = None
        self._traj_thread: threading.Thread | None = None
        self.force_sensor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "hand_force")
        self.force_address = None if self.force_sensor_id == -1 else model.sensor_adr[self.force_sensor_id]
        self.torque_sensor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "hand_torque")
        self.torque_address = None if self.torque_sensor_id == -1 else model.sensor_adr[self.torque_sensor_id]
        self.ee_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "pinch_site")

    def apply_control(self, control: dict[str, Any]) -> None:
        joints = control.get("joints")
        if joints is not None:
            width = min(7, self.model.nu)
            self.data.ctrl[:width] = np.asarray(joints, dtype=float)[:width]
        if "gripper" in control and self.model.nu > 7:
            self.data.ctrl[7] = float(control["gripper"]) * 255 / 0.08

    def move_joints(self, pos: NDArray[np.float64]) -> None:
        self.data.ctrl[:7] = pos[:7]
        mujoco.mj_step(self.model, self.data)

    def move_gripper(self, width: float) -> None:
        if self.model.nu > 7:
            self.data.ctrl[7] = width * 255 / 0.08

    def get_joints_pos(self) -> NDArray[np.float64]:
        return self.data.qpos[:7].copy()

    def get_joints_vel(self) -> NDArray[np.float64]:
        return self.data.qvel[:7].copy()

    def get_ee_pos(self) -> NDArray[np.float64]:
        if self.ee_site_id == -1:
            return np.zeros(3)
        return self.data.site_xpos[self.ee_site_id].copy()

    def get_torque_reads(self) -> NDArray[np.float64]:
        return -self._site_rotation() @ self._sensor_read(self.torque_address)

    def get_force_reads(self) -> NDArray[np.float64]:
        return -self._site_rotation() @ self._sensor_read(self.force_address)

    def read_observation(self) -> dict[str, Any]:
        return {
            "qpos": self.data.qpos.copy(),
            "qvel": self.data.qvel.copy(),
            "ctrl": self.data.ctrl.copy(),
            "ee_pos": self.get_ee_pos(),
            "force": self.get_force_reads(),
            "torque": self.get_torque_reads(),
        }

    def get_state(self) -> dict[str, Any]:
        return {
            "qpos": self.data.qpos.copy(),
            "qvel": self.data.qvel.copy(),
            "ctrl": self.data.ctrl.copy(),
        }

    def set_state(self, state: dict[str, Any]) -> None:
        if "qpos" in state:
            qpos = np.asarray(state["qpos"], dtype=float)
            self.data.qpos[: min(qpos.size, self.data.qpos.size)] = qpos[
                : min(qpos.size, self.data.qpos.size)
            ]
        if "qvel" in state:
            qvel = np.asarray(state["qvel"], dtype=float)
            self.data.qvel[: min(qvel.size, self.data.qvel.size)] = qvel[
                : min(qvel.size, self.data.qvel.size)
            ]
        if "ctrl" in state:
            ctrl = np.asarray(state["ctrl"], dtype=float)
            self.data.ctrl[: min(ctrl.size, self.data.ctrl.size)] = ctrl[
                : min(ctrl.size, self.data.ctrl.size)
            ]
        mujoco.mj_forward(self.model, self.data)

    def sync(self) -> None:
        if self.viewer is not None and time.time() - self._last_render_time > 0.016:
            self.viewer.sync()
            self._last_render_time = time.time()
        while time.perf_counter() < self._last_step_time + self.dt:
            pass
        self._last_step_time = time.perf_counter()

    def move_trajectory(self, trajectory: list[NDArray[np.float64]], dt2: float | None = None) -> None:
        for qpos in trajectory:
            self.move_joints(qpos)
            self.sync()

    def move_trajectory_async(self, trajectory: list[NDArray[np.float64]], dt2: float | None = None) -> None:
        self.stop_arm()
        stop = threading.Event()
        self._traj_stop = stop

        def run() -> None:
            for qpos in trajectory:
                if stop.is_set():
                    return
                target = time.perf_counter() + (self.dt if dt2 is None else dt2)
                self.data.ctrl[:7] = qpos[:7]
                mujoco.mj_step(self.model, self.data)
                if self.viewer is not None:
                    self.viewer.sync()
                while time.perf_counter() < target and not stop.is_set():
                    pass

        self._traj_thread = threading.Thread(target=run, daemon=True)
        self._traj_thread.start()

    def stop_arm(self) -> None:
        if self._traj_stop is not None:
            self._traj_stop.set()
        if self._traj_thread is not None and self._traj_thread.is_alive():
            self._traj_thread.join()

    def wait_seconds(self, duration: float) -> None:
        time.sleep(duration)

    def _sensor_read(self, address: int | None) -> NDArray[np.float64]:
        if address is None:
            return np.zeros(3)
        return self.data.sensordata[address: address + 3]

    def _site_rotation(self) -> NDArray[np.float64]:
        if self.ee_site_id == -1:
            return np.eye(3)
        return self.data.site_xmat[self.ee_site_id].reshape(3, 3)
