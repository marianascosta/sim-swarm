from __future__ import annotations

import logging
import os
import time
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pysimbay.robot.base import Robot
from pysimbay.tracing import trace_methods
from pysimbay.utils.constants import DEFAULT_OBJECT_PROPS, FRANKA_HOME_QPOS
from pysimbay.utils.mujoco_utils import load_mujoco_model, modify_object_properties

logger = logging.getLogger(__name__)

try:
    import mujoco
    import mujoco_warp as mjw
    import warp as wp
    MJWARP_AVAILABLE = True
except ImportError:
    mujoco = None
    mjw = None
    wp = None
    MJWARP_AVAILABLE = False


@trace_methods
class WarpRobot(Robot):

    def __init__(
        self,
        model: Any | None = None,
        data: Any | None = None,
        *,
        xml_path: str | os.PathLike[str] | None = None,
        object_properties: dict[str, Any] | None = DEFAULT_OBJECT_PROPS,
        object_body_name: str = "object",
        force_sensor_name: str = "hand_force",
        torque_sensor_name: str = "hand_torque",
        ee_site_name: str = "pinch_site",
        dt: float = 0.002,
        nworld: int = 1,
        world_id: int = 0,
        nconmax: int | None = None,
        nccdmax: int | None = None,
        njmax: int | None = 106,
        njmax_nnz: int | None = None,
        naconmax: int | None = None,
        naccdmax: int | None = None,
        device: str | None = None,
        ccd_iterations: int | None = None,
    ) -> None:
        _require_mjwarp()

        if nworld < 1:
            raise ValueError("nworld must be at least 1")
        if not 0 <= world_id < nworld:
            raise ValueError("world_id must refer to one of the simulated worlds")

        if device is not None:
            wp.set_device(device)

        if model is None:
            model, data = _load_default_model(
                xml_path, object_properties, object_body_name, dt,
            )
        elif data is None:
            data = mujoco.MjData(model)
            data.qpos[:7] = FRANKA_HOME_QPOS
            data.ctrl[:7] = FRANKA_HOME_QPOS
            mujoco.mj_forward(model, data)

        self.model = model
        self.data = data
        self.dt = dt
        self.nworld = nworld
        self.world_id = world_id
        self.device = device
        self.viewer = None
        self.object_body_name = object_body_name
        self.force_sensor_name = force_sensor_name
        self.torque_sensor_name = torque_sensor_name
        self.ee_site_name = ee_site_name

        if ccd_iterations is not None:
            self.model.opt.ccd_iterations = int(ccd_iterations)

        self.warp_model = mjw.put_model(self.model)
        self._base_body_mass = self.model.body_mass.astype(np.float32, copy=True)
        self.warp_data = mjw.put_data(
            self.model, self.data, nworld=nworld,
            nconmax=nconmax, nccdmax=nccdmax, njmax=njmax,
            njmax_nnz=njmax_nnz, naconmax=naconmax, naccdmax=naccdmax,
        )

        self._ctrl = np.repeat(
            np.asarray(self.data.ctrl, dtype=np.float32)[None, :], nworld, axis=0,
        )
        self._copy_to_device(self.warp_data.ctrl, self._ctrl)
        self._host_dirty = False
        self._last_sync_time = time.perf_counter()
        self._sync_count = 0
        self._sync_time_ms = 0.0

        self.force_sensor_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SENSOR, force_sensor_name,
        )
        self.force_address = self._sensor_address(self.force_sensor_id, force_sensor_name)
        self.torque_sensor_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SENSOR, torque_sensor_name,
        )
        self.torque_address = self._sensor_address(self.torque_sensor_id, torque_sensor_name)
        self.ee_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, ee_site_name,
        )
        if self.ee_site_id == -1:
            logger.warning("Site %r not found. End-effector reads will return zeros.", ee_site_name)

    def move_joints(self, pos: NDArray[np.float64]) -> None:
        arm_width = min(7, self.model.nu)
        self._ctrl[:, :arm_width] = np.asarray(pos[:arm_width], dtype=np.float32)
        self._set_host_ctrl()
        self._copy_to_device(self.warp_data.ctrl, self._ctrl)
        self.step()

    def apply_control(self, control: dict[str, Any]) -> None:
        joints = control.get("joints")
        if joints is not None:
            arm_width = min(7, self.model.nu)
            self._ctrl[:, :arm_width] = np.asarray(joints, dtype=np.float32)[:arm_width]
        if "gripper" in control and self.model.nu > 7:
            self._ctrl[:, 7] = np.float32(float(control["gripper"]) * 255 / 0.08)
        self._set_host_ctrl()
        self._copy_to_device(self.warp_data.ctrl, self._ctrl)

    def move_gripper(self, width: float) -> None:
        if self.model.nu <= 7:
            return
        self._ctrl[:, 7] = np.float32(width * 255 / 0.08)
        self._set_host_ctrl()
        self._copy_to_device(self.warp_data.ctrl, self._ctrl)

    def step(self, n_steps: int = 1) -> None:
        for _ in range(n_steps):
            mjw.step(self.warp_model, self.warp_data)
        self.mark_host_dirty()

    def forward(self) -> None:
        mjw.forward(self.warp_model, self.warp_data)
        self.mark_host_dirty()

    def mark_host_dirty(self) -> None:
        self._host_dirty = True

    def sync_host(self) -> Any:
        if self._host_dirty:
            started = time.perf_counter()
            if hasattr(wp, "synchronize"):
                wp.synchronize()
            mjw.get_data_into(self.data, self.model, self.warp_data, world_id=self.world_id)
            self._host_dirty = False
            self._sync_count += 1
            self._sync_time_ms += (time.perf_counter() - started) * 1000.0
        return self.data

    def consume_sync_metrics(self) -> tuple[int, float]:
        sync_count = self._sync_count
        sync_time_ms = self._sync_time_ms
        self._sync_count = 0
        self._sync_time_ms = 0.0
        return sync_count, sync_time_ms

    def get_joints_pos(self) -> NDArray[np.float64]:
        self.sync_host()
        return self.data.qpos[:7].copy()

    def get_joints_vel(self) -> NDArray[np.float64]:
        self.sync_host()
        return self.data.qvel[:7].copy()

    def get_ee_pos(self) -> NDArray[np.float64]:
        self.sync_host()
        if self.ee_site_id == -1:
            return np.zeros(3)
        return self.data.site_xpos[self.ee_site_id].copy()

    def get_torque_reads(self) -> NDArray[np.float64]:
        self.sync_host()
        return -(self._site_rotation() @ self._sensor_read(self.torque_address))

    def get_force_reads(self) -> NDArray[np.float64]:
        self.sync_host()
        return -(self._site_rotation() @ self._sensor_read(self.force_address))

    def read_observation(self) -> dict[str, Any]:
        self.sync_host()
        return {
            "qpos": self.data.qpos.copy(),
            "qvel": self.data.qvel.copy(),
            "ctrl": self.data.ctrl.copy(),
            "ee_pos": self.get_ee_pos(),
            "force": self.get_force_reads(),
            "torque": self.get_torque_reads(),
        }

    def get_state(self) -> dict[str, Any]:
        self.sync_host()
        return {
            "qpos": self.data.qpos.copy(),
            "qvel": self.data.qvel.copy(),
            "ctrl": self.data.ctrl.copy(),
        }

    def set_state(self, state: dict[str, Any]) -> None:
        self.sync_host()
        nworld = self.nworld
        if "qpos" in state:
            qpos = np.asarray(state["qpos"], dtype=float)
            self.data.qpos[: min(qpos.size, self.data.qpos.size)] = qpos[
                : min(qpos.size, self.data.qpos.size)
            ]
            host = np.asarray(self.data.qpos, dtype=np.float32)
            self._copy_to_device(self.warp_data.qpos, np.broadcast_to(host, (nworld, host.size)).copy())
        if "qvel" in state:
            qvel = np.asarray(state["qvel"], dtype=float)
            self.data.qvel[: min(qvel.size, self.data.qvel.size)] = qvel[
                : min(qvel.size, self.data.qvel.size)
            ]
            host = np.asarray(self.data.qvel, dtype=np.float32)
            self._copy_to_device(self.warp_data.qvel, np.broadcast_to(host, (nworld, host.size)).copy())
        if "ctrl" in state:
            ctrl = np.asarray(state["ctrl"], dtype=float)
            self.data.ctrl[: min(ctrl.size, self.data.ctrl.size)] = ctrl[
                : min(ctrl.size, self.data.ctrl.size)
            ]
            self._ctrl = np.repeat(
                np.asarray(self.data.ctrl, dtype=np.float32)[None, :], nworld, axis=0,
            )
            self._copy_to_device(self.warp_data.ctrl, self._ctrl)
        self.forward()

    def set_body_masses_from_particles(
        self,
        object_body_name: str,
        particle_masses: NDArray[np.float64],
    ) -> None:
        body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, object_body_name,
        )
        if body_id == -1:
            raise ValueError(f"Body {object_body_name!r} not found in the MuJoCo model")
        masses = np.asarray(particle_masses, dtype=np.float32).reshape(-1)
        if masses.shape[0] != self.nworld:
            raise ValueError(f"expected {self.nworld} particle masses, got {masses.shape[0]}")
        body_mass = np.tile(self._base_body_mass[None, :], (self.nworld, 1))
        body_mass[:, body_id] = masses
        self.warp_model.body_mass = wp.array(body_mass, dtype=wp.float32)
        mjw.set_const(self.warp_model, self.warp_data)
        mjw.forward(self.warp_model, self.warp_data)
        self.mark_host_dirty()

    def reorder_worlds(self, ancestry: NDArray[np.int_]) -> None:
        """Reindex the per-world device state by ``ancestry``.

        Mirrors the CPU backend's ``reorder_state``: after resampling the
        particle filter duplicates high-weight worlds and drops low-weight
        ones, so the simulated physics state must be permuted to match the
        new particle ordering. We reorder the dynamical state (qpos, qvel,
        ctrl) on the device and recompute derived quantities via forward().
        """
        ancestry = np.asarray(ancestry, dtype=int)
        if ancestry.shape[0] != self.nworld:
            raise ValueError(
                f"ancestry length {ancestry.shape[0]} != nworld {self.nworld}"
            )
        for field in ("qpos", "qvel", "ctrl"):
            array = getattr(self.warp_data, field, None)
            if array is None:
                continue
            reordered = np.ascontiguousarray(array.numpy()[ancestry], dtype=np.float32)
            self._copy_to_device(array, reordered)
        self._ctrl = np.ascontiguousarray(self._ctrl[ancestry])
        mjw.forward(self.warp_model, self.warp_data)
        self.mark_host_dirty()

    def sync(self) -> None:
        if self.viewer is not None:
            self.sync_host()
            self.viewer.sync()
        target_time = self._last_sync_time + self.dt
        while time.perf_counter() < target_time:
            pass
        self._last_sync_time = time.perf_counter()

    def move_trajectory(self, trajectory: list[NDArray[np.float64]], dt2: float | None = None) -> None:
        for pos in trajectory:
            self.move_joints(pos)
            self.sync()

    def move_trajectory_async(self, trajectory: list[NDArray[np.float64]], dt2: float | None = None) -> None:
        self.move_trajectory(trajectory, dt2)

    def wait_seconds(self, duration: float) -> None:
        n_steps = max(1, int(round(duration / self.dt)))
        for _ in range(n_steps):
            self.step()
            self.sync()

    def stop_arm(self) -> None:
        self.move_joints(self.get_joints_pos())

    def print_object_pos(self) -> None:
        self.sync_host()
        block_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, self.object_body_name,
        )
        if block_id == -1:
            logger.debug("Object body not found.")
            return
        x_pos, y_pos, z_pos = self.data.xpos[block_id]
        logger.debug("Object position: x=%.3f y=%.3f z=%.3f", x_pos, y_pos, z_pos)

    def _sensor_address(self, sensor_id: int, name: str) -> int | None:
        if sensor_id == -1:
            logger.warning("Sensor %r not found. Reads will return zeros.", name)
            return None
        return int(self.model.sensor_adr[sensor_id])

    def _sensor_read(self, address: int | None) -> NDArray[np.float64]:
        if address is None:
            return np.zeros(3)
        return self.data.sensordata[address: address + 3].copy()

    def _site_rotation(self) -> NDArray[np.float64]:
        if self.ee_site_id == -1:
            return np.eye(3)
        return self.data.site_xmat[self.ee_site_id].reshape(3, 3)

    def _set_host_ctrl(self) -> None:
        self.data.ctrl[:] = self._ctrl[self.world_id]

    def _copy_to_device(self, destination: Any, values: NDArray[np.float32]) -> None:
        kwargs = {"dtype": wp.float32}
        if self.device is not None:
            kwargs["device"] = self.device
        source = wp.array(values, **kwargs)
        wp.copy(destination, source)


def initialize_mujoco_warp_env(
    object_properties: dict[str, Any] | None = DEFAULT_OBJECT_PROPS,
    dt: float = 0.002,
    **kwargs: Any,
) -> WarpRobot:
    return WarpRobot(object_properties=object_properties, dt=dt, **kwargs)


def _load_default_model(
    xml_path: str | os.PathLike[str] | None,
    object_properties: dict[str, Any] | None,
    object_body_name: str,
    dt: float,
) -> tuple[Any, Any]:
    resolved_path = os.fspath(xml_path or os.path.join("models", "scene.xml"))
    model, data = load_mujoco_model(resolved_path)
    model.opt.timestep = dt
    if object_properties is not None:
        modify_object_properties(model, data, object_body_name, object_properties)
    return model, data


def _require_mjwarp() -> None:
    if MJWARP_AVAILABLE:
        return
    raise ImportError(
        "WarpRobot requires optional dependencies: mujoco, mujoco-warp, and warp. "
        "Install them with `pip install mujoco mujoco-warp` on a machine with a supported "
        "NVIDIA CUDA setup, or use Warp's CPU device for deterministic local checks."
    )
