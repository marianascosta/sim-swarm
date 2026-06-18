from __future__ import annotations

from typing import Any

import numpy as np

from pysimbay.robot.mujoco import MujocoRobot
from pysimbay.simulation.base import Simulation
from pysimbay.utils.constants import FRANKA_HOME_QPOS


class MujocoSimulation(Simulation):

    def __init__(
        self,
        *,
        num_worlds: int,
        props: dict[str, Any],
        dt: float,
        xml_path: str | None,
        object_body_name: str = "object",
        force_sensor_name: str = "hand_force",
        torque_sensor_name: str = "hand_torque",
        ee_site_name: str = "pinch_site",
    ) -> None:
        import mujoco

        if num_worlds < 1:
            raise ValueError(f"num_worlds must be >= 1, got {num_worlds}")
        if xml_path is None:
            raise ValueError("xml_path is required for MujocoSimulation")

        self._num_worlds = int(num_worlds)
        self.props = dict(props)
        self.dt = float(dt)
        self.xml_path = xml_path
        self.object_body_name = object_body_name
        self.force_sensor_name = force_sensor_name
        self.torque_sensor_name = torque_sensor_name
        self.ee_site_name = ee_site_name
        self.headless = True

        self._models: list[Any] = []
        self._datas: list[Any] = []
        self._force_addresses: list[int | None] = []
        self._torque_addresses: list[int | None] = []
        self._ee_site_ids: list[int] = []
        self._object_body_ids: list[int] = []

        home_qpos = FRANKA_HOME_QPOS

        for _ in range(self._num_worlds):
            model = mujoco.MjModel.from_xml_path(xml_path)
            model.opt.timestep = self.dt
            data = mujoco.MjData(model)
            data.qpos[: min(7, data.qpos.size)] = home_qpos[: min(7, data.qpos.size)]
            data.ctrl[: min(7, data.ctrl.size)] = home_qpos[: min(7, data.ctrl.size)]

            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, object_body_name)
            if body_id != -1 and "mass" in props:
                model.body_mass[body_id] = float(props["mass"])

            force_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, force_sensor_name)
            torque_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, torque_sensor_name)
            ee_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, ee_site_name)
            mujoco.mj_forward(model, data)

            self._models.append(model)
            self._datas.append(data)
            self._force_addresses.append(None if force_sid == -1 else int(model.sensor_adr[force_sid]))
            self._torque_addresses.append(None if torque_sid == -1 else int(model.sensor_adr[torque_sid]))
            self._ee_site_ids.append(ee_sid)
            self._object_body_ids.append(body_id)

    @property
    def num_worlds(self) -> int:
        return self._num_worlds

    @property
    def model(self) -> Any:
        return self._models[0]

    @property
    def data(self) -> Any:
        return self._datas[0]

    def reset(self, initial_state: dict[str, Any] | None = None) -> None:
        if initial_state is not None:
            self.set_state(initial_state)
        self.forward()

    def apply_control(self, control: dict[str, Any]) -> None:
        joints = control.get("joints")
        gripper = control.get("gripper")
        for data in self._datas:
            if joints is not None:
                values = np.asarray(joints, dtype=float)
                width = min(values.size, data.ctrl.size, 7)
                data.ctrl[:width] = values[:width]
            if gripper is not None and data.ctrl.size > 7:
                data.ctrl[7] = float(gripper) * 255.0 / 0.08

    def step(self, n_steps: int = 1) -> None:
        import mujoco

        for _ in range(int(n_steps)):
            for model, data in zip(self._models, self._datas, strict=True):
                mujoco.mj_step(model, data)

    def get_observation(self) -> dict[str, Any]:
        return {
            "force": self.read_forces(),
            "torque": self.read_torques(),
            "state": self.get_state(),
        }

    def get_robot(self, world_index: int = 0) -> MujocoRobot:
        self._validate_world_index(world_index)
        return MujocoRobot(self._models[world_index], self._datas[world_index], dt=self.dt)

    def get_state(self) -> dict[str, Any]:
        return {
            "qpos": np.stack([data.qpos.copy() for data in self._datas]),
            "qvel": np.stack([data.qvel.copy() for data in self._datas]),
            "ctrl": np.stack([data.ctrl.copy() for data in self._datas]),
        }

    def set_state(self, state: dict[str, Any]) -> None:
        for index, data in enumerate(self._datas):
            _copy_if_present(data.qpos, state, "qpos", index)
            _copy_if_present(data.qvel, state, "qvel", index)
            _copy_if_present(data.ctrl, state, "ctrl", index)
        self.forward()

    def reorder_state(self, ancestry: Any) -> None:
        ancestry = np.asarray(ancestry, dtype=int)
        state = self.get_state()
        for key, values in state.items():
            state[key] = values[ancestry]
        self.set_state(state)

    def set_body_masses(self, body_name: str, masses: np.ndarray) -> None:
        import mujoco

        masses = np.asarray(masses, dtype=float).reshape(-1)
        if masses.shape[0] != self._num_worlds:
            raise ValueError(f"expected {self._num_worlds} masses, got {masses.shape[0]}")
        for index, mass in enumerate(masses):
            body_id = self._object_body_ids[index]
            if body_id == -1:
                continue
            model = self._models[index]
            data = self._datas[index]
            saved_qpos = data.qpos.copy()
            saved_qvel = data.qvel.copy()
            saved_ctrl = data.ctrl.copy()
            model.body_mass[body_id] = float(mass)
            mujoco.mj_setConst(model, data)
            data.qpos[: saved_qpos.size] = saved_qpos
            data.qvel[: saved_qvel.size] = saved_qvel
            data.ctrl[: saved_ctrl.size] = saved_ctrl
        self.forward()

    def read_torques(self) -> np.ndarray:
        result = np.zeros((self._num_worlds, 3), dtype=float)
        for index, data in enumerate(self._datas):
            addr = self._torque_addresses[index]
            if addr is None:
                continue
            raw = data.sensordata[addr: addr + 3]
            result[index] = -(_site_rotation(data, self._ee_site_ids[index]) @ raw)
        return result

    def read_forces(self) -> np.ndarray:
        result = np.zeros((self._num_worlds, 3), dtype=float)
        for index, data in enumerate(self._datas):
            addr = self._force_addresses[index]
            if addr is None:
                continue
            raw = data.sensordata[addr: addr + 3]
            result[index] = -(_site_rotation(data, self._ee_site_ids[index]) @ raw)
        return result

    def forward(self) -> None:
        import mujoco

        for model, data in zip(self._models, self._datas, strict=True):
            mujoco.mj_forward(model, data)

    def _validate_world_index(self, world_index: int) -> None:
        if not 0 <= int(world_index) < self._num_worlds:
            raise IndexError(f"world_index {world_index} outside [0, {self._num_worlds})")


def _copy_if_present(
    destination: np.ndarray,
    state: dict[str, Any],
    key: str,
    world_index: int,
) -> None:
    if key not in state:
        return
    source = np.asarray(state[key], dtype=float)
    if source.ndim >= 2 and source.shape[0] > world_index:
        source = source[world_index]
    flat = source.reshape(-1)
    width = min(destination.size, flat.size)
    destination[:width] = flat[:width]


def _site_rotation(data: Any, site_id: int) -> np.ndarray:
    if site_id == -1:
        return np.eye(3)
    return data.site_xmat[site_id].reshape(3, 3)
